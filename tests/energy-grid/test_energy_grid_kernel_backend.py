"""Production backend selection and bit parity for energy-grid numerics."""

from dataclasses import asdict, is_dataclass
from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _continuum_grid, _energy_grid_artifacts, _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import native_rounding_verified
from pyrite.energy_grid import apply, bounds, convergence, convergence_case, derive, floor
from pyrite.energy_grid import bandwidth_check as bw
from pyrite.energy_grid import precision_ladder as precision

_GRID = np.linspace(9000.0, 9200.0, 129)
_LINE = np.exp(-(((_GRID - 9100.0) / 10.0) ** 2))
_BACKGROUND = np.full_like(_GRID, 0.05)
_EDGES = np.array([9000.0, 9103.1, 9200.0])
_RUNGS = [
    convergence.Rung(h, 2, 0.0, 1.0, {"yield": y}, {}, 0.0, 0.0, None)
    for h, y in [(4.0, 1.04), (2.0, 1.01), (1.0, 1.0)]
]


def _assert_result(actual, expected):
    assert type(actual) is type(expected)
    if is_dataclass(expected):
        _assert_result(asdict(actual), asdict(expected))
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            _assert_result(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        for a, e in zip(actual, expected, strict=True):
            _assert_result(a, e)
    elif isinstance(expected, (float, np.ndarray, np.generic)):
        a, e = np.asarray(actual), np.asarray(expected)
        assert (a.shape, a.dtype, a.tobytes()) == (e.shape, e.dtype, e.tobytes())
    else:
        assert actual == expected


_GATED = {
    "bin_masses": ("numpy_interp",),
    "cast_statistics": ("numpy_signed_zero",),
    "histogram_deviation": ("numpy_signed_zero",),
    "intrinsic_bins": ("numpy_interp", "numpy_signed_zero"),
    "lineshape_deviation": ("numpy_interp", "numpy_signed_zero"),
    "reference_grid": ("numpy_signed_zero",),
    "representative_spacing": ("numpy_signed_zero",),
    "spectrum_observables": ("numpy_interp", "numpy_signed_zero"),
}


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("coverage_energy", partial(bounds.coverage_energy, _GRID, _LINE)),
        ("margined_stop", partial(bounds.margined_stop, 2010.0)),
        ("line_shift_fraction", partial(bounds.line_shift_fraction, 30.0, 0.01)),
        ("spacing_num", partial(bounds.spacing_num, 10.0, 2000.0)),
        ("cxr_start_eV", partial(bounds.cxr_start_eV, 60.0001)),
        ("floored_lattice_start_eV", partial(floor.floored_lattice_start_eV, "hopg", 12.5)),
        ("wide_brem_grid", partial(derive.wide_brem_grid, "hopg", 2000.0, 12.5)),
        (
            "brem_grid_for_rows",
            partial(
                derive._brem_grid_for_rows,
                [
                    {"brem_stop_eV": 150.0, "brem_raw_eV": 140.0},
                    {"brem_stop_eV": 200.0, "brem_raw_eV": 160.0},
                ],
            ),
        ),
        ("representative_spacing", partial(convergence.representative_spacing, _GRID[::2])),
        (
            "nested_uniform_ladder",
            partial(convergence.nested_uniform_ladder, 10.0, 2000.0, 20.0, 3),
        ),
        ("ladder_grids", partial(convergence_case.ladder_grids, 10.0, 2000.0, [20.0, 9.0, 4.0])),
        ("ladder_grids", partial(convergence_case.ladder_grids, 10.0, 2000.0, [20.0, 10.0, 5.0])),
        (
            "continuum_ladder_grids",
            partial(convergence_case.continuum_ladder_grids, "hopg", 3000.0, [9, 18], refine=False),
        ),
        (
            "continuum_ladder_grids",
            partial(
                convergence_case.continuum_ladder_grids, "hopg", 3000.0, [9, 18], endpoint_eV=2700.0
            ),
        ),
        (
            "reference_grid",
            partial(convergence_case.reference_grid, 10.0, 2000.0, 3.0, max_points=100),
        ),
        ("reference_axis", partial(bw.reference_axis, _GRID, 9300.0)),
        ("truncated_fraction", partial(bw.truncated_fraction, _GRID, _LINE, 9100.3)),
        ("yield_and_centroid", partial(bw._yield_and_centroid, _GRID, _LINE)),
        ("cells", partial(bw._cells, _GRID, "bin-mean")),
        ("bin_masses", partial(bw._bin_masses, _GRID, _LINE, _EDGES)),
        ("bin_masses", partial(bw._bin_masses, _GRID, _LINE, _EDGES, quadrature="bin-mean")),
        ("histogram_deviation", partial(bw._histogram_deviation, _LINE, _BACKGROUND)),
        (
            "intrinsic_bins",
            partial(
                bw._intrinsic_bins,
                _GRID,
                _LINE,
                _GRID[::2],
                _LINE[::2],
                bin_eV=31.0,
                quadrature="node",
            ),
        ),
        (
            "intrinsic_bins",
            partial(
                bw._intrinsic_bins,
                _GRID,
                _LINE,
                _GRID[::2],
                _LINE[::2],
                bin_eV=31.0,
                quadrature="bin-mean",
            ),
        ),
        ("dominant_fwhm_eV", partial(bw._dominant_fwhm_eV, _GRID, _LINE)),
        ("float32_ulp", partial(precision.float32_ulp, 9726.1)),
        ("ulp_window_grid", partial(precision.ulp_window_grid, 9726.0, 30.0, 4.0)),
        ("cast_statistics", partial(precision.cast_statistics, _GRID, np.float32)),
        ("cast_statistics", partial(precision.cast_statistics, _GRID, np.float64)),
        ("loglog_slope", partial(precision._loglog_slope, (1.0, 2.0, 3.0), (1.1, 3.6, 8.9))),
        (
            "observable_verdict",
            partial(
                convergence._observable_verdict,
                "yield",
                [1.04, 1.01, 1.0],
                rtol=0.05,
                atol=0.0,
                near_zero=False,
            ),
        ),
        (
            "coarsest_consistent",
            partial(convergence._coarsest_consistent, [4.0, 2.0, 1.0], [True, False, True]),
        ),
        (
            "richardson_acceptance",
            partial(convergence.richardson_acceptance, _RUNGS, gated={"yield": "intrinsic_source"}),
        ),
        ("relative", partial(bw._relative, 0.9, 1.0)),
        ("relative", partial(convergence._relative, 0.9, 1.0)),
        (
            "relative_differences",
            partial(convergence_case._relative_differences, {"b": 0.9}, {"b": 1.0, "a": 4.0}),
        ),
        (
            "spectrum_observables",
            partial(convergence.spectrum_observables, _GRID, _LINE, _BACKGROUND, detectors={}),
        ),
        (
            "lineshape_deviation",
            partial(convergence.lineshape_deviation, _GRID, _LINE, _LINE * 1.001),
        ),
    ],
)
def test_energy_grid_selector(monkeypatch, twin, call):
    # Use real refinement arithmetic and a synthetic endpoint mark only.
    monkeypatch.setattr(
        _continuum_grid,
        "continuum_refinement_marks",
        lambda _material, _floor, _stop, *, endpoint_eV, local_spacing_eV, **_: (
            [
                _continuum_grid.RefinementMark(
                    _continuum_grid.ENDPOINT_KIND,
                    "tip",
                    (endpoint_eV,),
                    endpoint_eV - local_spacing_eV,
                    endpoint_eV + local_spacing_eV,
                    local_spacing_eV,
                    True,
                )
            ],
            {},
        ),
    )
    name = f"grids_energy_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    sites = _GATED.get(twin, ())
    if not sites or native_rounding_verified(*sites):
        spy.assert_called()
    else:
        spy.assert_not_called()
    _assert_result(actual, expected)
    for site in sites:
        spy.reset_mock()
        monkeypatch.setattr(
            native_reference, "_verified", frozenset(native_reference.SITE_PROBES) - {site}
        )
        _assert_result(call(), expected)
        spy.assert_not_called()


def test_nested_ladder_preserves_float32_spacing(monkeypatch):
    start, stop, step = map(np.float32, (0.2, 1.2, 0.1))
    spy = Mock(wraps=_native.grids_energy_nested_uniform_ladder)
    monkeypatch.setattr(_native, "grids_energy_nested_uniform_ladder", spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = convergence.nested_uniform_ladder(start, stop, step, 3)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    _assert_result(convergence.nested_uniform_ladder(start, stop, step, 3), expected)
    spy.assert_not_called()


@pytest.mark.parametrize(
    "call",
    [
        partial(bounds.coverage_energy, _GRID[:1], _LINE[:1]),
        partial(bounds.coverage_energy, _GRID, _LINE[:5]),
        partial(bounds.margined_stop, 100.0, 0.15, 0.0),
        partial(floor.floored_lattice_start_eV, "hopg", np.nan),
        partial(derive.wide_brem_grid, "hopg", 0.0),
        partial(convergence_case.ladder_grids, 10.0, 50.0, []),
        partial(convergence_case.continuum_ladder_grids, "hopg", 0.0, [4]),
        partial(convergence._coarsest_consistent, [4.0, 2.0], [True]),
        partial(precision.cast_statistics, _GRID[:1]),
        partial(precision._loglog_slope, [2.0], [1.0, 2.0]),
        partial(bw._cells, _GRID[:1], "bin-mean"),
        partial(convergence.spectrum_observables, _GRID[:0], _LINE[:0], _LINE[:0], detectors={}),
        partial(convergence.richardson_acceptance, _RUNGS, gated={"yield": "unknown"}),
    ],
)
def test_energy_grid_validation(monkeypatch, call):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    with pytest.raises((ValueError, ZeroDivisionError, IndexError)) as expected:
        call()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    with pytest.raises(expected.type) as actual:
        call()
    assert type(actual.value) is expected.type
    assert str(actual.value) == str(expected.value)


def test_derived_artifact_bytes_match(monkeypatch):
    def artifact_bytes():
        line_rows = []
        brem_rows = []
        step = 12.5
        brem_axis = derive.wide_brem_grid("hopg", 4000.0, step)
        for beam_keV in (30.0, 100.0):
            raw = bounds.coverage_energy(_GRID, _LINE)
            line_start = bounds.cxr_start_eV(beam_keV)
            line_stop = bounds.margined_stop(raw)
            line_rows.append(
                {
                    "energy_keV": beam_keV,
                    "start_eV": line_start,
                    "stop_eV": line_stop,
                    "num": bounds.spacing_num(line_start, line_stop),
                }
            )
            brem_density = np.exp(-brem_axis / (10.0 * beam_keV))
            brem_raw = bounds.coverage_energy(brem_axis, brem_density)
            brem_rows.append(
                {"brem_raw_eV": brem_raw, "brem_stop_eV": bounds.margined_stop(brem_raw)}
            )
        brem = derive._brem_grid_for_rows(brem_rows, step)
        brem["start_eV"] = apply._brem_start_eV("hopg", step)
        identity = _energy_grid_artifacts.artifact_identity("hopg", line_rows, brem, [30.0, 100.0])
        return _energy_grid_artifacts.canonical_bytes(identity)

    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = artifact_bytes()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    assert artifact_bytes() == expected
