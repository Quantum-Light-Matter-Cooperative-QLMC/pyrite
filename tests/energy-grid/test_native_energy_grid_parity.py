"""Bit parity for the native energy-grid kernels, without transport or scoring."""

from dataclasses import asdict
from functools import partial

import numpy as np
import pytest

from pyrite import _continuum_grid, _native
from pyrite.energy_grid import bandwidth_check as bw
from pyrite.energy_grid import bounds, convergence, convergence_case, derive, floor
from pyrite.energy_grid import precision_ladder as precision
from tests.helpers.native_parity import assert_same_bits


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


def _same(actual, expected):
    if isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key, value in expected.items():
            _same(actual[key], value)
    elif isinstance(expected, (list, tuple)):
        assert type(actual) is type(expected)
        for a, b in zip(actual, expected, strict=True):
            _same(a, b)
    elif isinstance(expected, (float, np.floating, np.ndarray)):
        assert_same_bits(actual, expected)
    else:
        assert type(actual) is type(expected)
        assert actual == expected


def _errors(python, native, *args, **kwargs):
    with pytest.raises(
        (ValueError, OverflowError, IndexError, ZeroDivisionError, KeyError)
    ) as expected:
        python(*args, **kwargs)
    with pytest.raises(expected.type) as actual:
        native(*args, **kwargs)
    assert actual.type is expected.type


@pytest.mark.parametrize("points", [2, 7, 8, 9, 129, 130, 198, 813, 9003])
def test_coverage_energy(points):
    # Include the NumPy pairwise block boundaries and a multi-block reduction.
    rng = np.random.default_rng(198)
    grid = np.geomspace(10.0, 20_000.0, points)
    density = rng.lognormal(0.0, 8.0, points)
    increments = np.diff(grid) * (density[:-1] + density[1:]) / 2.0
    cumulative = np.cumsum(increments) / increments.sum()
    threshold = cumulative[(points - 2) // 2]
    for coverage in (
        0.0,
        0.9,
        1.0,
        np.nan,
        threshold,
        np.nextafter(threshold, 0.0),
        np.nextafter(threshold, np.inf),
    ):
        assert_same_bits(
            _native.grids_energy_coverage_energy(grid, density, coverage, allow_shortfall=True),
            bounds.coverage_energy(grid, density, coverage, allow_shortfall=True),
        )
    for nonpositive in (np.zeros(points), -density):
        assert_same_bits(
            _native.grids_energy_coverage_energy(grid, nonpositive),
            bounds.coverage_energy(grid, nonpositive),
        )


def test_coverage_energy_exceptions():
    grid = np.arange(5.0)
    _errors(bounds.coverage_energy, _native.grids_energy_coverage_energy, grid, np.ones(5), 0.99)
    _errors(bounds.coverage_energy, _native.grids_energy_coverage_energy, grid[:1], np.ones(1))
    _errors(bounds.coverage_energy, _native.grids_energy_coverage_energy, grid, np.ones(4))
    assert_same_bits(
        _native.grids_energy_coverage_energy(grid, np.ones(2), 0.5),
        bounds.coverage_energy(grid, np.ones(2), 0.5),
    )


def test_bounds_scalars():
    for raw in (2000.0, np.nextafter(2000.0, np.inf).item(), 2001.0, -0.0, np.nan, np.inf):
        assert_same_bits(_native.grids_energy_margined_stop(raw), bounds.margined_stop(raw))
        assert_same_bits(
            _native.grids_energy_margined_stop(raw, 0.05, 12.5),
            bounds.margined_stop(raw, 0.05, 12.5),
        )
    _errors(bounds.margined_stop, _native.grids_energy_margined_stop, 2000.0, 0.15, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        for energy in (1e-3, 30.0, 100.0, 300.0, 5000.0, 0.0, -30.0, np.nan, np.inf):
            for spread, cos_theta in ((0.0, 0.0), (0.01, 0.0), (-0.05, -0.5), (0.05, 1.0)):
                assert_same_bits(
                    _native.grids_energy_line_shift_fraction(energy, spread, cos_theta),
                    bounds.line_shift_fraction(energy, spread, cos_theta),
                )
    for energy in (-bounds._ELECTRON_REST_KEV, 1e120):
        _errors(bounds.line_shift_fraction, _native.grids_energy_line_shift_fraction, energy, 0.01)
    for stop in (7.5, 10.5, -7.5, -10.5, 0.0, 2800.0, 2.0**60, -(2.0**70)):
        for quantum in (1.0, 3.0):
            _same(
                _native.grids_energy_spacing_num(0.0, stop, quantum),
                bounds.spacing_num(0.0, stop, quantum),
            )
    for stop, quantum in ((np.nan, 1.0), (np.inf, 1.0), (10.0, -0.0)):
        _errors(bounds.spacing_num, _native.grids_energy_spacing_num, 0.0, stop, quantum)
    for energy in (np.nextafter(60.0, -np.inf), 60.0, np.nextafter(60.0, np.inf), np.nan):
        assert_same_bits(_native.grids_energy_cxr_start_eV(energy), bounds.cxr_start_eV(energy))


def test_diagnostic_brem_lattice_and_rows():
    for material in ("hopg", "ptbi2"):
        resolved = floor.photon_continuum_floor_eV(material)
        for step in (25.0, 12.5, 23.75):
            assert_same_bits(
                _native.grids_energy_floored_lattice_start_eV(resolved, step),
                floor.floored_lattice_start_eV(material, step),
            )
            assert_same_bits(
                _native.grids_energy_wide_brem_grid(resolved, 30_000.25, step),
                derive.wide_brem_grid(material, 30_000.25, step),
            )
        assert_same_bits(
            _native.grids_energy_wide_brem_grid(resolved), derive.wide_brem_grid(material)
        )
        for stop, step in (
            (0.0, 25.0),
            (np.nan, 25.0),
            (np.inf, 25.0),
            (1000.0, 0.0),
            (1000.0, np.nan),
        ):
            _errors(
                partial(derive.wide_brem_grid, material),
                partial(_native.grids_energy_wide_brem_grid, resolved),
                stop,
                step,
            )
        for step in (-1.0, np.inf):
            _errors(
                partial(floor.floored_lattice_start_eV, material),
                partial(_native.grids_energy_floored_lattice_start_eV, resolved),
                step,
            )
    for rows in (
        [(24000.0, 22600.0), (25000.0, 23500.0), (25000.0, 23600.0)],
        [(np.nan, 1.0), (120.0, 2.0)],
    ):
        records = [{"brem_stop_eV": stop, "brem_raw_eV": raw} for stop, raw in rows]
        _same(
            _native.grids_energy_brem_grid_for_rows(rows, 12.5),
            derive._brem_grid_for_rows(records, 12.5),
        )
    _errors(derive._brem_grid_for_rows, _native.grids_energy_brem_grid_for_rows, [])


def test_uniform_and_reference_ladders():
    tiny = np.nextafter(0.0, np.inf).item()
    for args in ((50.0, 9100.0, 12.0, 4), (-0.0, tiny, tiny, 3), (-0.0, tiny, 5.0, 3)):
        grids = _native.grids_energy_nested_uniform_ladder(*args)
        _same(grids, convergence.nested_uniform_ladder(*args))
        for grid in grids:
            if grid.size > 1 and np.all(np.diff(grid) > 0.0):
                assert_same_bits(
                    _native.grids_energy_representative_spacing(grid),
                    convergence.representative_spacing(grid),
                )
    for nodes in (
        np.geomspace(250.0, 29_000.0, 33)[::2],
        np.array([-np.finfo(float).max, np.finfo(float).max]),
    ):
        with np.errstate(over="ignore"):
            assert_same_bits(
                _native.grids_energy_representative_spacing(nodes),
                convergence.representative_spacing(nodes),
            )
    for nodes in (
        np.array([]),
        np.array([3.0]),
        np.array([[1.0, 2.0]]),
        np.array([3.0, 3.0]),
        np.array([3.0, 2.0]),
        np.array([3.0, np.nan]),
    ):
        _errors(
            convergence.representative_spacing, _native.grids_energy_representative_spacing, nodes
        )
    for spacings in (
        (12.0, 6.0, 3.0),
        (12.0, 5.0, 3.0),
        (12.0,),
        (12.0, 6.0 * (1 - 5e-13)),
        (12.0, 6.0 * (1 - 2e-12)),
    ):
        _same(
            _native.grids_energy_ladder_grids(10.0, 2600.0, spacings),
            convergence_case.ladder_grids(10.0, 2600.0, spacings),
        )
    for spacings in ((), (3.0, 6.0), (6.0, 6.0), (np.nan,), (12.0, -1.0)):
        _errors(
            convergence_case.ladder_grids, _native.grids_energy_ladder_grids, 10.0, 2600.0, spacings
        )
    for start, stop, spacing, count in (
        (10.0, 10.0, 3.0, 1),
        (10.0, 5.0, 3.0, 2),
        (0.0, 100.0, 0.0, 2),
        (0.0, 100.0, 3.0, np.nan),
        (0.0, 100.0, 3.0, np.inf),
        (0.0, 100.0, 3.0, 1.5),
        (0.0, 100.0, 3.0, 0),
    ):
        _errors(
            convergence.nested_uniform_ladder,
            _native.grids_energy_nested_uniform_ladder,
            start,
            stop,
            spacing,
            count,
        )
    for budget in (1, 2000, 100_000):
        _same(
            _native.grids_energy_reference_grid(10.0, 2010.0, 0.05, max_points=budget),
            convergence_case.reference_grid(10.0, 2010.0, 0.05, max_points=budget),
        )
    _errors(
        convergence_case.reference_grid,
        _native.grids_energy_reference_grid,
        1.0,
        2.0,
        0.1,
        max_points=0,
    )


def test_continuum_ladder(monkeypatch):
    material, stop, endpoint = "hopg", 29_000.0, 28_000.0
    resolved = floor.photon_continuum_floor_eV(material)
    counts = (2, 33, 129, 513)
    _same(
        _native.grids_energy_continuum_ladder_grids(resolved, stop, counts),
        convergence_case.continuum_ladder_grids(material, stop, counts, refine=False),
    )

    def endpoint_marks(_material, _floor, _stop, *, endpoint_eV, local_spacing_eV, **_):
        half = 0.5 * local_spacing_eV
        anchors = (endpoint_eV - half, endpoint_eV + half)
        return [
            _continuum_grid.RefinementMark(
                kind=_continuum_grid.ENDPOINT_KIND,
                label="tip",
                anchors_eV=anchors,
                first_eV=anchors[0],
                last_eV=anchors[1],
                spacing_eV=local_spacing_eV,
                centred=True,
            )
        ], {}

    # Supply the same resolved marks to the native wrapper and Python reference
    # so this test runs without looking up packaged absorption tables.
    monkeypatch.setattr(_continuum_grid, "continuum_refinement_marks", endpoint_marks)
    marks = []
    for count in counts:
        base = floor.geometric_continuum_grid(material, stop, count)
        log_step = np.log(float(base[-1]) / float(base[0])) / (base.size - 1)
        (mark,), _ = endpoint_marks(
            material, resolved, stop, endpoint_eV=endpoint, local_spacing_eV=endpoint * log_step
        )
        marks.append(
            [
                (
                    mark.kind,
                    mark.label,
                    np.asarray(mark.anchors_eV),
                    mark.first_eV,
                    mark.last_eV,
                    mark.spacing_eV,
                    mark.centred,
                )
            ]
        )
    _same(
        _native.grids_energy_continuum_ladder_grids(resolved, stop, counts, marks=marks),
        convergence_case.continuum_ladder_grids(material, stop, counts, endpoint_eV=endpoint),
    )
    python = partial(convergence_case.continuum_ladder_grids, material, stop, refine=False)
    native = partial(_native.grids_energy_continuum_ladder_grids, resolved, stop)
    for counts in ([], [1], [np.nan], [np.inf]):
        if counts:
            _errors(python, native, counts)
        else:
            _same(native(counts), python(counts))


def test_bandwidth_reference_axis():
    local = np.array([50.0, 50.5, 51.0, 54.0, 57.0])
    for measured, ceiling, spacing in (
        (local, 100.0, 0.5),
        (local, 100.0, None),
        (local, 52.0, 0.5),
        (local, -50.0, None),
        (local[:1], 55.0, 1.0),
    ):
        assert_same_bits(
            _native.grids_energy_reference_axis(measured, ceiling, spacing_ev=spacing),
            bw.reference_axis(measured, ceiling, spacing_eV=spacing),
        )
    for measured, ceiling in (
        (local[:0], 100.0),
        (local[:1], 100.0),
        (local, np.inf),
        (local, np.nan),
    ):
        _errors(bw.reference_axis, _native.grids_energy_reference_axis, measured, ceiling)


@pytest.mark.parametrize("points", [0, 1, 2, 6, 7, 8, 9, 127, 128, 129, 130, 8194])
def test_bandwidth_trapezoid_and_histograms(points):
    rng = np.random.default_rng(101)
    grid = np.linspace(500.0, 6000.0, points)
    density = rng.lognormal(0.0, 8.0, points)
    for values in (density, -density, np.zeros_like(density)):
        _same(
            _native.grids_energy_yield_and_centroid(grid, values),
            bw._yield_and_centroid(grid, values),
        )
        candidate = values * rng.uniform(0.95, 1.05, points)
        _same(
            _native.grids_energy_histogram_deviation(values, candidate),
            bw._histogram_deviation(values, candidate),
        )
        for stop in (499.0, 1300.0, 6000.0, np.nan):
            assert_same_bits(
                _native.grids_energy_truncated_fraction(grid, values, stop),
                bw.truncated_fraction(grid, values, stop),
            )


@pytest.mark.parametrize("quadrature", ["node", "bin-mean"])
def test_bandwidth_cells_masses_and_intrinsic_bins(quadrature):
    ref = np.arange(0.25, 3000.0, 0.5)
    cand = np.arange(9.25, 3000.0, 3.0)
    rng = np.random.default_rng(119)
    ref_density = np.sinc((ref - 1600.25) / 3.0) ** 2
    candidate = np.sinc((cand - 1600.25) / 3.0) ** 2
    for grid, density in ((ref, ref_density), (cand, candidate)):
        cells = bw._cells(grid, quadrature)
        assert_same_bits(_native.grids_energy_cells(grid, quadrature), cells)
        # Interpolate across irregular histogram edges, clamp both tails, and
        # include exact knots and duplicate queries.
        edges = np.sort(np.r_[cells[::13], 0.0, 0.0, 3001.0, rng.uniform(*grid[[0, -1]], 141)])
        assert_same_bits(
            _native.grids_energy_bin_masses(grid, density, edges, quadrature=quadrature),
            bw._bin_masses(grid, density, edges, quadrature=quadrature),
        )
    for line in (ref_density, np.zeros_like(ref_density)):
        for width in (0.5, 100.0, 3000.0):
            _same(
                _native.grids_energy_intrinsic_bins(
                    ref, line, cand, candidate, bin_ev=width, quadrature=quadrature
                ),
                bw._intrinsic_bins(ref, line, cand, candidate, bin_eV=width, quadrature=quadrature),
            )
    edges = np.array([0.0, 1.0, 2.0])
    if quadrature == "node":
        assert_same_bits(
            _native.grids_energy_bin_masses(cand[:1], candidate[:1], edges),
            bw._bin_masses(cand[:1], candidate[:1], edges),
        )
        _errors(
            partial(bw._intrinsic_bins, quadrature="node"),
            lambda *args, bin_eV: _native.grids_energy_intrinsic_bins(*args, bin_ev=bin_eV),
            ref,
            ref_density,
            cand[:2],
            candidate[:2],
            bin_eV=0.5,
        )
    else:
        for grid in (cand[:1], np.array([1.0, 1.0]), np.array([1.0, np.nan])):
            _errors(bw._cells, _native.grids_energy_cells, grid, quadrature)
            _errors(
                bw._bin_masses,
                _native.grids_energy_bin_masses,
                grid,
                candidate[: grid.size],
                edges,
                quadrature=quadrature,
            )


def test_bandwidth_fwhm_and_relative_changes():
    grid = np.linspace(0.0, 100.0, 800)
    density = np.exp(-0.5 * ((grid - 40.2) / 2.0) ** 2) + 0.3 * np.exp(
        -0.5 * ((grid - 70.0) / 1.0) ** 2
    )
    for nodes, values in (
        (grid, density),
        (grid, -density),
        (grid, grid),
        (grid, grid[::-1]),
        (grid, np.r_[np.nan, density[1:]]),
        (grid[:1], density[:1]),
        (grid[:5], np.array([0.0, 1.0, 1.0, 1.0, 0.0])),
    ):
        assert_same_bits(
            _native.grids_energy_dominant_fwhm_eV(nodes, values),
            bw._dominant_fwhm_eV(nodes, values),
        )
    _errors(bw._dominant_fwhm_eV, _native.grids_energy_dominant_fwhm_eV, grid[:0], density[:0])
    for candidate, reference in (
        (6.0, 4.0),
        (6.0, -4.0),
        (4.0, 6.0),
        (0.0, 0.0),
        (0.0, -3.0),
        (np.nan, 3.0),
        (3.0, np.inf),
        (np.inf, -2.0),
    ):
        assert_same_bits(
            _native.grids_energy_relative(candidate, reference, signed=True),
            bw._relative(candidate, reference),
        )
        assert_same_bits(
            _native.grids_energy_relative(candidate, reference),
            convergence._relative(candidate, reference),
        )
    candidate = {"zero": -0.0, "outlier": 4.0, "yield": 0.75, "bad": np.inf}
    reference = {"missing": 1.0, "yield": 0.8, "zero": 0.0, "outlier": 0.0, "bad": 1.0}
    _same(
        _native.grids_energy_relative_differences(candidate, reference),
        convergence_case._relative_differences(candidate, reference),
    )


def test_precision_ladder_and_cast_statistics():
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for energy in (
            8192.0,
            9726.0,
            16_384.0,
            32_768.0,
            0.0,
            -0.0,
            1e-40,
            -1e-40,
            -1024.0,
            np.finfo(np.float32).max,
            np.nan,
            np.inf,
            -np.inf,
        ):
            assert_same_bits(
                _native.grids_energy_float32_ulp(energy), precision.float32_ulp(energy)
            )
        for top, width in ((9726.0, 5.0), (22_000.0, 200.0)):
            for ratio in (0.5, *precision.DEFAULT_SPACING_OVER_ULP):
                for off_lattice in (True, False):
                    grid = precision.ulp_window_grid(top, ratio, width, off_lattice=off_lattice)
                    assert_same_bits(
                        _native.grids_energy_ulp_window_grid(
                            top, ratio, width, off_lattice=off_lattice
                        ),
                        grid,
                    )
                    _same(
                        _native.grids_energy_cast_statistics(grid), precision.cast_statistics(grid)
                    )
        for grid in (
            np.array([10.0, 10.0]),
            np.array([10.0, np.nan]),
            np.array([-3.0, -2.0]),
            np.array([-0.0, 0.0, -0.0]),
        ):
            for dtype in (np.float16, np.float32, np.float64, "int64", None):
                _same(
                    _native.grids_energy_cast_statistics(grid, dtype),
                    precision.cast_statistics(grid, dtype),
                )
            _same(_native.grids_energy_cast_statistics(grid), precision.cast_statistics(grid))
        for step in (0.0, np.inf, np.nan):
            if np.isinf(step):
                assert_same_bits(
                    _native.grids_energy_ulp_window_grid(9726.0, step, 5.0),
                    precision.ulp_window_grid(9726.0, step, 5.0),
                )
            else:
                _errors(
                    precision.ulp_window_grid,
                    _native.grids_energy_ulp_window_grid,
                    9726.0,
                    step,
                    5.0,
                )
    for grid in (np.array([]), np.array([1.0])):
        _errors(precision.cast_statistics, _native.grids_energy_cast_statistics, grid)
    for values in (
        [],
        [1.0],
        [0.0, np.nan, np.inf, 2.0],
        [0.2, 0.027, 0.01, 0.00012],
        [2.0, -4.0, np.nan, 160.0],
    ):
        ratios = precision.DEFAULT_SPACING_OVER_ULP[: len(values)]
        assert_same_bits(
            _native.grids_energy_loglog_slope(ratios, values),
            precision._loglog_slope(ratios, values),
        )
    for ratios, values in (
        ([2.0, 3.0], [0.1]),
        ([-1.0, 3.0], [0.1, 0.01]),
        ([0.0, 3.0], [0.1, 0.01]),
    ):
        _errors(precision._loglog_slope, _native.grids_energy_loglog_slope, ratios, values)


def test_line_observables_and_shape():
    grid = np.linspace(9000.0, 9200.0, 4001)
    cast = grid.astype(np.float32).astype(float)
    line = np.exp(-(((grid - 9100.0) / 10.0) ** 2))
    shifted = np.exp(-(((grid - 9100.5) / 10.0) ** 2))
    background = np.exp(-grid * 1e-4) * 0.2

    class Detector:
        def score(self, energies, density, *, fwhm_eV, scale):
            assert fwhm_eV is None and scale == 1.0
            return density * (1.0 - 5e-5 * energies)

    detector = Detector()
    name = "test_counts"
    scored = [
        (
            name,
            detector.score(grid, line, fwhm_eV=None, scale=1.0),
            detector.score(grid, background, fwhm_eV=None, scale=1.0),
        )
    ]
    _same(
        _native.grids_energy_spectrum_observables(grid, line, background, scored=scored),
        convergence.spectrum_observables(grid, line, background, detectors={name: detector}),
    )
    for energies, candidate, grid_candidate, ref in (
        (grid, line, None, line),
        (grid, 1.001 * line, None, line),
        (grid, shifted, cast, line),
        (grid, line, None, np.zeros_like(line)),
        (grid[:1], line[:1], None, line[:1]),
    ):
        _same(
            _native.grids_energy_lineshape_deviation(
                energies, ref, candidate, candidate_nodes=grid_candidate
            ),
            convergence.lineshape_deviation(
                energies, ref, candidate, candidate_E_grid_eV=grid_candidate
            ),
        )
    # A plateau, a signed baseline, and an endpoint maximum exercise peak
    # selection, the global-max fallback, and half-prominence coordinates.
    grid = np.geomspace(20.0, 320.0, 7)
    for values in (
        [0.0, 3.0, 3.0, 1.0, 5.0, 2.5, 0.0],
        [-1.0, 2.0, 0.0, -1.0, 1.0, 0.0, -2.0],
        [8.0, 2.0, 2.0, 1.0, 2.0, 1.0, 0.0],
        [0.0] * 7,
        [np.nan, 0.0, 2.0, 0.0, 1.0, 0.0, 0.0],
    ):
        values = np.asarray(values)
        for prominence in (0.03, 1.1):
            kwargs = {"rel_prominence": prominence}
            _same(
                _native.grids_energy_spectrum_observables(grid, values, np.ones(7), **kwargs),
                convergence.spectrum_observables(grid, values, np.ones(7), detectors={}, **kwargs),
            )
    for inputs in ((grid, grid, grid[:2]), (grid[:0], grid[:0], grid[:0])):
        _errors(
            lambda *args: convergence.spectrum_observables(*args, detectors={}),
            _native.grids_energy_spectrum_observables,
            *inputs,
        )
        _errors(convergence.lineshape_deviation, _native.grids_energy_lineshape_deviation, *inputs)


def test_richardson_single_observable_thresholds():
    # The coarse tolerance is strict, equal second changes are accepted, and
    # the noise threshold is inclusive. Check both adjacent float64 values.
    cases = [
        ((1.0, 1.0, 1.0), 0.0, False),
        ((np.nan, np.inf, np.nan), 1.0, True),
        ((3.0, 1.0, np.inf), 1.0, False),
        ((1.0, 1.0, 3.0), 1.0, False),
    ]
    for value in (np.nextafter(1.0, 0.0), 1.0, np.nextafter(1.0, np.inf)):
        cases.extend((((value, 0.0, 0.0), 1.0, False), ((-1.0, 0.0, value), 2.0, False)))
    for value in (np.nextafter(0.1, 0.0), 0.1, np.nextafter(0.1, np.inf)):
        cases.append(((0.0, 0.0, value), 1.0, False))
    for values, atol, near_zero in cases:
        kwargs = {"rtol": 0.0, "atol": atol, "near_zero": near_zero}
        _same(
            _native.grids_energy_observable_verdict("width", values, **kwargs),
            asdict(convergence._observable_verdict("width", values, **kwargs)),
        )
    for values in ((1.0, 2.0), (1.0, 2.0, 3.0, 4.0)):
        _errors(
            convergence._observable_verdict,
            _native.grids_energy_observable_verdict,
            "yield",
            values,
            rtol=0.0,
            atol=0.0,
            near_zero=False,
        )


def test_coarsest_consistent_suffix():
    for spacings, passed in (
        ([], []),
        ([4.0, 2.0, 1.0], [True, False, True]),
        ([4.0, 2.0, 1.0], [True, True, False]),
        ([4.0, 2.0, 1.0], [True] * 3),
        ([4.0, 2.0], [False]),
        ([-0.0], [True]),
    ):
        _same(
            _native.grids_energy_coarsest_consistent(spacings, passed),
            convergence._coarsest_consistent(spacings, passed),
        )
    _errors(
        convergence._coarsest_consistent,
        _native.grids_energy_coarsest_consistent,
        [4.0, 2.0],
        [True],
    )


def _richardson_report(rows, **kwargs):
    rungs = [
        convergence.Rung(spacing, 2, 0.0, 1.0, values, {}, 0.0, 0.0, None)
        for spacing, values in rows
    ]
    expected = convergence.richardson_acceptance(rungs, **kwargs).to_dict()
    del expected["rungs"]  # Only the numeric fields cross the native boundary.
    _same(_native.grids_energy_richardson_acceptance(rows, **kwargs), expected)


def test_richardson_reports():
    gated = {
        "yield": "intrinsic_source",
        "fwhm_eV": "shape",
        "continuum_yield": "intrinsic_source",
        "timepix3_continuum_counts": "detected_counts",
    }
    floor_yield = convergence.DEFAULT_YIELD_FLOOR
    for finest_yield in (
        np.nextafter(floor_yield, 0.0),
        floor_yield,
        np.nextafter(floor_yield, np.inf),
        np.nan,
    ):
        rows = [
            (
                h,
                {
                    "yield": 1.0,
                    "fwhm_eV": width,
                    "continuum_yield": finest_yield,
                    "timepix3_continuum_counts": np.nan,
                },
            )
            for h, width in ((8.0, 10.10), (4.0, 10.05), (2.0, 10.045), (1.0, 10.045))
        ]
        _richardson_report(rows, gated=gated)
        _richardson_report(
            rows,
            gated=gated,
            diagnostics={"fwhm_eV": 0.1, "continuum_yield": 0.0},
            rtol={"shape": 0.01},
            atol={"fwhm_eV": 0.02},
            yield_floor=0.0,
        )
        _richardson_report(rows[:2], gated=gated)
    names = convergence.GATED_OBSERVABLES
    all_observables = [
        (h, {name: (1.0 if name != "yield" else value) for name in names})
        for h, value in zip((8.0, 4.0, 2.0, 1.0, 0.5), (1.0, 1.1, 1.01, 1.0009, 1.0), strict=True)
    ]
    _richardson_report(all_observables)
    _richardson_report(all_observables[::-1])
    _richardson_report([], gated={}, diagnostics={"missing": 0.09})
    _richardson_report(all_observables, gated={}, diagnostics={})
    custom = [(4.0, {"custom": 4.0}), (2.0, {"custom": 3.0}), (1.0, {"custom": 3.0})]
    _richardson_report(custom, gated={"custom": "extra"}, rtol={"extra": 0.6})
    for gates in ({"yield": "unknown"}, {"missing": "shape"}):
        rungs = [
            convergence.Rung(h, 2, 0.0, 1.0, values, {}, 0.0, 0.0, None) for h, values in custom
        ]
        _errors(
            partial(convergence.richardson_acceptance, rungs),
            partial(_native.grids_energy_richardson_acceptance, custom),
            gated=gates,
        )
