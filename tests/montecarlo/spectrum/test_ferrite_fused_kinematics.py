"""Qualification for the serial fused CPU resonance bracket (#1813)."""

import numpy as np
import pytest

from pyrite._backend import REAL
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import _batched, _pair_mask
from tests.montecarlo.spectrum.test_layered_batched_route import (
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)


@pytest.fixture
def native():
    wheel = pytest.importorskip("_pyrite_ferrite")
    assert callable(getattr(wheel, "line_bracket_fused", None)), "Rebuild the Ferrite wheel"
    return wheel


@pytest.mark.parametrize("lo_keep", [8.0, 20.0])
def test_fused_bracket_preserves_kinematics_and_exceptional_queries(native, lo_keep):
    grid = np.array([10.0, 20.0, 20.0, 55.0, 60.0])
    omega = np.array(
        [
            [
                np.nextafter(10.0, -np.inf),
                10.0,
                np.nextafter(10.0, np.inf),
                20.0,
                np.nextafter(20.0, np.inf),
                55.0,
                np.nextafter(60.0, -np.inf),
                60.0,
            ],
            [-np.inf, -0.0, 0.0, 20.0, 40.0, 55.0, np.inf, np.nan],
            [11.0, 13.0, 21.0, 22.0, 45.0, 55.0, 56.0, 60.0],
        ]
    )
    delta = np.array(
        [
            [np.nan, np.inf, -np.inf, 0.0, -0.0, 0.125, 2.0, 0.25],
            [0.125, -0.125, 0.25, 2.0, 0.125, 0.0, 0.0, 0.125],
            [0.001] * 8,
        ]
    )
    grad2 = np.array([[0.0], [0.5], [1.0]])
    electron = np.array([[True], [True], [False]])
    hbarc, hi_keep = 1.0, 60.0
    with np.errstate(invalid="ignore"):
        magnitude = omega * np.sqrt(
            np.where(grad2 == 0.0, 1.0, 1.0 - 2.0 * delta + delta**2 * grad2)
        )
        energy = hbarc * omega
        keep = electron & (energy > lo_keep) & (energy > 10.0) & (energy < hi_keep)
    expected = (magnitude, energy, keep, *native.line_bracket(energy, grid))
    actual = native.line_bracket_fused(omega, delta, grad2, electron, grid, hbarc, lo_keep, hi_keep)

    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape and got.dtype == want.dtype
        if want.dtype == np.float64:
            np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
            valid = ~np.isnan(want)
            assert got[valid].tobytes() == want[valid].tobytes()
        else:
            assert got.tobytes() == want.tobytes()


def test_fused_bracket_accepts_empty_rows_and_rejects_wrong_row_shape(native):
    grid = np.array([1.0, 2.0])
    pairs = np.empty((0, 3))
    grad2 = np.empty((0, 1))
    electrons = np.empty((0, 1), dtype=bool)
    result = native.line_bracket_fused(pairs, pairs, grad2, electrons, grid, 1.0, 0.0, 10.0)
    assert all(array.shape == (0, 3) for array in result)

    with pytest.raises(ValueError, match="pair and row shapes"):
        native.line_bracket_fused(pairs, pairs, pairs, electrons, grid, 1.0, 0.0, 10.0)
    with pytest.raises(ValueError, match="at least two nodes"):
        native.line_bracket_fused(pairs, pairs, grad2, electrons, grid[:1], 1.0, 0.0, 10.0)


@pytest.mark.skipif(
    not _pair_mask.numpy_backend() or REAL != np.float64, reason="FP64 NumPy scorer only"
)
@pytest.mark.parametrize("packed", [False, True])
def test_fused_bracket_preserves_layered_scorer_order_and_audit(native, monkeypatch, packed):
    grid = np.arange(500.0, 4000.0, 8.0)
    hkls = HKLS + [tuple(-axis for axis in hkl) for hkl in HKLS]
    segments = _segments()
    original_tables = _batched._batched_tables
    original_reduce = _batched.accumulate_sincsq_windowed
    original_gather = native.line_gather
    original_fused = native.line_bracket_fused
    tables_used = []
    units = []
    gathers = []
    fused_calls = []

    def small_tables(st):
        tables = original_tables(st)
        tables.seg_block = 7
        tables_used.append((tuple(st.request.hkl_list), tables.ROW_TABLE.tobytes()))
        return tables

    def record_unit(energy, width, weights, *args):
        units.append(tuple(values.tobytes() for values in (energy, width, *weights)))
        return original_reduce(energy, width, weights, *args)

    def record_gather(*args):
        gathers.append(tuple(values.tobytes() for values in (*args[:5], args[-1])))
        return original_gather(*args)

    def record_fused(*args):
        fused_calls.append(args[0].shape)
        return original_fused(*args)

    def score():
        audit = {"start_eV": grid[0], "stop_eV": grid[-1], "n_electrons": 4}
        with np.errstate(over="ignore"):
            out = mc_cxr_spectrum(
                segments,
                grid,
                crystal="hopg",
                hkl_list=hkls,
                n_hat=TILTED_N_HAT,
                layers=LAYERS,
                components=True,
                truncation_audit=audit,
                B_ang2=0.8,
            )
        assert "electron_mass" in audit
        return (
            tuple(values.tobytes() for values in out),
            {key: np.asarray(values).tobytes() for key, values in audit.items()},
            tables_used.copy(),
            units.copy(),
            gathers.copy(),
        )

    monkeypatch.setattr(_batched, "_batched_tables", small_tables)
    monkeypatch.setattr(_batched, "accumulate_sincsq_windowed", record_unit)
    monkeypatch.setattr(native, "line_gather", record_gather)
    monkeypatch.setattr(native, "line_bracket_fused", record_fused)
    monkeypatch.setenv("PYRITE_FERRITE_CXR", "1")
    monkeypatch.setenv("PYRITE_FERRITE_CXR_MASK", str(int(packed)))
    monkeypatch.delenv("PYRITE_FERRITE_CXR_SPANS", raising=False)
    monkeypatch.delenv("PYRITE_FERRITE_CXR_FUSED_KINEMATICS", raising=False)
    expected = score()
    assert len(units) > 1 and gathers and tables_used and not fused_calls
    tables_used.clear()
    units.clear()
    gathers.clear()

    monkeypatch.setenv("PYRITE_FERRITE_CXR_FUSED_KINEMATICS", "1")
    assert score() == expected
    assert len(fused_calls) > 1
    if not packed:
        monkeypatch.setenv("PYRITE_FERRITE_CXR_SPANS", "1")
        with pytest.raises(RuntimeError, match="cannot be combined"):
            score()
