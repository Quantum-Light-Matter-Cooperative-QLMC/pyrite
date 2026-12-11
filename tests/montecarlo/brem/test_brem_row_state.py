"""One-launch BremsLib row state equals the array route bitwise (#1996)."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL
from pyrite.montecarlo.spectrum import _brem_row_state, brem, brem_events
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table, stage_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _segments

_GPU_FP32 = BACKEND.name in CUPY_BACKENDS and np.dtype(REAL) == np.float32


@pytest.fixture
def table():
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)


def _array_route(monkeypatch):
    monkeypatch.setattr(_brem_row_state, "bremslib_row_state", lambda *args: None)


def _rows(xp, table):
    """Rows inside, on and outside the table's energy and angle nodes."""
    rng = np.random.default_rng(1996)
    staged = stage_bremslib_table(table)
    nodes = np.asarray(table.incident_energy_keV, dtype=np.float64)
    energy = np.concatenate(
        [
            rng.uniform(5.0, 250.0, 5000),
            nodes,
            [table.minimum_incident_energy_keV, table.maximum_incident_energy_keV, 1e-35, 0.0],
        ]
    )
    angles = np.concatenate([rng.uniform(-1.0, 1.0, energy.size - 6), [1.0, -1.0, 0.0]])
    angles = np.concatenate([angles, np.cos(np.radians([30.0, 90.0, 179.0]))])
    length = rng.uniform(0.0, 50.0, energy.size)
    return (
        staged,
        xp.asarray(energy, dtype=REAL),
        xp.asarray(angles, dtype=np.float64),
        xp.asarray(length, dtype=REAL),
    )


def test_array_route_off_fp32_cupy(table):
    if _GPU_FP32:
        pytest.skip("covers the NumPy/FP64 route")
    staged, energy, cosine, length = _rows(np, table)
    assert _brem_row_state.bremslib_row_state(staged, energy, cosine, length, 0.5) is None


@pytest.mark.skipif(not _GPU_FP32, reason="fused row state is FP32 CuPy (CUDA/ROCm) only")
def test_fused_row_state_is_bitwise(monkeypatch, table):
    from pyrite.montecarlo.spectrum import brem_jit_kernel

    xp = brem_jit_kernel.xp
    staged, energy, cosine, length = _rows(xp, table)
    weight = np.float32(0.731)
    fused = _brem_row_state.bremslib_row_state(staged, energy, cosine, length, weight)
    assert fused is not None
    empty = _brem_row_state.bremslib_row_state(staged, energy[:0], cosine[:0], length[:0], weight)
    assert empty is not None and all(part.size == 0 for part in empty)
    _array_route(monkeypatch)
    expected = brem_jit_kernel._bremslib_row_arrays(staged, energy, cosine, length, weight)
    assert len(fused) == len(expected) == 7
    for got, want in zip(fused, expected, strict=True):
        assert got.dtype == want.dtype == np.float32
        assert got.flags.c_contiguous
        np.testing.assert_array_equal(xp.asnumpy(got), xp.asnumpy(want))


@pytest.mark.skipif(not _GPU_FP32, reason="fused row state is FP32 CuPy (CUDA/ROCm) only")
@pytest.mark.parametrize("absorbing", [False, True])
def test_band_scores_are_bitwise_with_batches(monkeypatch, table, absorbing):
    """Source and absorbing bands, several row batches and an empty primary."""
    from pyrite.montecarlo.spectrum import brem_band_jit
    from pyrite.montecarlo.spectrum._brem_band_batch import band_batch_override

    monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")
    segments = _segments(n=97, n_electrons=6)
    segments["elec_id"] %= 5
    segments["E_repr_keV"] = segments["E_keV"] * 0.99
    segments["radiative"] = {
        "model": "bremslib-soft-hard",
        "cutoff_eV": 1000.0,
        "bremslib_tables": (("C", 6, table.key, table.digest),),
    }
    grids = [np.linspace(1100.0, 10000.0, 19), np.linspace(11000.0, 150000.0, 65)]
    rules = [None, *((grid, np.gradient(grid)) for grid in grids)]
    kwargs = dict(
        cutoff_eV=1000.0,
        bremslib_tables={"C": table},
        composition=[("C", 0.1)],
        n_hat=np.array([0.6, 0.0, 0.8]),
        layers=[(0.0, 2000.0, [("C", 0.1 if absorbing else 0.0)])],
        chunk=1000,
        unit_transmission=not absorbing,
    )
    calls = []
    original = _brem_row_state.bremslib_row_state

    def counted(*args):
        calls.append(args[1].size)
        return original(*args)

    monkeypatch.setattr(_brem_row_state, "bremslib_row_state", counted)
    with band_batch_override(13):
        values = brem_events._score_coupled_brem_bands(segments, rules, **kwargs)
    assert calls and all(0 < rows <= 13 for rows in calls)
    _array_route(monkeypatch)
    with band_batch_override(13):
        reference = brem_events._score_coupled_brem_bands(segments, rules, **kwargs)
    assert brem._jit_reduction_enabled()
    assert np.any(reference > 0.0)
    np.testing.assert_array_equal(values, reference)
    np.testing.assert_array_equal(values[5], 0.0)
