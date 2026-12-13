"""#2040 exact wide-band trial dispatch and GPU parity with the original tree."""

from contextlib import nullcontext

import numpy as np
import pytest

from pyrite._backend import BACKEND, REAL
from pyrite._bremslib_reduced_energy import SMALL_REDUCED_ENERGY_NODES
from pyrite._bremslib_table import STAGED_RATIO_COUNT
from pyrite.montecarlo.spectrum import brem_events
from pyrite.montecarlo.spectrum._brem_primary_bands import (
    _PackedBandWeights,
    _prepare_primary_bands,
    _short_band_split_override,
    _wide_band_scene,
    _wide_band_trial,
)
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _segments

_CUDA = pytest.mark.skipif(BACKEND.name != "cuda" or REAL != np.float32, reason="needs CUDA FP32")


def test_trial_requires_exact_scene_and_packed_source():
    def flags(offsets=(0, 16, 32, 496), unit=True, sorted_nodes=True):
        packed = _PackedBandWeights(
            np.ones(offsets[-1]), np.asarray(offsets, dtype=np.uint32), unit, sorted_nodes
        )
        return _prepare_primary_bands(packed, None, 1, True, lambda: None, band_dtype=np.float64)[
            3
        ][2:]

    tungsten = (0, 64, 96, 560)
    with pytest.raises(ValueError, match="unknown wide-band"):
        with _wide_band_trial("other"):
            pass
    with _wide_band_trial("B10"):
        assert flags()[-1] is None
        with _wide_band_scene("Si"), _short_band_split_override():
            assert flags() == (True, True, 14)
            assert flags(unit=False)[-1] is None
            assert flags(sorted_nodes=False)[-1] is None
            assert flags(tungsten)[-1] is None
            assert flags((0, 16, 32, 495))[-1] is None
        with _wide_band_scene("W"):
            assert flags(tungsten) == (True, False, 74)
            assert flags()[-1] is None
    assert flags() == (True,)


def _cells(grid):
    rng = np.random.default_rng(188810)
    if grid == "library":
        nominal = np.r_[0.0, SMALL_REDUCED_ENERGY_NODES, np.arange(1, 10) / 10, 0.95, 0.975, 1]
    else:
        nominal = np.linspace(0.0, 1.0, STAGED_RATIO_COUNT)
        if grid == "duplicate":
            nominal[9] = nominal[8]
    nominal = nominal.astype(np.float32)
    tops = np.asarray([0.99, 0.9999], dtype=np.float32)
    knots = np.r_[nominal, tops]
    reduced = np.r_[
        knots,
        np.nextafter(knots, np.float32(-np.inf)),
        np.nextafter(knots, np.float32(np.inf)),
        rng.uniform(0, 1, 127),
    ].astype(np.float32)
    mix = np.asarray([0.0, 0.125, 0.5, 1.0], dtype=np.float32)
    shape = (mix.size, nominal.size)
    lower = (10.0 ** rng.uniform(-10, 10, shape)).astype(np.float32)
    upper = (10.0 ** rng.uniform(-10, 10, shape)).astype(np.float32)
    lower[:, 4:6] = upper[:, 4:6] = 0.0
    lower[1, -1] = upper[2, -1] = 0.0
    return nominal, reduced, tops, mix, lower.reshape(-1), upper.reshape(-1)


@pytest.mark.hardware
@_CUDA
@pytest.mark.parametrize("grid", ["library", "linear", "duplicate"])
def test_shared_bracket_preserves_scalar_bits_on_gpu(grid):
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum.brem_band_jit import _bremslib_scaled_pair
    from pyrite.montecarlo.spectrum.brem_jit_kernel import _bremslib_scaled_scalar

    @jit.rawkernel()
    def evaluate(nominal, reduced, tops, mix, lower, upper, expected, actual):
        index = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        if index < actual.size:
            row = index // reduced.size
            x = reduced[index % reduced.size]
            a = _bremslib_scaled_scalar(x, tops[0], row, lower, nominal)
            b = _bremslib_scaled_scalar(x, tops[1], row, upper, nominal)
            expected[index] = a + mix[row] * (b - a)
            actual[index] = _bremslib_scaled_pair(
                x, tops[0], tops[1], row, lower, upper, nominal, mix[row]
            )

    cp = BACKEND.xp
    data = tuple(cp.asarray(x) for x in _cells(grid))
    count = data[1].size * data[3].size
    expected, actual = cp.empty(count, dtype=cp.float32), cp.empty(count, dtype=cp.float32)
    evaluate(((count + 127) // 128,), (128,), (*data, expected, actual))
    np.testing.assert_array_equal(
        cp.asnumpy(actual).view(np.uint32), cp.asnumpy(expected).view(np.uint32)
    )


@pytest.mark.slow
@pytest.mark.hardware
@_CUDA
@pytest.mark.parametrize(("symbol", "z", "widths"), [("Si", 14, (16, 16)), ("W", 74, (64, 32))])
def test_cuda_trial_matches_ordered_rows_and_tail(monkeypatch, symbol, z, widths):
    from pyrite.montecarlo.spectrum import brem_band_jit as band
    from pyrite.montecarlo.spectrum._brem_band_batch import DEFAULT_BAND_ROWS

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=z)
    n_rows = DEFAULT_BAND_ROWS + 1
    energies = np.array([12.0, 16.0, 24.0, 32.0, 100.0, 190.0])
    segments = _segments(n=n_rows, n_electrons=energies.size + 1)
    segments["elec_id"] = np.arange(n_rows) % energies.size
    segments["E_keV"] = energies[segments["elec_id"]]
    segments["layer"] = np.zeros(n_rows, dtype=int)
    grids = [
        np.linspace(1e3, 16e3, widths[0]),
        np.linspace(17e3, 32e3, widths[1]),
        np.linspace(33e3, 190e3, 464),
    ]
    rules = [(grid, np.ones_like(grid)) for grid in grids]
    rules[0][1][:-1] = 0.0
    group = band._group_primary_rows
    rows = []

    def capture(row_sum, *args):
        rows.append(BACKEND.xp.asnumpy(row_sum).view(np.uint32))
        return group(row_sum, *args)

    monkeypatch.setattr(band, "GROUPING", "ordered")
    monkeypatch.setattr(band, "_group_primary_rows", capture)

    def run():
        rows.clear()
        return brem_events._score_coupled_brem_bands(
            segments,
            rules,
            cutoff_eV=1000.0,
            bremslib_tables={symbol: table},
            composition=[(symbol, 0.1)],
            n_hat=np.array([0.6, 0.0, 0.8]),
            layers=[(0.0, 2000.0, [(symbol, 0.0)])],
            chunk=n_rows,
            unit_transmission=True,
        )

    with _short_band_split_override() if symbol == "Si" else nullcontext():
        reference = run()
        expected = rows.copy()
        assert reference[0, 0] == 0 < reference[1, 0]
        assert np.all(reference[:4, 2] == 0) and np.all(reference[4:6, 2] > 0)
        assert np.all(np.isfinite(reference)) and np.all(reference >= 0)
        for variant in ("main", "B10", "B13", "B10_B13"):
            with _wide_band_trial(variant) as hits, _wide_band_scene(symbol):
                for _ in range(2):
                    np.testing.assert_array_equal(run().view(np.uint64), reference.view(np.uint64))
                    for result, ref in zip(rows, expected, strict=True):
                        np.testing.assert_array_equal(result, ref)
            assert hits == {
                "split": 2 if symbol == "Si" else 0,
                "ordinary": 2 if symbol == "Si" else 4,
                "refused": 0,
            }
        with _wide_band_trial("B10_B13") as hits:
            np.testing.assert_array_equal(run().view(np.uint64), reference.view(np.uint64))
        assert hits == {"split": 0, "ordinary": 0, "refused": 2}
