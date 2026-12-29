"""#2040 exact wide-band automatic dispatch and GPU parity with the original tree."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, REAL
from pyrite._bremslib_reduced_energy import SMALL_REDUCED_ENERGY_NODES
from pyrite._bremslib_table import STAGED_RATIO_COUNT
from pyrite.montecarlo.spectrum import brem_events
from pyrite.montecarlo.spectrum._brem_primary_bands import (
    _count_band_tiles,
    _PackedBandWeights,
    _prepare_primary_bands,
)
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _segments

_CUDA_OR_HIP = pytest.mark.skipif(
    BACKEND.name not in ("cuda", "rocm") or REAL != np.float32, reason="needs CuPy FP32"
)


@pytest.mark.parametrize(
    ("widths", "eligible", "prefix"),
    [
        ((16, 16, 464), True, 2),
        ((64, 32, 464), True, 0),
        ((1, 32, 24, 300, 400), True, 3),
        ((33, 32, 256), True, 0),
        ((32, 33, 256), True, 1),
        ((512,), True, 0),
        ((16, 16, 255), True, 2),
        ((32, 32), True, 2),
        ((16,), True, 1),
        ((48,), True, 0),
        ((0, 32, 256), False, 0),
    ],
)
def test_packed_source_layout_depends_only_on_work(widths, eligible, prefix):
    offsets = np.cumsum((0, *widths), dtype=np.uint32)

    def flags(unit=True, sorted_nodes=True):
        packed = _PackedBandWeights(np.ones(offsets[-1]), offsets, unit, sorted_nodes)
        return _prepare_primary_bands(packed, None, 1, True, lambda: None, band_dtype=np.float64)[
            3
        ][2:]

    assert flags() == (True, eligible, prefix)
    assert flags(unit=False) == (True, False, 0)
    assert flags(sorted_nodes=False) == (False, False, 0)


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
@_CUDA_OR_HIP
@pytest.mark.parametrize("grid", ["library", "linear", "duplicate"])
@pytest.mark.parametrize("route", [pytest.param("spectrum", marks=pytest.mark.slow), "band"])
def test_shared_bracket_preserves_scalar_bits_on_gpu(grid, route):
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum import brem_band_jit, brem_jit_kernel
    from pyrite.montecarlo.spectrum._brem_interpolate_jit import _bremslib_scaled_scalar

    module = brem_jit_kernel if route == "spectrum" else brem_band_jit
    pair = module._bremslib_scaled_pair

    @jit.rawkernel()
    def evaluate(nominal, reduced, tops, mix, lower, upper, expected, actual):
        index = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        if index < actual.size:
            row = index // reduced.size
            x = reduced[index % reduced.size]
            a = _bremslib_scaled_scalar(x, tops[0], row, lower, nominal)
            b = _bremslib_scaled_scalar(x, tops[1], row, upper, nominal)
            expected[index] = a + mix[row] * (b - a)
            actual[index] = pair(x, tops[0], tops[1], row, lower, upper, nominal, mix[row], nominal)

    cp = BACKEND.xp
    data = tuple(cp.asarray(x) for x in _cells(grid))
    count = data[1].size * data[3].size
    expected, actual = cp.empty(count, dtype=cp.float32), cp.empty(count, dtype=cp.float32)
    evaluate(((count + 127) // 128,), (128,), (*data, expected, actual))
    np.testing.assert_array_equal(
        cp.asnumpy(actual).view(np.uint32), cp.asnumpy(expected).view(np.uint32)
    )


@pytest.mark.hardware
@_CUDA_OR_HIP
@pytest.mark.parametrize("grid", ["library", "linear", "duplicate"])
def test_interval_lookup_preserves_shared_bracket_bits_on_gpu(grid):
    """#1888 B14 revisit: the bucket lookup must return the search's bracket."""
    from pyrite.montecarlo._cupy_jit import jit
    from pyrite.montecarlo.spectrum._brem_interpolate_jit import _scaled_pair
    from pyrite.montecarlo.spectrum.brem_band_jit import _interval_lut

    search, lookup = _scaled_pair(False), _scaled_pair(True)

    @jit.rawkernel()
    def evaluate(nominal, reduced, tops, mix, lower, upper, lut, expected, actual):
        index = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        if index < actual.size:
            row = index // reduced.size
            x = reduced[index % reduced.size]
            expected[index] = search(x, tops[0], tops[1], row, lower, upper, nominal, mix[row], lut)
            actual[index] = lookup(x, tops[0], tops[1], row, lower, upper, nominal, mix[row], lut)

    cp = BACKEND.xp
    data = tuple(cp.asarray(x) for x in _cells(grid))
    lut = _interval_lut(data[0])
    if grid == "duplicate":
        assert lut is None
        return
    assert lut is not None
    count = data[1].size * data[3].size
    expected, actual = cp.empty(count, dtype=cp.float32), cp.empty(count, dtype=cp.float32)
    evaluate(((count + 127) // 128,), (128,), (*data, lut, expected, actual))
    np.testing.assert_array_equal(
        cp.asnumpy(actual).view(np.uint32), cp.asnumpy(expected).view(np.uint32)
    )


@pytest.mark.hardware
@_CUDA_OR_HIP
def test_interval_lookup_cache_is_bounded_and_identity_keyed(monkeypatch):
    """#2054: one entry per staged grid object, evicted least recently used."""
    from pyrite.montecarlo.spectrum import brem_band_jit as band

    monkeypatch.setattr(band, "_LUT_CACHE", type(band._LUT_CACHE)())
    cp = BACKEND.xp
    host = _cells("library")[0]
    first = cp.asarray(host)
    lut = band._interval_lut(first)
    assert lut is not None and band._interval_lut(first) is lut
    grids = [cp.asarray(host) for _ in range(2 * band._LUT_CACHE_SIZE)]
    for grid in grids:
        np.testing.assert_array_equal(cp.asnumpy(band._interval_lut(grid)), cp.asnumpy(lut))
    assert len(band._LUT_CACHE) == band._LUT_CACHE_SIZE
    kept = [entry[0] for entry in band._LUT_CACHE.values()]
    assert all(a is b for a, b in zip(kept, grids[-band._LUT_CACHE_SIZE :], strict=True))


@pytest.mark.slow
@pytest.mark.hardware
@_CUDA_OR_HIP
@pytest.mark.parametrize(
    ("symbol", "z", "widths"),
    [
        ("Si", 14, (16, 16, 464)),
        ("W", 74, (64, 32, 464)),
        ("C", 6, (17, 32, 300)),
        ("C", 6, (33, 32, 256)),
        ("C", 6, (16, 16, 64)),
        ("C", 6, (16, 16, 32)),
        ("C", 6, (32, 33, 144)),
    ],
)
def test_automatic_bands_match_ordered_rows_and_tail(monkeypatch, symbol, z, widths):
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
        np.linspace(33e3, 190e3, widths[2]),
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
    lookups = []
    lut_argument = band._lut_argument

    def record_lookup(nominal, enabled):
        lut, used = lut_argument(nominal, enabled)
        lookups.append(used)
        return lut, used

    monkeypatch.setattr(band, "_lut_argument", record_lookup)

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

    with monkeypatch.context() as control:
        control.setattr(band, "_source_launch_eligible", lambda *_: False)
        reference = run()
        expected = rows.copy()
    # Scoring each band in its own launch (HIP before #2054) gives the same bits.
    with monkeypatch.context() as control:
        control.setattr(brem_events, "_packed_band_backend", lambda: False)
        np.testing.assert_array_equal(run().view(np.uint64), reference.view(np.uint64))
    assert reference[0, 0] == 0 < reference[1, 0]
    assert np.all(reference[:4, 2] == 0) and np.all(reference[4:6, 2] > 0)
    assert np.all(np.isfinite(reference)) and np.all(reference >= 0)
    # Direct scorer calls need neither a benchmark nor an observation context.
    for _ in range(2):
        np.testing.assert_array_equal(run().view(np.uint64), reference.view(np.uint64))
        for result, ref in zip(rows, expected, strict=True):
            np.testing.assert_array_equal(result, ref)
    lookups.clear()
    with _count_band_tiles() as counts:
        np.testing.assert_array_equal(run().view(np.uint64), reference.view(np.uint64))
    # The exact bucket lookup is adopted on HIP only (#2054; rejected on CUDA in #1888).
    assert lookups and all(used == (BACKEND.name == "rocm") for used in lookups)
    if max(widths) <= 32:
        expected_routes = {"warp": 2}
    elif widths[0] <= 32:
        expected_routes = {"split": 1, "standard": 1}
    else:
        expected_routes = {"all_bands": 2}
    assert {route: count for route, count in counts.items() if count} == expected_routes


@pytest.mark.hardware
@_CUDA_OR_HIP
def test_source_launch_requires_supported_device_and_arithmetic(monkeypatch):
    from pyrite.montecarlo.spectrum import brem_band_jit as band

    eligible = band._source_launch_eligible
    assert eligible(256, True, True)
    assert not eligible(128, True, True)
    assert not eligible(256, False, True)
    assert not eligible(256, True, False)
    with monkeypatch.context() as control:
        control.setattr(band, "_EVALUATE_ABSORBED", True)
        assert not eligible(256, True, True)
    with monkeypatch.context() as control:
        control.setattr(band, "ROW_ACCUMULATION_DTYPE", np.float64)
        assert not eligible(256, True, True)
