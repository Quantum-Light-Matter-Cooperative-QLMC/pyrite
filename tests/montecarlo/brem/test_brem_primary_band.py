"""Primary identities and FP64 moments for fused band quadrature (#938)."""

import os
import warnings

import numpy as np
import pytest

from pyrite._backend import BACKEND, CUPY_BACKENDS, REAL
from pyrite.montecarlo.spectrum import brem, brem_events
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.montecarlo.brem.test_brem_photon_blocking import _LAYERS, _segments

# FP32 cells and portable GEMV have different operation/reduction order.
# 128 eps bounds < 500 positive quadrature terms with tree reduction; moments
# double the relative score perturbation. FP64 primary accumulation is required.
_RTOL = 128 * np.finfo(np.float32).eps


def test_requested_backend_precision():
    requested = os.environ.get("PYRITE_TEST_BACKEND", "cpu")
    assert BACKEND.name == requested
    if requested in CUPY_BACKENDS:
        expected = np.float64 if os.environ.get("PYRITE_FP64") == "1" else np.float32
        assert np.dtype(REAL) == np.dtype(expected)
        from pyrite.montecarlo.spectrum import brem_band_jit

        assert brem_band_jit.ROW_ACCUMULATION_DTYPE == np.float32
        assert brem._BAND_PRIMARY_DTYPE == np.float64
    print(f"band-test backend={BACKEND.name} REAL={np.dtype(REAL)}")


@pytest.fixture
def table():
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)


@pytest.mark.parametrize("absorbing", [False, True])
def test_coupled_bands_share_one_cupy_scorer_call(monkeypatch, table, absorbing):
    segments = _segments(n=97, n_electrons=6)
    segments["elec_id"] %= 5  # Keep primary 5 in the output without any rows.
    segments["E_repr_keV"] = segments["E_keV"] * 0.99
    segments["E_repr_keV"][0] = 100.0  # The weighted k == T node must still score.
    segments["radiative"] = {
        "model": "bremslib-soft-hard",
        "cutoff_eV": 1000.0,
        "bremslib_tables": (("C", 6, table.key, table.digest),),
    }
    grids = [
        np.linspace(lo, hi, size)
        for lo, hi, size in [
            (1100.0, 10000.0, 19),
            (11000.0, 20000.0, 41),
            (21000.0, 150000.0, 65),
        ]
    ]
    grids[-1] = np.sort(np.append(grids[-1], 100_000.0))
    rules = [None, *((grid, np.gradient(grid)) for grid in grids)]
    kwargs = dict(
        cutoff_eV=1000.0,
        bremslib_tables={"C": table},
        composition=[("C", 0.1)],
        n_hat=np.array([0.6, 0.0, 0.8]),
        layers=[(0.0, 2000.0, [("C", 0.1 if absorbing else 0.0)])],
        chunk=1000,
    )
    reference = np.column_stack(
        [
            np.zeros(segments["Ne"]),
            *(
                mc_coupled_brem_spectrum(segments, grid, electron_band_weights=q, **kwargs)
                for grid, q in rules[1:]
            ),
        ]
    )
    calls = []

    def counted(segments, grid, **kwargs):
        calls.append(grid.size)
        return mc_coupled_brem_spectrum(segments, grid, **kwargs)

    monkeypatch.setattr(brem_events, "mc_coupled_brem_spectrum", counted)
    values = brem_events._score_coupled_brem_bands(
        segments, rules, unit_transmission=not absorbing, **kwargs
    )
    if brem_events._packed_band_backend() and brem._jit_reduction_enabled():
        assert calls == [126]
    else:
        assert calls == [19, 41, 66]
    assert values.dtype == np.float64
    np.testing.assert_array_equal(values[:, 0], 0.0)
    np.testing.assert_array_equal(values[5], 0.0)
    np.testing.assert_allclose(values, reference, rtol=2e-13)
    np.testing.assert_allclose((values**2).sum(axis=0), (reference**2).sum(axis=0), rtol=4e-13)


@pytest.mark.parametrize("n_bands", [1, 2])
def test_source_bands_score_whole_rows_without_escape(monkeypatch, table, n_bands):
    if not brem_events._packed_band_backend() or not brem._jit_reduction_enabled():
        pytest.skip("unit-transmission band kernel requires CUDA/ROCm FP32")
    from pyrite.montecarlo.spectrum import brem_band_jit
    from pyrite.montecarlo.spectrum._brem_band_batch import band_batch_override

    segments = _segments(n=47, n_electrons=5)
    segments["crystal_width_ang"] = 100.0
    segments["crystal_height_ang"] = 100.0
    grids = [np.linspace(1e3, 1e4, 19), np.linspace(11e3, 90e3, 41)][:n_bands]
    rules = [(grid, np.gradient(grid)) for grid in grids]
    kwargs = dict(
        cutoff_eV=1000.0,
        bremslib_tables={"C": table},
        composition=[("C", 0.1)],
        n_hat=np.array([1.0, 1.0, 0.01]),
        layers=[(0.0, 2000.0, [("C", 0.0)])],
        chunk=1000,
    )
    monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")
    reference = brem_events._score_coupled_brem_bands(segments, rules, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail("source bands evaluated escape geometry or attenuation")

    monkeypatch.setattr(brem, "segment_escape_paths", forbidden)
    monkeypatch.setattr(brem, "_mu_total_inv_ang", forbidden)
    del segments["r_mid"]
    with band_batch_override(11) as batch:
        values = brem_events._score_coupled_brem_bands(
            segments, rules, unit_transmission=True, **kwargs
        )
    assert batch["launches"] == 5
    assert batch["rows"] == 47
    assert np.any(reference > 0.0)
    # Finite-box escape can split rows before FP32 quadrature on the reference path.
    np.testing.assert_array_equal(values == 0.0, reference == 0.0)
    np.testing.assert_allclose(values, reference, rtol=8 * np.finfo(np.float32).eps)


@pytest.mark.slow
def test_short_band_split_preserves_cutoff_rows_and_original_tail(monkeypatch, table):
    if not brem_events._packed_band_backend() or not brem._jit_reduction_enabled():
        pytest.skip("unit-transmission band kernel requires CUDA/ROCm FP32")
    from pyrite.montecarlo.spectrum import brem_band_jit
    from pyrite.montecarlo.spectrum._brem_band_batch import DEFAULT_BAND_ROWS
    from pyrite.montecarlo.spectrum._brem_primary_bands import _count_band_tiles

    # Each scored primary has one energy. Include partially truncated bands,
    # exact k == T endpoints, and an extra row that must use the original launch.
    n_rows = DEFAULT_BAND_ROWS + 1
    energies = np.array([12.0, 16.0, 24.0, 32.0, 100.0, 190.0])
    segments = _segments(n=n_rows, n_electrons=energies.size + 1)
    segments["elec_id"] = np.arange(n_rows) % energies.size
    segments["E_keV"] = energies[segments["elec_id"]]
    segments["layer"] = np.zeros(n_rows, dtype=int)
    grids = [np.linspace(1e3, 16e3, 16), np.linspace(17e3, 32e3, 16), np.linspace(33e3, 190e3, 464)]
    rules = [(grid, np.ones_like(grid)) for grid in grids]
    # The 16 keV node is counted at equality and omitted below the endpoint.
    rules[0][1][:-1] = 0.0
    kwargs = dict(
        cutoff_eV=1000.0,
        bremslib_tables={"C": table},
        composition=[("C", 0.1)],
        n_hat=np.array([0.6, 0.0, 0.8]),
        layers=[(0.0, 2000.0, [("C", 0.0)])],
        chunk=n_rows,
        unit_transmission=True,
    )
    original_kernel = brem_band_jit._band_kernel
    original_group = brem_band_jit._group_primary_rows
    launches = []
    rows = []

    def capture_kernel(*args, **kwargs):
        kernel = original_kernel(*args, **kwargs)

        def launch(grid, block, arguments, *, shared_mem):
            launches.append((grid, block))
            kernel(grid, block, arguments, shared_mem=shared_mem)

        return launch

    def capture_rows(row_sum, *args):
        rows.append(brem_band_jit.xp.asnumpy(row_sum).view(np.uint32))
        return original_group(row_sum, *args)

    monkeypatch.setattr(brem_band_jit, "_band_kernel", capture_kernel)
    monkeypatch.setattr(brem_band_jit, "_group_primary_rows", capture_rows)
    monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")
    with monkeypatch.context() as control:
        control.setattr(brem_band_jit, "_source_launch_eligible", lambda *_: False)
        reference = brem_events._score_coupled_brem_bands(segments, rules, **kwargs)
    assert launches == [((DEFAULT_BAND_ROWS, 3), (256,)), ((1, 3), (256,))]
    reference_rows, rows[:] = list(rows), []
    launches.clear()
    with _count_band_tiles() as tiles:
        candidate = brem_events._score_coupled_brem_bands(segments, rules, **kwargs)
    assert tiles == {"split": 1, "warp": 0, "standard": 1, "all_bands": 0, "fallback": 0}
    assert launches == [
        ((DEFAULT_BAND_ROWS, 2), (32,)),
        ((DEFAULT_BAND_ROWS, 1), (256,)),
        ((1, 3), (256,)),
    ]
    assert reference[0, 0] == 0.0 < reference[1, 0]
    assert np.all(reference[:4, 2] == 0.0) and np.all(reference[4:6, 2] > 0.0)
    np.testing.assert_array_equal(candidate.view(np.uint64), reference.view(np.uint64))
    for actual, expected in zip(rows, reference_rows, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("nodes", [64, 176, 496])
@pytest.mark.parametrize("layered,plasma", [(False, 0.0), (True, 0.0), (True, 30.0)])
def test_band_primary_parity_and_moments(monkeypatch, table, nodes, layered, plasma):
    segments = _segments(n=53, n_electrons=7)
    # Unsorted original IDs, missing histories 1/4/6, and excluded ID 8.
    segments["elec_id"] = np.resize([5, 0, 2, 8, 3], 53)
    segments["E_repr_keV"] = segments["E_keV"] * 0.99
    grid = np.geomspace(1000.0, 190000.0, nodes)
    weights = np.gradient(grid)
    weights[::7] = 0
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        electron_band_weights=weights,
        layers=_LAYERS if layered else None,
        dielectric_plasma_eV=plasma,
        electron_limit=7,
        chunk=11,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", False)
    reference = brem.mc_brem_spectrum(segments, grid, **kwargs)
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    if BACKEND.name in CUPY_BACKENDS and np.dtype(REAL) == np.dtype(np.float32):

        def dense_forbidden(*args, **kwargs):
            raise AssertionError("supported fused band path allocated dense cells")

        monkeypatch.setattr(brem, "evaluate_bremslib", dense_forbidden)
    candidate = brem.mc_brem_spectrum(segments, grid, **kwargs)
    assert candidate.dtype == np.float64
    np.testing.assert_array_equal(candidate[[1, 4, 6]], 0)
    np.testing.assert_allclose(candidate, reference, rtol=_RTOL)
    np.testing.assert_allclose(candidate.sum(), reference.sum(), rtol=_RTOL)
    np.testing.assert_allclose(candidate @ candidate, reference @ reference, rtol=2 * _RTOL)
    np.testing.assert_allclose(candidate.mean(), reference.mean(), rtol=_RTOL)

    def rse(x):
        return np.std(x, ddof=1) / np.sqrt(x.size) / x.mean()

    np.testing.assert_allclose(rse(candidate), rse(reference), rtol=4 * _RTOL)


def test_coupled_band_fallback_and_empty(monkeypatch, table):
    segments = _segments(n=23, n_electrons=4)
    segments["E_keV"][0] = 400.0  # outside staged table: EEDL fallback
    segments["radiative"] = {
        "model": "bremslib-soft-hard",
        "cutoff_eV": 20000.0,
        "bremslib_tables": (("C", 6, table.key, table.digest),),
    }
    grid = np.geomspace(1000, 180000, 64)
    kwargs = dict(
        cutoff_eV=20000,
        composition=[("C", 0.1)],
        bremslib_tables={"C": table},
        electron_band_weights=np.gradient(grid),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", False)
        reference = mc_coupled_brem_spectrum(segments, grid, **kwargs)
        monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
        candidate = mc_coupled_brem_spectrum(segments, grid, **kwargs)
    np.testing.assert_allclose(candidate, reference, rtol=_RTOL)
    empty = {k: v[:0] if isinstance(v, np.ndarray) else v for k, v in segments.items()}
    np.testing.assert_array_equal(mc_coupled_brem_spectrum(empty, grid, **kwargs), np.zeros(4))


@pytest.mark.parametrize("geometry", ["finite", "groove"])
def test_band_escape_splitting_cutoff_and_tiny_endpoint(monkeypatch, table, geometry):
    from tests.montecarlo.brem.test_brem_photon_blocking import _GROOVE, _GROOVE_N_HAT

    segments = _segments(n=37, thickness=20000.0)
    segments["layer"] = np.zeros(37, dtype=int)
    segments["E_keV"][0] = 190.0
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        E_cut_keV=30.0,
    )
    if geometry == "finite":
        segments.update(crystal_width_ang=100.0, crystal_height_ang=100.0)
        kwargs["n_hat"] = np.array([0.6, 0.0, 0.8])
    else:
        kwargs.update(groove=_GROOVE, n_hat=_GROOVE_N_HAT)
    grid = np.r_[1000.0, 30000.0, 189999.99, 190000.0, 190000.01, 300000.0]
    weights = np.array([1e-25, 1.0, 1e-15, 1.0, 1.0, 1.0])
    kwargs["electron_band_weights"] = weights
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", False)
    reference = brem.mc_brem_spectrum(segments, grid, **kwargs)
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    candidate = brem.mc_brem_spectrum(segments, grid, **kwargs)
    np.testing.assert_allclose(candidate, reference, rtol=_RTOL)


@pytest.mark.parametrize("model", ["bremslib", "eedl"])
@pytest.mark.parametrize("layered", [False, True])
def test_band_primary_values_do_not_depend_on_row_slicing(monkeypatch, table, model, layered):
    """#1253: an electron's band value is bit-identical whatever row chunk the
    reduction uses and whatever electron prefix the transport chunk holds.

    Chunk 1 with two absorbing layers is the case where a BLAS product would
    take its one-row (gemv) path and round differently from the many-row one.
    """
    n, n_electrons = 300, 25
    segments = _segments(n=n, n_electrons=n_electrons, seed=507)
    segments["E_repr_keV"] = segments["E_keV"] * 0.995
    order = np.argsort(segments["elec_id"], kind="stable")  # electron-major rows
    segments = {k: v[order] if isinstance(v, np.ndarray) else v for k, v in segments.items()}
    grid = np.geomspace(1000.0, 190000.0, 500)
    kwargs = dict(
        composition=[("C", 0.1), ("N", 0.05)],
        cross_section_model=model,
        bremslib_tables={"C": table, "N": table} if model == "bremslib" else None,
        electron_band_weights=np.where(np.arange(grid.size) % 5, np.gradient(grid), 0.0),
        layers=_LAYERS if layered else None,
        photon_block=40,
        electron_limit=n_electrons,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", False)
    reference = brem.mc_brem_spectrum(segments, grid, chunk=n, **kwargs)
    assert np.count_nonzero(reference) > n_electrons // 2
    for chunk in (1, 4, 13):
        sliced = brem.mc_brem_spectrum(segments, grid, chunk=chunk, **kwargs)
        np.testing.assert_array_equal(sliced, reference)
    cut = int(np.searchsorted(segments["elec_id"], 4))  # electrons 0-3 | 4-24
    head = {k: v[:cut] if isinstance(v, np.ndarray) else v for k, v in segments.items()}
    prefix = brem.mc_brem_spectrum(head, grid, chunk=7, **kwargs)
    np.testing.assert_array_equal(prefix[:4], reference[:4])


@pytest.mark.parametrize("layered", [False, True])
def test_band_primary_value_of_a_one_row_call(monkeypatch, table, layered):
    """#1253: a call holding one emitting row (a one-electron chunk, or one
    layer of it) gives that row's band value bit for bit as a larger call."""
    segments = _segments(n=200, n_electrons=40, seed=11)
    grid = np.geomspace(1000.0, 190000.0, 400)
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        electron_band_weights=np.gradient(grid),
        layers=_LAYERS if layered else None,
        electron_limit=40,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", False)
    ids = segments["elec_id"]
    for row in range(40):
        partner = int(np.flatnonzero(ids != ids[row])[0])
        values = []
        for rows in ([row], [row, partner]):
            subset = {k: v[rows] if isinstance(v, np.ndarray) else v for k, v in segments.items()}
            values.append(brem.mc_brem_spectrum(subset, grid, **kwargs)[ids[row]])
        assert values[0] == values[1]


@pytest.mark.parametrize(
    "weights,span",
    [
        ([0.0, 0.0], [0, 0]),
        ([0.0, -0.0, 1.0, 0.0], [2, 3]),
        ([0.0, 1.0, 0.0, 2.0, 0.0], [1, 4]),
        ([1.0, 2.0, 3.0], [0, 3]),
    ],
)
def test_band_span_keeps_original_indices_and_interior_gaps(weights, span):
    from pyrite.montecarlo.spectrum._brem_primary_bands import _fused_band_launch

    host = np.array(weights)
    device = BACKEND.xp.asarray(host)
    values, offsets = _fused_band_launch(device, host)
    assert values is device
    np.testing.assert_array_equal(BACKEND.to_cpu(offsets), np.array(span, dtype=np.uint32))


@pytest.mark.parametrize("head,tail", [(0, 0), (3, 1), (3, 300), (257, 1), (255, 239)])
def test_band_trailing_zero_nodes_are_skipped_bitwise(monkeypatch, table, head, tail):
    """Both ends can move without changing any lane sum, even across a wrap."""
    if BACKEND.name not in CUPY_BACKENDS or np.dtype(REAL) != np.dtype(np.float32):
        pytest.skip("fused band kernel is GPU FP32 only")
    from pyrite.montecarlo.spectrum import brem_band_jit

    segments = _segments(n=257, n_electrons=7)
    grid = np.geomspace(1000.0, 190000.0, 496)
    weights = np.gradient(grid)
    weights[:head] = 0
    weights[weights.size - tail :] = 0
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        electron_band_weights=weights,
        layers=_LAYERS,
        electron_limit=7,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    original = brem_band_jit.run_bremslib_band_kernel
    spans = []

    def launch(arguments, band_weights, row_electron, out, n_threads, *, full):
        values, offsets = band_weights
        spans.append((int(offsets[0]), int(offsets[-1])))
        if full:
            offsets = brem_band_jit.xp.asarray([0, values.size], dtype=np.uint32)
        return original(arguments, (values, offsets), row_electron, out, n_threads)

    monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")  # CUDA default is atomic
    monkeypatch.setattr(brem_band_jit, "run_bremslib_band_kernel", lambda *a: launch(*a, full=True))
    reference = brem.mc_brem_spectrum(segments, grid, **kwargs)
    monkeypatch.setattr(
        brem_band_jit, "run_bremslib_band_kernel", lambda *a: launch(*a, full=False)
    )
    candidate = brem.mc_brem_spectrum(segments, grid, **kwargs)
    assert set(spans) == {(head, grid.size - tail)}
    assert np.any(candidate)
    # Row sums are bitwise equal and the ordered route sums primaries in row order (#1621).
    np.testing.assert_array_equal(candidate, reference)


@pytest.mark.parametrize("plasma", [0.0, 2000.0])
def test_band_zero_transmission_cells_are_skipped_bitwise(monkeypatch, table, plasma):
    """Skipping exactly absorbed cells keeps FP32 row sums bitwise (#1589).

    A 100 um W absorber drives the FP32 escape factor of soft, deep cells to
    exact zero (optical depth > 110, beyond FP32 ``expf`` underflow) while
    hard or shallow cells still escape, so both kernel branches run. Half the
    rows sit within 0.2 um of the surface so soft cells also escape. The large
    plasma energy stands in for the multi-MeV dielectric scale of production W
    (the synthetic table stops near 200 keV): there an unhoisted
    ``k**2 + scale**2`` FMA changed escaping soft cells by one ulp.
    """
    if BACKEND.name not in CUPY_BACKENDS or np.dtype(REAL) != np.dtype(np.float32):
        pytest.skip("fused band kernel is GPU FP32 only")
    from pyrite.montecarlo.spectrum import brem_band_jit

    thickness = 1.0e6
    segments = _segments(n=257, n_electrons=7, thickness=thickness)
    segments["layer"] = np.zeros(257, dtype=int)
    segments["r_mid"][::2, 2] *= 2e-3
    grid = np.geomspace(100.0, 190000.0, 496)
    kwargs = dict(
        composition=[("C", 0.1)],
        cross_section_model="bremslib",
        bremslib_tables={"C": table},
        electron_band_weights=np.gradient(grid),
        layers=[(0.0, thickness, [("W", 0.0632)])],
        dielectric_plasma_eV=plasma,
        electron_limit=7,
    )
    monkeypatch.setattr(brem, "_USE_JIT_BREM_REDUCTION", True)
    original = brem_band_jit.run_bremslib_band_kernel
    absorbed = []

    def launch(arguments, band_weights, row_electron, out, n_threads):
        xp = brem_band_jit.xp
        n_layers, n_energies = int(arguments[24]), int(arguments[9].size)
        paths = arguments[7].reshape(-1, 2, n_layers).astype(np.float64)
        mu = arguments[8].reshape(n_layers, n_energies).astype(np.float64)
        tau = xp.minimum(paths[:, 0, :] @ mu, paths[:, 1, :] @ mu)
        absorbed.append((int((tau > 110.0).sum()), int(tau.size)))
        return original(arguments, band_weights, row_electron, out, n_threads)

    group_rows = brem_band_jit._group_rows_ordered
    row_sums = []

    def grouped(row_sum, row_electron, out, n_bands):
        row_sums.append(brem_band_jit.xp.asnumpy(row_sum).copy())
        return group_rows(row_sum, row_electron, out, n_bands)

    monkeypatch.setattr(brem_band_jit, "run_bremslib_band_kernel", launch)
    monkeypatch.setattr(brem_band_jit, "_group_rows_ordered", grouped)
    monkeypatch.setattr(brem_band_jit, "GROUPING", "ordered")  # CUDA default is atomic
    monkeypatch.setattr(brem_band_jit, "_EVALUATE_ABSORBED", True)
    reference = brem.mc_brem_spectrum(segments, grid, **kwargs)
    reference_rows, row_sums[:] = list(row_sums), []
    monkeypatch.setattr(brem_band_jit, "_EVALUATE_ABSORBED", False)
    candidate = brem.mc_brem_spectrum(segments, grid, **kwargs)
    assert absorbed and all(0 < zero < cells for zero, cells in absorbed)
    assert np.all(np.isfinite(reference)) and np.any(reference)
    # Row sums are bitwise equal and the ordered route sums primaries in row order (#1621).
    assert len(row_sums) == len(reference_rows) > 0
    for rows, expected in zip(row_sums, reference_rows, strict=True):
        np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(candidate, reference)


@pytest.mark.parametrize("n_bands", [1, 2])
def test_band_row_grouping_routes(n_bands):
    """Ordered grouping adds each bin's rows in row order, as ``np.bincount`` (#1621).

    Unsorted primaries, an empty primary and an out-of-range id; the result
    and ``out``'s prior contents are added once, bitwise as the host. The
    atomic route (CUDA default) agrees to FP64 summation order.
    """
    if BACKEND.name not in CUPY_BACKENDS:
        pytest.skip("JIT band grouping is GPU only")
    from pyrite.montecarlo.spectrum import brem_band_jit

    xp = brem_band_jit.xp
    rng = np.random.default_rng(1621)
    n_rows, n_primaries = 4099, 7
    primary = rng.integers(0, n_primaries, n_rows)
    primary[primary == 3] = 4
    primary[17] = n_primaries  # dropped
    row_sum = (rng.lognormal(0.0, 3.0, n_rows * n_bands) * 1e-3).astype(np.float32)
    prior = rng.normal(size=(n_primaries, n_bands))
    out = xp.asarray(prior)
    brem_band_jit._group_rows_ordered(
        xp.asarray(row_sum), xp.asarray(primary.astype(np.int64)), out, n_bands
    )
    index = primary[:, None] * n_bands + np.arange(n_bands)
    totals = np.bincount(
        index.ravel(), weights=row_sum.astype(np.float64), minlength=(n_primaries + 1) * n_bands
    )
    expected = prior + totals[: n_primaries * n_bands].reshape(n_primaries, n_bands)
    np.testing.assert_array_equal(xp.asnumpy(out), expected)
    assert np.all(expected[3] == prior[3])
    atomic = xp.asarray(prior)
    keep = primary < n_primaries
    kept_sum = row_sum.reshape(n_rows, n_bands)[keep].ravel()
    brem_band_jit._group_rows_atomic(
        xp.asarray(kept_sum), xp.asarray(primary[keep].astype(np.int64)), atomic, n_bands
    )
    # Atomics add the same terms in scheduling order: FP64 summation order only.
    np.testing.assert_allclose(xp.asnumpy(atomic), expected, rtol=1e-12, atol=1e-12)
    route = "ordered" if xp.cuda.runtime.is_hip else "atomic"
    assert brem_band_jit.grouping_route() == route
