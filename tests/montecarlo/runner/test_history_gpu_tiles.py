"""CUDA tile geometry, host population reuse and actual CXR route parity."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, xp
from pyrite.montecarlo.spectrum.cxr import _history_population as population
from pyrite.montecarlo.spectrum.cxr._fiber_history import tilt_terms
from pyrite.montecarlo.spectrum.cxr._history_geometry_gpu import (
    batched_history_geometry,
    fused_history_gather,
    fused_history_geometry,
    history_geometry_route,
    history_gpu_available,
)


def test_population_cache_exact_order_and_scope():
    ids = np.array([9, 2, 9, 4], dtype=np.int64)
    token = population._CACHE.set({})
    try:

        def build():
            return object()

        def get(rows, seed=101):
            return population.memo_population("test", rows, (seed,), build, bytes_per_id=8)

        first = get(ids)
        assert get(ids.copy()) is first
        assert get(ids[::-1]) is not first
        assert get(ids, 102) is not first
        for i in range(10):
            get(ids, i)
        assert len(population._CACHE.get()) <= population._MAX_ENTRIES
    finally:
        population._CACHE.reset(token)
    assert get(ids) is not first


@pytest.mark.parametrize("stage", ["gather", "reuse", "batch"])
def test_tile_stage_is_backend_qualified(monkeypatch, stage):
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "1")
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", stage)
    assert history_geometry_route() == (
        f"{BACKEND.name}-fused-{stage}-v1" if history_gpu_available() else "reference"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gpu_tile_gather_and_dots(dtype):
    if not history_gpu_available():
        pytest.skip("CUDA history tiles")
    phi = xp.linspace(0.0, 1.0, 13, dtype=np.float64)
    c, s = xp.cos(phi), xp.sin(phi)
    n = xp.asarray([0.6, 0.0, 0.8], dtype=np.float64)
    terms = tilt_terms(xp.stack((phi * 0.01, -phi * 0.02), axis=1), xp=xp)
    vectors = np.array([[1.0, -2.0, 3.0], [-1.0, 4.0, 2.0], [2.0, 1.0, -3.0]])
    expected = tuple(
        xp.stack(a, axis=1)
        for a in zip(
            *(fused_history_geometry(g, c, s, n, terms=terms) for g in vectors), strict=True
        )
    )
    actual = batched_history_geometry(vectors, c, s, n, terms)
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(xp.asnumpy(got), xp.asnumpy(want), rtol=2e-13, atol=2e-13)
    rows = xp.asarray([12, 0, 3, 3, 1, 12], dtype=np.int64)
    nd = n.astype(dtype)
    G, ES, EP, ng, ges, gep = fused_history_gather(actual, rows, nd)
    want_g, want_es, want_ep = (a.astype(dtype)[rows] for a in expected)
    for got, want in zip((G, ES, EP), (want_g, want_es, want_ep), strict=True):
        np.testing.assert_array_equal(xp.asnumpy(got), xp.asnumpy(want))
    tol = 8 * np.finfo(dtype).eps
    for got, want in zip(
        (ng, ges, gep),
        (
            (want_g * nd).sum(axis=-1),
            (want_g * want_es).sum(axis=-1),
            (want_g * want_ep).sum(axis=-1),
        ),
        strict=True,
    ):
        np.testing.assert_allclose(xp.asnumpy(got), xp.asnumpy(want), rtol=tol, atol=tol)


@pytest.mark.slow
@pytest.mark.parametrize("stage", ["gather", "reuse", "batch"])
def test_gpu_history_tiles_fixed_grid_parity(monkeypatch, stage):
    if not history_gpu_available():
        pytest.skip("CUDA history tiles")
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.cxr import _history_batch
    from tests.montecarlo.runner.test_fiber_history_replay_1527 import _case

    calls = []
    original = _history_batch.accumulate_history_batched

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_history_batch, "accumulate_history_batched", counted)
    case = _case(8, 6, joint=True)
    tp = runner._transport_case(case, transport_core="per-electron")
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "1")
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", "geometry")
    reference = runner._spectrum_case(case, tp)
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", stage)
    actual = runner._spectrum_case(case, tp)
    assert bool(calls) == (stage == "batch")
    peak = np.max(reference["spec"])
    assert peak > 0
    # Explicitly qualify a rounding/reduction envelope, not bitwise parity
    # for the different pair order and existing batched arithmetic.
    np.testing.assert_allclose(actual["spec"], reference["spec"], rtol=0, atol=5e-4 * peak)
    for field in ("E_grid", "E_grid_brem", "brem_wide", "spec_characteristic"):
        np.testing.assert_array_equal(actual[field], reference[field])


@pytest.mark.slow
def test_gpu_history_tiles_automatic_grid_adaptive(monkeypatch):
    if not history_gpu_available():
        pytest.skip("CUDA history tiles")
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_fiber_adaptive_1503 import _case, _precision

    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    monkeypatch.setattr(cxr_grid, "store_coordinates", lambda key, record: None)
    case = _case(_precision(), history=True, joint=True, auto_grid=True)
    monkeypatch.setenv("PYRITE_FUSED_HISTORY_GEOMETRY", "1")
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", "geometry")
    reference = run_case_streamed(case, 7, transport_core="per-electron")
    monkeypatch.setenv("PYRITE_HISTORY_GPU_STAGE", "batch")
    actual = run_case_streamed(case, 7, transport_core="per-electron")
    for key in ("realized_electrons", "realized_electrons_brem", "stop_reason"):
        assert actual["adaptive_sampling"][key] == reference["adaptive_sampling"][key]
    for key in ("E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(actual[key], reference[key])
    peak = np.max(reference["spec"])
    assert peak > 0
    np.testing.assert_allclose(actual["spec"], reference["spec"], rtol=0, atol=5e-4 * peak)
    for out in (reference, actual):
        audit = out["line_grid_resolved"]["truncation_audit"]
        assert (
            audit["upper_fraction_bound"] <= audit["truncation_limit"] or audit["capped_at_ceiling"]
        )
