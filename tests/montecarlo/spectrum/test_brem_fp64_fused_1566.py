"""FP64 GPU fusion: covered cells, affine escape, and refusal semantics."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_fp64_fused import (
    fp64_fused_trial,
    try_fp64_spectrum,
)


def _call(xp, rows, photons, staged, *, band=None, covered=True, plasma=0.0, row_ids=None):
    return try_fp64_spectrum(
        [("C", 0.1)], staged, {"C": covered}, rows=rows, photons=photons,
        options=("bremslib", plasma, band, None, 2, None), xp=xp, row_ids=row_ids,
    )  # fmt: skip


def test_disabled_and_cpu_refusal():
    rows = (np.ones(2),) * 5
    photons = (np.ones(2), np.ones(2), [])
    assert _call(np, rows, photons, {}) is None
    with fp64_fused_trial() as stats:
        assert _call(np, rows, photons, {}) is None
    assert stats["launches"] == 0
    assert stats["refusals"] == {"backend_or_precision": 1}


def _cupy():
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("GPU required")
    return cp


def _staged_table(cp, rng):
    from pyrite.montecarlo.spectrum.brem_bremslib import _StagedBremsLib

    nominal = cp.linspace(0, 1, 18)
    host_ddcs = rng.uniform(0.1, 5, (3, 9, 18)).swapaxes(1, 2).copy()
    host_table = SimpleNamespace(
        atomic_number=6, minimum_incident_energy_keV=1.0, maximum_incident_energy_keV=100.0,
        incident_energy_keV=np.array([1.0, 10.0, 100.0]), nominal_reduced_energy=cp.asnumpy(nominal),
        top_reduced_energy=np.array([0.99, 0.995, 0.999]), theta_rad=np.linspace(0, np.pi, 9),
        key="synthetic", digest="synthetic", scaled_ddcs_mb_sr=host_ddcs,
    )  # fmt: skip
    return _StagedBremsLib(
        table=host_table,
        log_incident_energy=cp.log(cp.array([1.0, 10.0, 100.0])),
        inner_reduced_energy=nominal[1:-1],
        nominal_reduced_energy=nominal,
        top_reduced_energy=cp.array([0.99, 0.995, 0.999]),
        scaled_sdcs_mb=cp.ones((3, 18)),
        theta_rad=cp.linspace(0, np.pi, 9),
        scaled_ddcs_mb_sr=cp.asarray(host_ddcs.swapaxes(1, 2).copy()),
        array_module=cp,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(threads=96), "power of two"),
        (dict(threads=2048), "power of two"),
        (dict(node_split=0), "node split"),
        (dict(node_split=257), "node split"),
        (dict(band_chunks=17), "band chunks"),
    ],
)
def test_trial_rejects_unbounded_launch_geometry(kwargs, message):
    with pytest.raises(ValueError, match=message), fp64_fused_trial(**kwargs):
        pass


def test_trial_reports_launch_geometry():
    with fp64_fused_trial(threads=256, node_split=8, band_chunks=4) as stats:
        pass
    assert (stats["threads"], stats["node_split"], stats["band_chunks"]) == (256, 8, 4)
    assert stats["reduce_launches"] == 0


def test_production_geometry_uses_band_chunks_and_reciprocals(monkeypatch):
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _production_stats

    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    stats = _production_stats()
    assert (stats["node_split"], stats["band_chunks"], stats["reciprocal"]) == (1, 8, True)
    with fp64_fused_trial() as trial:
        pass
    assert {
        k: trial[k] for k in ("threads", "row_tile", "node_split", "band_chunks", "reciprocal")
    } == {k: stats[k] for k in ("threads", "row_tile", "node_split", "band_chunks", "reciprocal")}


@pytest.mark.parametrize("plasma", [0.0, 30.0])
@pytest.mark.parametrize("layer_count", [1, 2])
def test_gpu_spectrum_matches_portable(plasma, layer_count):
    cp = _cupy()
    from pyrite.montecarlo.spectrum.brem_bremslib import (
        bremslib_segment_state,
        evaluate_bremslib,
    )
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission

    rng = np.random.default_rng(1566)
    table = _staged_table(cp, rng)
    t = cp.asarray(rng.uniform(1, 100, 517))
    length = cp.asarray(rng.uniform(0, 1000, t.size))
    cosine = cp.asarray(rng.uniform(-1, 1, t.size))
    start = cp.asarray(rng.uniform(0, 1000, (t.size, layer_count)))
    end = cp.asarray(rng.uniform(0, 1000, (t.size, layer_count)))
    grid = cp.asarray(np.geomspace(10, 120000, 41))
    mu = cp.asarray(rng.uniform(0, 0.01, (layer_count, grid.size)))
    state = bremslib_segment_state(table, t, cosine)
    density = evaluate_bremslib(table, state, grid)
    if plasma:
        scale = (1.0 + t[:, None] * 1000 / 510998.95) * plasma
        density = density * cp.square(grid[None, :] / cp.hypot(grid[None, :], scale))
    transmission = mean_transmission(start @ mu, end @ mu, xp=cp)
    expected = ((0.1 * 1e24 * length * 1e-8) @ (density * transmission)) / 2
    rows = (t, length, cosine, start, end)
    photons = (grid, mu[0], list(mu) if layer_count > 1 else [])
    with fp64_fused_trial(row_tile=128, min_cells=0) as stats:
        got = _call(cp, rows, photons, {"C": table}, plasma=plasma)
        assert _call(cp, rows, photons, {"C": table}, covered=False) is None
        assert _call(cp, rows, photons, {"C": table}, band=grid) is None
    assert stats["launches"] == 5
    assert stats["scored_rows"] == 517
    assert stats["refusals"] == {"uncovered": 1, "unsupported_estimator": 1}
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(expected), rtol=2e-12, atol=0)

    from pyrite.montecarlo.spectrum._selection_share_batch import (
        share_batch_scope,
        shell_share_observe,
    )
    from pyrite.montecarlo.spectrum._selection_zero_share import (
        selection_share_scope,
        zero_share_trial,
    )

    second = SimpleNamespace(**vars(table.table))
    second.scaled_ddcs_mb_sr = rng.uniform(0.1, 5, table.table.scaled_ddcs_mb_sr.shape)
    second_staged = replace(
        table,
        table=second,
        scaled_ddcs_mb_sr=cp.asarray(second.scaled_ddcs_mb_sr.swapaxes(1, 2).copy()),
    )
    with fp64_fused_trial(row_tile=128, min_cells=0):
        expected_second = _call(cp, rows, photons, {"C": second_staged}, plasma=plasma)
        with shell_share_observe() as pair_stats, share_batch_scope(lambda: {"C": second}):
            paired = _call(cp, rows, photons, {"C": table}, plasma=plasma)
    expected_pair = np.column_stack((cp.asnumpy(got), cp.asnumpy(expected_second)))
    np.testing.assert_allclose(cp.asnumpy(paired), expected_pair, rtol=2e-12, atol=0)
    assert pair_stats["launches"] == pair_stats["gather_launches"] == 5
    # The paired kernel follows the scalar route's arithmetic variant.
    with (
        fp64_fused_trial(row_tile=128, min_cells=0, reciprocal=False),
        shell_share_observe(),
        share_batch_scope(lambda: {"C": second}),
    ):
        exact = _call(cp, rows, photons, {"C": table}, plasma=plasma)
    np.testing.assert_allclose(cp.asnumpy(exact), expected_pair, rtol=2e-12, atol=0)

    if layer_count == 1:
        second.scaled_ddcs_mb_sr.fill(0)
        with (
            fp64_fused_trial(row_tile=128, min_cells=0),
            shell_share_observe() as pair_stats,
            share_batch_scope(lambda: {"C": second}),
            selection_share_scope(True),
            zero_share_trial() as zero_stats,
        ):
            single = _call(cp, rows, photons, {"C": table}, plasma=plasma)
        np.testing.assert_array_equal(cp.asnumpy(single), expected_pair[:, 0])
        assert pair_stats["launches"] == 0
        assert zero_stats["zero_support"] == 1

    q = cp.linspace(0, 1, grid.size)
    ids = cp.arange(t.size) % 2
    per_row = (0.1 * 1e24 * length * 1e-8) * (density * transmission * q).sum(axis=1)
    expected_band = np.bincount(cp.asnumpy(ids), cp.asnumpy(per_row), minlength=2)
    with fp64_fused_trial(row_tile=128, min_cells=0) as stats:
        got = _call(cp, rows, photons, {"C": table}, band=q, plasma=plasma, row_ids=lambda: ids)
    assert stats["band_launches"] == 5
    np.testing.assert_allclose(cp.asnumpy(got), expected_band, rtol=2e-12, atol=0)
    with fp64_fused_trial(min_cells=10**9) as stats:
        assert _call(cp, rows, photons, {"C": table}) is None
    assert stats["refusals"] == {"below_min_cells": 1}


@pytest.mark.parametrize(
    ("threads", "node_split", "band_chunks", "reciprocal"),
    [
        (128, 1, 1, False),
        (64, 1, 1, False),
        (512, 1, 1, False),
        (128, 7, 3, False),
        (256, 64, 16, False),
        (128, 1, 1, True),
        (64, 16, 8, True),
    ],
)
def test_gpu_launch_geometry_parity_and_replay(threads, node_split, band_chunks, reciprocal):
    cp = _cupy()
    rng = np.random.default_rng(1575)
    table = _staged_table(cp, rng)
    t = cp.asarray(rng.uniform(1, 100, 3001))
    length = cp.asarray(rng.uniform(0, 1000, t.size))
    cosine = cp.asarray(rng.uniform(-1, 1, t.size))
    start = cp.asarray(rng.uniform(0, 1000, (t.size, 1)))
    end = cp.asarray(rng.uniform(0, 1000, (t.size, 1)))
    grid = cp.asarray(np.geomspace(10, 120000, 37))
    mu = cp.asarray(rng.uniform(0, 0.01, grid.size))
    rows = (t, length, cosine, start, end)
    photons = (grid, mu, [])
    q = cp.asarray(np.where(np.arange(grid.size) % 3 == 0, 0.0, rng.uniform(0.1, 1, grid.size)))
    ids = cp.arange(t.size) % 2

    def run(**geometry):
        with fp64_fused_trial(row_tile=1024, min_cells=0, **geometry) as stats:
            spectrum = _call(cp, rows, photons, {"C": table})
            band = _call(cp, rows, photons, {"C": table}, band=q, row_ids=lambda: ids)
        return cp.asnumpy(spectrum), cp.asnumpy(band), stats

    reference = run()
    got = run(
        threads=threads, node_split=node_split, band_chunks=band_chunks, reciprocal=reciprocal
    )
    # Same geometry replays bitwise; other geometries change only reduction order.
    replay = run(
        threads=threads, node_split=node_split, band_chunks=band_chunks, reciprocal=reciprocal
    )
    for a, b in zip(got[:2], replay[:2], strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(got[:2], reference[:2], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-13, atol=0)
    stats = got[2]
    assert stats["spectrum_launches"] == stats["band_launches"] == 3
    expected_reduces = 3 * (node_split > 1) + 3 * (band_chunks > 1)
    assert stats["reduce_launches"] == expected_reduces


def test_gpu_band_kinematic_cutoff_matches_unsorted_grid():
    cp = _cupy()
    rng = np.random.default_rng(15751)
    table = _staged_table(cp, rng)
    t = cp.asarray(rng.uniform(1, 100, 777))
    rows = (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 1))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 1))),
    )
    grid = np.geomspace(10, 120000, 53)
    mu = rng.uniform(0, 0.01, grid.size)
    q = np.where(np.arange(grid.size) % 4 == 1, 0.0, rng.uniform(0.1, 1, grid.size))
    ids = cp.arange(t.size) % 3
    order = rng.permutation(grid.size)

    def band(index):
        photons = (cp.asarray(grid[index]), cp.asarray(mu[index]), [])
        with fp64_fused_trial(min_cells=0) as stats:
            got = _call(
                cp, rows, photons, {"C": table}, band=cp.asarray(q[index]), row_ids=lambda: ids
            )
        assert stats["band_launches"] == 1
        return cp.asnumpy(got)

    # Ascending grids stop each row at its kinematic limit; a permuted grid
    # scores every active node. Both must agree up to summation order.
    np.testing.assert_allclose(band(np.arange(grid.size)), band(order), rtol=1e-13, atol=0)


def test_dispatch_threshold_counts_active_band_nodes():
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _dispatch_refusal

    rows = (np.ones(100),)
    grid = np.ones(50)
    q = np.zeros(50)
    q[:2] = 1.0
    stats = {"min_cells": 1000}

    def ids():
        return np.zeros(100, dtype=np.int64)

    assert _dispatch_refusal(rows, grid, None, None, stats, np) is None
    assert _dispatch_refusal(rows, grid, q, ids, stats, np) == "below_min_cells"
    stats["min_cells"] = 200
    assert _dispatch_refusal(rows, grid, q, ids, stats, np) is None
    assert _dispatch_refusal(rows, grid, q, None, stats, np) == "unsupported_estimator"
    q[0] = np.nan
    assert _dispatch_refusal(rows, grid, q, ids, stats, np) == "unsafe_band_weights"


@pytest.mark.parametrize("band", [False, True])
def test_gpu_phase_instrumentation_is_bitwise_inert(monkeypatch, band):
    """#1623: NVTX, events and the capture window leave fused scores unchanged."""
    cp = _cupy()
    from pyrite import _gpu_phases as gp

    if gp.backend_name() != "cuda":
        pytest.skip("needs PYRITE_TEST_BACKEND=cuda")
    rng = np.random.default_rng(1623)
    table = _staged_table(cp, rng)
    t = cp.asarray(rng.uniform(1, 100, 517))
    rows = (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 1))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 1))),
    )
    grid = cp.asarray(np.geomspace(10, 120000, 41))
    photons = (grid, cp.asarray(rng.uniform(0, 0.01, grid.size)), [])
    ids = cp.arange(t.size) % 2
    q = cp.linspace(0, 1, grid.size) if band else None
    kernel = "fp64_band" if band else "fp64_spectrum"

    def score():
        with fp64_fused_trial(row_tile=128, min_cells=0, node_split=2, band_chunks=2):
            values = _call(cp, rows, photons, {"C": table}, band=q, row_ids=lambda: ids)
        return cp.asnumpy(values)

    try:
        monkeypatch.delenv(gp.PHASES_ENV, raising=False)
        monkeypatch.delenv(gp.NSYS_ENV, raising=False)
        gp.refresh_from_environment()
        off = score()
        np.testing.assert_array_equal(score(), off)  # same-route replay
        monkeypatch.setenv(gp.PHASES_ENV, "1")
        gp.refresh_from_environment()
        with gp.phase_timing() as recorder, gp.phase_arm("cand", "test"):
            on = score()
        records = recorder.resolve()
        np.testing.assert_array_equal(on, off)
        assert recorder.launches[kernel] == 5 and recorder.launches["ordered_partials"] == 5
        names = {r.name for r in records}
        assert {"cand.test/brems.fused_kernel", "cand.test/brems.row_tile"} <= names
        assert all(r.gpu_ms is not None and r.gpu_ms >= 0 for r in records)
        report = gp.capture_window(score, reps=2, kernels=(kernel,), events=True)
        assert report.kernels[kernel] == 10 and len(report.wall_s) == 2
        np.testing.assert_array_equal(score(), off)
    finally:
        monkeypatch.delenv(gp.PHASES_ENV, raising=False)
        gp.refresh_from_environment()
