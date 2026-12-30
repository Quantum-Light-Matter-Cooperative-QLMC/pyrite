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
def test_gpu_spectrum_matches_portable(plasma, layer_count, cupy_dispatch):
    cp = cupy_dispatch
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
def test_gpu_launch_geometry_parity_and_replay(
    threads, node_split, band_chunks, reciprocal, cupy_dispatch
):
    cp = cupy_dispatch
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


def test_gpu_band_kinematic_cutoff_matches_unsorted_grid(cupy_dispatch):
    cp = cupy_dispatch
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


@pytest.mark.parametrize(
    ("mixed_cells", "mixed_attenuation"), [(True, False), (False, True), (True, True)]
)
def test_gpu_mixed_fusion(mixed_cells, mixed_attenuation, cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(1616)
    table = _staged_table(cp, rng)
    t = cp.asarray(rng.uniform(1, 100, 513))
    rows = (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 5000, (t.size, 2))),
        cp.asarray(rng.uniform(0, 5000, (t.size, 2))),
    )
    grid = cp.asarray(np.geomspace(10, 120000, 83))
    mu = cp.asarray(rng.uniform(0, 0.02, (2, grid.size)))
    photons = (grid, mu[0], list(mu))
    q = cp.where(cp.arange(grid.size) % 3 == 0, 0.0, grid)
    ids = cp.arange(t.size) % 2
    second = SimpleNamespace(**vars(table.table))
    second.scaled_ddcs_mb_sr = rng.uniform(0.1, 5, table.table.scaled_ddcs_mb_sr.shape)

    from pyrite.montecarlo.spectrum._selection_share_batch import (
        share_batch_scope,
        shell_share_observe,
    )

    def run(**precision):
        with fp64_fused_trial(row_tile=128, min_cells=0, **precision) as stats:
            spectrum = _call(cp, rows, photons, {"C": table}, plasma=30.0)
            band = _call(cp, rows, photons, {"C": table}, band=q, plasma=30.0, row_ids=lambda: ids)
            with shell_share_observe() as pair_stats, share_batch_scope(lambda: {"C": second}):
                pair = _call(cp, rows, photons, {"C": table}, plasma=30.0)
        assert stats["spectrum_launches"] == stats["band_launches"] == 5
        assert pair_stats["launches"] == 5
        return tuple(cp.asnumpy(a) for a in (spectrum, band, pair))

    ref = run()
    flags = dict(mixed_cells=mixed_cells, mixed_attenuation=mixed_attenuation)
    candidate = run(**flags)
    replay = run(**flags)
    for expected, actual, again in zip(ref, candidate, replay, strict=True):
        np.testing.assert_array_equal(actual, again)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


def test_gpu_mixed_primitives_extremes():
    from pyrite.montecarlo.spectrum._brem_fp64_fused import _SOURCE

    cp = _cupy()
    source = (
        _SOURCE
        + r"""
extern "C" __global__ void test_mixed_primitives(const double* x, double* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double a = x[3*i], b = x[3*i+1], f = x[3*i+2];
    out[3*i] = mixed_blend(a, b, f);
    out[3*i+1] = mixed_transmission(a, b);
    out[3*i+2] = mixed_dielectric_ratio(a, b);
}
"""
    )
    kernel = cp.RawKernel(
        source,
        "test_mixed_primitives",
        options=("-DPYRITE_MIXED_CELLS", "-DPYRITE_MIXED_ATTENUATION"),
    )
    # Includes thin paths, polynomial boundary, deep-path fallback, a very
    # small DDCS, and nearly coincident / exact interpolation endpoints.
    x = np.array(
        [
            [1e-20, 0.0, 0.5],
            [1e-40, 2e-40, 0.5],
            [1e-25, 1e25, 0.5],
            [1.0, 0.009999, 0.2],
            [1.0, 0.010001, 0.2],
            [63.99999, 1e6, 0.25],
            [64.00001, 1e6, 0.75],
            [100.0, 1e7, 1.0 - 1e-12],
            [700.0, 0.01, 0.0],
            [1e-20, 1e-10, 1.0],
            [1e-15, 1e15, 0.5],
        ]
    )
    out = cp.empty_like(cp.asarray(x))
    kernel((1,), (32,), (cp.asarray(x), out, np.int32(len(x))))
    a, b, f = x.T
    ratio = np.ones_like(b)
    np.divide(-np.expm1(-b), b, out=ratio, where=b != 0)
    dielectric = np.zeros_like(a)
    np.divide(a, np.hypot(a, b), out=dielectric, where=np.hypot(a, b) != 0)
    expected = np.column_stack((a + f * (b - a), np.exp(-a) * ratio, dielectric))
    np.testing.assert_allclose(cp.asnumpy(out), expected, rtol=5e-6, atol=0)


@pytest.mark.parametrize("plasma", [0.0, 31.2])
def test_gpu_row_invariants(plasma):
    """#1633: per-row cutoff, reciprocal, squared dielectric scale and track factor."""
    from pyrite.montecarlo.spectrum._brem_fp64_fused import row_invariants

    cp = _cupy()
    rng = np.random.default_rng(1633)
    special = [0.0, 5e-324, 1e-33, 1e-30, 1e-27, 0.5, 510.99895, 1e6]
    t = np.concatenate((special, 10.0 ** rng.uniform(-6, 7, 4096)))
    length = rng.uniform(0, 1e7, t.size)
    density = 0.0634
    tm, inv_tm, s2, track = map(
        cp.asnumpy, row_invariants(cp, cp.asarray(t), cp.asarray(length), plasma, density)
    )
    # The cutoff is exact; the rest differ from the former per-cell forms by rounding.
    np.testing.assert_array_equal(tm, np.maximum(t * 1000.0, 1e-30))
    np.testing.assert_allclose(inv_tm, 1.0 / tm, rtol=4e-15, atol=0)
    # Same constant form as the kernel; the tolerance allows FMA contraction.
    scale = (1.0 + t * (1.0 / 510.99895)) * plasma
    np.testing.assert_allclose(s2, scale * scale, rtol=4e-15, atol=0)
    np.testing.assert_allclose(track, density * 1e24 * (length * 1e-8), rtol=4e-15, atol=0)


@pytest.mark.parametrize(
    "flags",
    [
        {"p0_control": True},
        {"p0_control": True, "p0_restrict": True},
        {"p0_attenuation": True},
        {"p0_inv_t": True},
        {"p0_attenuation": True, "p0_inv_t": True},
    ],
)
def test_gpu_p0_fusion(flags, cupy_dispatch):
    cp = cupy_dispatch
    rng = np.random.default_rng(1625)
    table = _staged_table(cp, rng)
    t = cp.asarray(np.r_[10.0, rng.uniform(1, 100, 256)])
    rows = (
        t,
        cp.asarray(rng.uniform(0, 1000, t.size)),
        cp.asarray(rng.uniform(-1, 1, t.size)),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
        cp.asarray(rng.uniform(0, 1000, (t.size, 2))),
    )
    # Include exact and adjacent tip nodes and both shallow and deep paths.
    host_grid = np.unique(
        np.r_[np.geomspace(10, 120000, 63), np.nextafter(1e4, 0), 1e4, np.nextafter(1e4, np.inf)]
    )
    grid = cp.asarray(host_grid)
    mu = cp.asarray(rng.uniform(0, 0.002, (2, grid.size)))
    mu[:, ::3] = 0.1
    photons = (grid, mu[0], list(mu))
    q = cp.where(cp.arange(grid.size) % 4 == 0, 0.0, grid)
    ids = cp.arange(t.size) % 2

    def run(options):
        with fp64_fused_trial(min_cells=0, row_tile=128, node_split=3, **options) as stats:
            spec = _call(cp, rows, photons, {"C": table}, plasma=30.0)
            band = _call(cp, rows, photons, {"C": table}, band=q, plasma=30.0, row_ids=lambda: ids)
        return (cp.asnumpy(spec), cp.asnumpy(band)), stats

    reference, _ = run({})
    result, stats = run(flags)
    replay, _ = run(flags)
    assert stats["p0_launches"] == 6
    if flags.get("p0_attenuation"):
        assert 0 < stats["p0_attenuation_nodes"] < stats["p0_attenuation_total_nodes"]
        assert stats["p0_attenuation_launches"] == 6
    if flags.get("p0_inv_t"):
        assert stats["p0_inv_t_launches"] == 6
    for expected, actual, again in zip(reference, result, replay, strict=True):
        np.testing.assert_array_equal(actual, again)
        np.testing.assert_array_equal(actual == 0, expected == 0)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=0)


def test_gpu_p0_deep_nodes_keep_fp64(cupy_dispatch):
    """Deep nodes are not admitted; the tile still runs, without a host sync (#1634)."""
    cp = cupy_dispatch
    table = _staged_table(cp, np.random.default_rng(1626))
    t = cp.array([10.0, 20.0])
    rows = (t, cp.ones_like(t), cp.zeros_like(t), cp.ones((2, 1)), cp.ones((2, 1)))
    photons = (cp.array([100.0, 1000.0]), cp.array([100.0, 200.0]), [])
    with fp64_fused_trial(min_cells=0):
        expected = _call(cp, rows, photons, {"C": table})
    with fp64_fused_trial(min_cells=0, p0_attenuation=True) as stats:
        actual = _call(cp, rows, photons, {"C": table})
    assert stats["p0_attenuation_refused_tiles"] == 0
    assert stats["p0_attenuation_nodes"] == 0
    assert stats["p0_launches"] == stats["p0_attenuation_launches"] == 1
    # The FP64 branch of the P0 kernel: same algebra, separately compiled.
    np.testing.assert_allclose(cp.asnumpy(actual), cp.asnumpy(expected), rtol=1e-13, atol=0)
    np.testing.assert_array_equal(cp.asnumpy(actual) == 0, cp.asnumpy(expected) == 0)


@pytest.mark.parametrize("limit", [0.0, -1.0, 33.0, float("nan")])
def test_p0_depth_limit_refusal(limit):
    with pytest.raises(ValueError, match="depth limit"), fp64_fused_trial(p0_depth_limit=limit):
        pass


@pytest.mark.parametrize("limit, count", [(8, 1), (16, 2), (24, 3), (32, 4)])
def test_p0_depth_sweep_cpu(limit, count):
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _attenuation_inputs

    start = end = np.ones((2, 1))
    mu = np.array([[4.0, 12.0, 20.0, 28.0, 36.0]])
    with fp64_fused_trial(p0_depth_limit=limit) as stats:
        active, (_, _, _, shallow) = _attenuation_inputs(
            np, start, end, mu, mu.astype(np.float32), stats
        )
    assert active and stats["p0_attenuation_nodes"] == count
    np.testing.assert_array_equal(shallow, np.arange(5) < count)


def test_p0_depth_cap_bounds_fp32_transmission_error():
    """#1634: the per-layer cap keeps (n + 2.5) u D + 8 u within 1e-5."""
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import depth_cap

    u = 2.0**-24
    for layers in range(1, 9):
        cap = depth_cap(layers)
        assert (layers + 2.5) * u * cap + 8 * u == pytest.approx(1e-5, rel=1e-12)
    assert depth_cap(1) > 32 > depth_cap(3) > depth_cap(8) > 15


def test_p0_depth_admission_caps_layers_and_representability_cpu():
    from pyrite.montecarlo.spectrum._brem_cuda_p0 import _attenuation_inputs, depth_cap

    # Eight layers, each contributing depth 2.5 per node scale: totals 20 and 10.
    start = end = np.ones((2, 8))
    mu = np.repeat(np.array([[2.5, 1.25]]), 8, axis=0)
    with fp64_fused_trial(p0_depth_limit=32) as stats:
        _, (_, _, _, shallow) = _attenuation_inputs(
            np, start, end, mu, mu.astype(np.float32), stats
        )
    assert depth_cap(8) < 20
    np.testing.assert_array_equal(shallow, [0, 1])
    assert stats["p0_attenuation_nodes"] == 1
    # A tile depth below the FP32-safe range refuses every node, on the device.
    tiny = np.full((2, 1), 1e-40)
    with fp64_fused_trial(p0_depth_limit=32) as stats:
        active, (_, _, _, shallow) = _attenuation_inputs(
            np, tiny, tiny, mu[:1], mu[:1].astype(np.float32), stats
        )
    assert active and not shallow.any() and stats["p0_attenuation_nodes"] == 0


@pytest.mark.parametrize("band", [False, True])
def test_gpu_phase_instrumentation_is_bitwise_inert(monkeypatch, band, cupy_dispatch):
    """#1623: NVTX, events and the capture window leave fused scores unchanged."""
    cp = cupy_dispatch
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


def test_gpu_final_continuum_brackets_match_both_sides_of_knots(cupy_dispatch):
    from pyrite.montecarlo.spectrum._brem_fast_grid import _device_plan, sample_indices

    cp = cupy_dispatch
    grid = np.linspace(1000.0, 30000.0, 32769)
    mu = np.ones_like(grid)
    central = grid[::31] / 1000.0
    kinetic = np.resize(
        np.r_[central, np.nextafter(central, np.inf), np.nextafter(central, 0.0), 0.1, 55.0],
        (1 << 18) + 7,
    )
    tips = np.searchsorted(grid, kinetic * 1000.0, side="right")
    expected = np.unique(np.r_[sample_indices(grid, mu[None]), tips, tips - 1])
    plan = _device_plan(cp, cp.asarray(kinetic), (cp.asarray(grid), cp.asarray(mu), ()))
    np.testing.assert_array_equal(plan[1], expected[(expected >= 0) & (expected < grid.size)])


@pytest.mark.slow
def test_gpu_final_continuum_samples_covered_spectrum_only(cupy_dispatch, monkeypatch):
    """The sampled calls use the same covered table, escape and tip as production."""
    from pyrite._math_mode import math_mode_scope
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused
    from pyrite.montecarlo.spectrum import _fast_scoring

    cp = cupy_dispatch
    monkeypatch.setattr(_fast_scoring, "xp", cp)
    monkeypatch.setattr(_fast_scoring, "REAL", np.float64)
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "auto")
    staged = {"C": _staged_table(cp, np.random.default_rng(73))}
    kinetic = cp.repeat(cp.asarray([36.0, 50.0, 74.0, 90.0]), 4096)
    path = cp.full((kinetic.size, 1), 100.0)
    rows = kinetic, cp.full_like(kinetic, 300.0), cp.zeros_like(kinetic), path, path
    grid = cp.arange(1000.0, 100001.0, 20.0)
    photons = grid, cp.where(grid < 46800.0, 1e-5, 5e-5), ()
    sizes = []
    score = fused._score

    def counted(*args):
        sizes.append(args[4][0].size)
        return score(*args)

    monkeypatch.setattr(fused, "_score", counted)
    with math_mode_scope("fast"):
        ref = _call(cp, rows, photons, staged, plasma=28.0)
        assert sizes == [grid.size]
        sizes.clear()
        with _fast_scoring.final_score("continuum"):
            trial = _call(cp, rows, photons, staged, plasma=28.0)
    assert len(sizes) == 2 and sum(sizes) < grid.size
    ref, trial, grid = map(cp.asnumpy, (ref, trial, grid))
    np.testing.assert_array_equal(ref > 0, trial > 0)
    assert np.argmax(ref) == np.argmax(trial)
    np.testing.assert_array_equal(trial[grid >= 90000], ref[grid >= 90000])
    np.testing.assert_allclose(trial, ref, rtol=1e-4, atol=0)
    assert np.max(np.abs(trial - ref)) < 1e-6 * ref.max()
    assert np.sum(np.abs(trial - ref)) < 1e-6 * ref.sum()


def test_only_complete_band_tiles_can_certify_a_shorter_launch(monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused

    monkeypatch.setattr(fused, "_ROW_TILE", 4)
    complete = fused._complete_tiles
    assert not complete(np.array([0, 1, 2]), 2, np)
    assert complete(np.array([0, 0, 1, 1]), 2, np)
    assert complete(np.array([0, 0, 1, 1, 2, 3]), 2, np)
    assert not complete(np.array([0, 0, 1, 1, 1, 2]), 2, np)
    assert not complete(np.array([0, 0, 1, 1, 2, 0]), 2, np)
