"""Real-device FP64 conventions and exact-cutoff parity for #1192 (CUDA and ROCm)."""

from functools import partial

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr import _fourier_cuda
from pyrite.montecarlo.spectrum.cxr._fourier_cuda import (
    _direct_kernel,
    _direct_tile_counts,
    _direct_tiles,
    _tiled_direct_kernel,
    cuda_positive_modes,
    cufinufft_mode_transform,
)
from pyrite.montecarlo.spectrum.cxr._fourier_cutoffs import partitioned_positive_modes
from pyrite.montecarlo.spectrum.cxr._fourier_spread import es_mode_transform
from pyrite.montecarlo.spectrum.cxr._fourier_transform import direct_mode_transform


def _require_cufinufft():
    """Skip unless cuFINUFFT imports through the runtime preloader (CUDA only)."""
    import cupy

    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import cufinufft_module

    if cupy.cuda.runtime.is_hip:
        pytest.skip("cuFINUFFT is CUDA-only")
    try:
        return cufinufft_module()
    except (ImportError, OSError) as exc:
        pytest.skip(f"cuFINUFFT unavailable: {exc}")


def test_direct_tiles_partition_each_rectangle_exactly():
    """Host-only: tiles are disjoint, cover every (mode, line) pair once, and stay small."""
    rects = np.array(
        [
            [1, 300, 0, 9000],
            [300, 301, 9000, 9001],
            [301, 429, 9001, 13097],
            [429, 430, 13097, 13097],
        ]
    )
    tiles = _direct_tiles(rects)
    assert np.all(tiles[:, 1] - tiles[:, 0] <= 128) and np.all(tiles[:, 3] - tiles[:, 2] <= 4096)
    for j0, j1, l0, l1 in rects:
        inside = tiles[
            (tiles[:, 0] >= j0) & (tiles[:, 1] <= j1) & (tiles[:, 2] >= l0) & (tiles[:, 3] <= l1)
        ]
        hit = np.zeros((j1 - j0, max(l1 - l0, 0)), dtype=int)
        for a, b, c, d in inside:
            hit[a - j0 : b - j0, c - l0 : d - l0] += 1
        assert np.all(hit == 1)
    assert _direct_tiles(np.empty((0, 4), dtype=np.int64)).shape == (0, 4)


@pytest.fixture
def cp():
    cp = pytest.importorskip("cupy")
    try:
        available = cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        available = False
    if not available:
        pytest.skip("CUDA or ROCm device required")
    return cp


@pytest.mark.parametrize("nufft", ["cufinufft", "es", "es-atomic"])
@pytest.mark.parametrize("j0,count", [(1, 1), (11, 32), (29, 33), (2048, 128), (7, 4096)])
def test_nufft_sign_shift_batch_and_stream(cp, j0, count, nufft):
    if nufft == "cufinufft":
        _require_cufinufft()
        transform = cufinufft_mode_transform
    else:
        spread = "atomic" if nufft == "es-atomic" else "gather"
        transform = partial(es_mode_transform, spread=spread)
    rng = np.random.default_rng(1192)
    phase = rng.uniform(-4 * np.pi, 4 * np.pi, 97)
    strengths = rng.normal(size=(2, phase.size))
    expected = direct_mode_transform(phase, strengths, j0, j0 + count)
    with cp.cuda.Stream(non_blocking=True) as stream:
        out = transform(cp.asarray(phase), cp.asarray(strengths), j0, j0 + count)
        stream.synchronize()
        actual = cp.asnumpy(out)
    assert out.dtype == cp.complex128
    assert np.all(abs(actual - expected) <= 2e-11 * abs(strengths).sum(axis=1)[:, None])


@pytest.mark.parametrize("nufft", [None, "cufinufft", "es", "es-atomic"])
def test_cuda_partition_preserves_signed_remote_and_narrow_lines(cp, nufft):
    if nufft == "cufinufft":
        _require_cufinufft()
    spread = "atomic" if nufft == "es-atomic" else "gather"
    nufft = "es" if nufft == "es-atomic" else nufft
    rng = np.random.default_rng(1192)
    e = rng.uniform(-2e5, 3e5, 1024)
    a = np.pi / rng.uniform(3.0, 6.0, e.size)
    w = rng.uniform(-1.0, 1.0, e.size)
    expected = partitioned_positive_modes(e, a, w, 500.0, 4096.0, direct_mode_transform)
    with cp.cuda.Stream(non_blocking=True) as stream:
        out = cuda_positive_modes(
            e,
            a,
            w,
            500.0,
            4096.0,
            use_nufft=nufft is not None,
            nufft=nufft or "es",
            spread=spread,
        )
        stream.synchronize()
        actual = cp.asnumpy(out)
    assert np.all(abs(actual - expected) < 2e-10 * np.dot(abs(w), np.pi / a))
    assert actual[0] == 0


@pytest.mark.parametrize("empty", [True, False])
def test_zero_support_never_imports_cufinufft(cp, monkeypatch, empty):
    from pyrite.montecarlo.spectrum.cxr import _fourier_cuda

    original = _fourier_cuda.import_module

    def only_cupy(name):
        assert name == "cupy"
        return original(name)

    monkeypatch.setattr(_fourier_cuda, "import_module", only_cupy)
    e = np.array([]) if empty else np.array([500.0])
    out = cuda_positive_modes(e, np.ones(e.size), np.ones(e.size), 500.0, 0.1)
    np.testing.assert_array_equal(cp.asnumpy(out), [0j])


def _line_set(rng, n):
    e = np.r_[rng.uniform(400.0, 1200.0, n), [-2e5, 3e5, 650.0]]
    width = np.r_[rng.uniform(0.05, 40.0, n), [5.0, 2500.0, 1500.0]]
    w = np.r_[rng.uniform(-1.0, 1.0, n), [1.0, 2.0, 0.5]]
    return e, np.pi / width, w


#: Multi-tile, single-tile, zero-line and overlapping-mode rectangles.
_TILE_RECTS = np.array(
    [
        [1, 300, 0, 9000],
        [300, 301, 9000, 9001],
        [301, 429, 9001, 13097],
        [429, 430, 13097, 13097],
        [5, 140, 13097, 17200],
        [600, 601, 17200, 17300],
    ]
)


def _tiled_launch(cp, kernel, phase, constant, linear, rects, dt):
    small = cp.asarray(rects)
    per = _direct_tile_counts(small)
    first = cp.cumsum(per) - per
    out = cp.zeros(int(rects[:, 1].max()), dtype=cp.complex128)
    args = (phase, constant, linear, small, first, np.int64(len(rects)), np.float64(dt), out)
    kernel((int(per.sum()),), (128,), args)
    return cp.asnumpy(out)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_tile_lookup_covers_each_rectangle_once(cp, precision):
    """``rectangles_tiled`` sums every (mode, line) pair of each rectangle exactly once (#1985).

    Zero phase and integer weights make each mode an exact FP64 integer sum, so
    a missed, repeated or misplaced tile changes the result.
    """
    lines = int(_TILE_RECTS[:, 3].max())
    constant = cp.arange(1, lines + 1, dtype=cp.float64)
    zero = cp.zeros(lines, dtype=cp.float64)
    got = _tiled_launch(cp, _tiled_direct_kernel(precision), zero, constant, zero, _TILE_RECTS, 1.0)
    want = np.zeros(got.size)
    for j0, j1, l0, l1 in _TILE_RECTS:
        want[j0:j1] += np.arange(l0 + 1, l1 + 1, dtype=np.float64).sum()
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_device_tile_lookup_matches_explicit_tiles(cp, precision):
    """Lookup and host ``_direct_tiles`` launches agree to atomic-order rounding (#1985)."""
    rng = np.random.default_rng(1985)
    lines = int(_TILE_RECTS[:, 3].max())
    phase, constant, linear = (cp.asarray(rng.uniform(-3.0, 3.0, lines)) for _ in range(3))
    dt = 0.01
    got = _tiled_launch(
        cp, _tiled_direct_kernel(precision), phase, constant, linear, _TILE_RECTS, dt
    )
    tiles = _direct_tiles(_TILE_RECTS)
    ref = cp.zeros(got.size, dtype=cp.complex128)
    _direct_kernel(precision)(
        (len(tiles),), (128,), (phase, constant, linear, cp.asarray(tiles), np.float64(dt), ref)
    )
    ref = cp.asnumpy(ref)
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-12 * np.max(np.abs(ref)))


def test_host_and_device_planned_direct_routes_agree(cp, monkeypatch):
    """Host-planned and device-planned flushes give one direct result (#1985)."""
    rng = np.random.default_rng(19850)
    e = rng.uniform(-50.0, 1050.0, 3000)
    a = np.pi / rng.uniform(0.2, 40.0, e.size)
    w = rng.uniform(-1.0, 1.0, e.size)
    args = (e, a, w, 500.0, 2048.0)
    host = cp.asnumpy(cuda_positive_modes(*args, use_nufft=False))
    monkeypatch.setattr(_fourier_cuda, "_HOST_PLAN_MAX_LINES", 0)
    device = cp.asnumpy(cuda_positive_modes(*args, use_nufft=False))
    np.testing.assert_allclose(device, host, rtol=0, atol=1e-12 * np.max(np.abs(host)))


def test_fp32_direct_phase_factors_stay_inside_their_bound(cp):
    """FP32 ``sincosf`` direct sums: per-mode error within the stated bound (#1296)."""
    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import DIRECT_FP32_PHASE_ERROR

    rng = np.random.default_rng(1296)
    # Remote resonances make |j * phase| ~ 1e6 rad: the FP64 range reduction matters.
    e = np.r_[rng.uniform(-2e5, 3e5, 512), rng.uniform(400.0, 600.0, 512)]
    a = np.pi / rng.uniform(0.5, 6.0, e.size)
    w = rng.uniform(-1.0, 1.0, e.size)
    c0, period = 500.0, 4096.0
    args = (e, a, w, c0, period)
    fp64 = cp.asnumpy(cuda_positive_modes(*args, use_nufft=False, direct_precision="fp64"))
    fp32 = cp.asnumpy(cuda_positive_modes(*args, use_nufft=False, direct_precision="fp32"))
    t = 2 * np.pi / period * np.arange(fp64.size)
    mass = np.abs(w * np.pi / a)[:, None] * np.clip(1 - t[None, :] / (2 * a[:, None]), 0, None)
    bound = np.sqrt(2) * DIRECT_FP32_PHASE_ERROR * mass.sum(axis=0) + 1e-12 * mass.sum()
    assert np.all(abs(fp32 - fp64) <= bound)
    # Not a cancellation-free identity: the FP32 path does differ from FP64.
    assert np.max(abs(fp32 - fp64)) > 0
    with pytest.raises(ValueError, match="direct_precision"):
        cuda_positive_modes(*args, direct_precision="fp16")


def test_device_envelope_kernel_matches_host_node_sums(cp):
    """Fused FP64 envelope pass == the blocked CuPy/NumPy reference (#1296)."""
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import (
        _envelope_image_correction,
        _envelope_node_sums,
    )
    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import _device_envelope_node_sums

    rng = np.random.default_rng(1296)
    # Resonances inside and far outside the band: both branches of g(x).
    e = np.r_[rng.uniform(450.0, 1100.0, 70_000), rng.uniform(-4e3, 6e3, 1000)]
    q = rng.uniform(-1.0, 1.0, e.size)
    nodes = np.linspace(500.0, 1000.0, 24)
    P = 3.2e4
    host = _envelope_node_sums(e, q, nodes, P)
    device = _device_envelope_node_sums(cp.asarray(e), cp.asarray(q), nodes, P)
    assert np.all(abs(device - host) <= 1e-12 * np.abs(host).max())
    a = np.full(e.size, 0.3)
    ref = _envelope_image_correction(e, a, q, 500.0, 0.25, 2001, P)
    dev = _envelope_image_correction(
        cp.asarray(e),
        cp.asarray(a),
        cp.asarray(q),
        500.0,
        0.25,
        2001,
        P,
        cp,
        node_sums=_device_envelope_node_sums,
    )
    np.testing.assert_allclose(dev, ref, rtol=1e-12, atol=1e-14 * np.abs(ref).max())


@pytest.mark.parametrize("precision", ["fp32", "fp64"])
@pytest.mark.parametrize("broad", [1000.0, None])
@pytest.mark.parametrize("nufft", [None, "cufinufft", "es"])
def test_device_reduction_matches_host_reference_and_exact_bins(
    cp, monkeypatch, nufft, broad, precision
):
    from pyrite.montecarlo.spectrum.cxr import _fourier_cuda
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import (
        fourier_bin_mean_reduce,
        uniform_bin_axis,
    )
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean

    if nufft == "cufinufft":
        _require_cufinufft()
    original = _fourier_cuda.cuda_positive_modes
    choice = {"use_nufft": nufft is not None, "nufft": nufft or "es"}
    monkeypatch.setattr(
        _fourier_cuda,
        "cuda_positive_modes",
        lambda *args, **kwargs: original(*args, **{**kwargs, **choice}),
    )
    rng = np.random.default_rng(1192)
    e, a, w = _line_set(rng, 600)
    grid = 500.0 + 0.25 * np.arange(2401)
    edges = np.r_[grid - 0.125, grid[-1] + 0.125]
    exact = w @ _host_bin_mean(a, e, edges, 1 / np.diff(edges), exact_widths=None)
    host = fourier_bin_mean_reduce(e, a, w, grid, broad_width_eV=broad)
    device = cp.asnumpy(
        _fourier_cuda.cuda_fourier_bin_mean_reduce(
            cp.asarray(e),
            cp.asarray(a),
            cp.asarray(w),
            uniform_bin_axis(grid),
            broad_width_eV=broad,
            # The remote resonances stretch P past the narrow lines' cap; keep
            # them on the Fourier route to compare with the uncapped host (#1320).
            max_line_modes=None,
            # fp64 is the fourier-auto-v5 route; fp32 the default since v6 (#1296).
            **({"eps": 1e-12, "direct_precision": "fp64"} if precision == "fp64" else {}),
        )
    )
    scale = np.abs(w).sum()
    # Default route: the stated FP32 bound sqrt(2) * 5e-7 * sum |w| is worst case;
    # random phases cancel, so pin the regression well inside it.
    assert np.max(abs(device - host)) < (1e-10 if precision == "fp64" else 1e-9) * scale
    assert np.max(abs(device - exact)) < 1e-7 * scale


def test_default_resolution_routes_uniform_axes_through_fourier(cp, monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _bin_quadrature
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import (
        _host_bin_mean,
        bin_reduction_override,
        resolve_bin_reduction,
        run_bin_mean_reduction_kernel,
    )

    # The default follows the array backend; pin it to CuPy for this check. The
    # session backend stays CPU, so device edges also need a CuPy-aware host copy.
    monkeypatch.setattr(_bin_quadrature, "_cupy_backend", lambda: True)
    monkeypatch.setattr(_bin_quadrature, "_to_cpu", cp.asnumpy)
    rng = np.random.default_rng(642)
    e, a, w = _line_set(rng, 300)
    e32, a32, w32 = (np.asarray(x, dtype=np.float32) for x in (e, a, w))
    grid = 500.0 + 0.25 * np.arange(2401)
    edges = np.r_[grid - 0.125, grid[-1] + 0.125]
    exact = w32.astype(float) @ _host_bin_mean(
        a32.astype(float), e32.astype(float), edges, 1 / np.diff(edges), exact_widths=None
    )
    method, axis, flush = resolve_bin_reduction(cp.asarray(edges))
    assert method == "fourier" and flush is not None and axis is not None
    out = cp.zeros(grid.size, dtype=cp.float64)
    run_bin_mean_reduction_kernel(
        cp.asarray(e32),
        cp.asarray(a32),
        cp.asarray(w32),
        cp.asarray(edges),
        cp.asarray(1 / np.diff(edges)),
        out=out,
        method=method,
        fourier_axis=axis,
    )
    assert np.max(abs(cp.asnumpy(out) - exact)) < 1e-7 * np.abs(w).sum()
    # A clamped axis keeps a long uniform run: segmented (#1390). Short
    # non-uniform axes keep the near/far kernel.
    clamped = np.r_[0.0, edges[1:]]
    assert resolve_bin_reduction(cp.asarray(clamped))[0] == "segmented"
    assert resolve_bin_reduction(cp.asarray(np.geomspace(500.0, 900.0, 200)))[0] == "auto"
    with bin_reduction_override("sparse"):
        assert resolve_bin_reduction(cp.asarray(edges))[0] == "sparse"
    with pytest.raises(ValueError, match="uniform"):
        run_bin_mean_reduction_kernel(
            cp.asarray(e32),
            cp.asarray(a32),
            cp.asarray(w32),
            cp.asarray(clamped),
            cp.asarray(1 / np.diff(clamped)),
            out=out,
            method="fourier",
        )


def test_segmented_device_route_matches_exact_and_near_far_per_run(cp, monkeypatch):
    """#1390: on a piecewise-uniform axis each uniform run takes the device Fourier
    route (exact bin means, no envelope) and the leftover bins the near/far kernel.

    Validation: cxr-line-fourier-reduction, sinc-bin-far-envelope
    """
    from pyrite.montecarlo.spectrum.cxr import _bin_quadrature
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import (
        _host_bin_mean,
        resolve_bin_reduction,
        run_bin_mean_reduction_kernel,
    )
    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import DIRECT_FP32_PHASE_ERROR

    monkeypatch.setattr(_bin_quadrature, "_cupy_backend", lambda: True)
    monkeypatch.setattr(_bin_quadrature, "_to_cpu", cp.asnumpy)
    rng = np.random.default_rng(1390)
    e, a, w = _line_set(rng, 300)
    e, a, w = (np.asarray(x, dtype=np.float32).astype(float) for x in (e, a, w))
    edges = np.r_[
        np.arange(400.0, 700.0, 0.25),
        700.0,
        700.6,
        701.5,
        702.0,
        np.arange(702.5, 900.0, 0.5),
        901.2,
        np.arange(901.7, 1102.0, 0.5),
    ]
    method, runs, flush = resolve_bin_reduction(cp.asarray(edges))
    assert method == "segmented" and flush is not None
    # Two leftover runs between Fourier runs share one near/far launch.
    assert [r[2] is None for r in runs] == [False, True, False, True, False]
    out = cp.zeros(edges.size - 1, dtype=cp.float64)
    run_bin_mean_reduction_kernel(
        *(cp.asarray(x) for x in (e, a, w, edges, 1 / np.diff(edges))),
        out=out,
        method=method,
        fourier_axis=runs,
    )
    got = cp.asnumpy(out)
    inv = 1 / np.diff(edges)
    exact = w @ _host_bin_mean(a, e, edges, inv, exact_widths=None)
    near_far = w @ _host_bin_mean(a, e, edges, inv)
    scale = np.abs(w).sum()
    for start, stop, axis in runs:
        want = (exact if axis is not None else near_far)[start:stop]
        tolerance = 1e-7
        if axis is not None:
            # The positive triangular coefficients sum, with their mirrored
            # modes and DC term, to the periodized unit peak. The noncentral
            # images are bounded by the period selection, and the bin sinc
            # multiplier has magnitude at most one. Use the phase-factor
            # bound on that coefficient mass with a margin for the images.
            tolerance += np.sqrt(2) * DIRECT_FP32_PHASE_ERROR * (1 + 1e-6)
        assert np.max(abs(got[start:stop] - want)) < tolerance * scale


def test_es_width_follows_tolerance():
    from pyrite.montecarlo.spectrum.cxr._fourier_spread import es_width

    assert [es_width(e) for e in (1e-1, 1e-6, 1e-12, 1e-15)] == [2, 7, 13, 16]
    with pytest.raises(ValueError, match="eps"):
        es_width(0.0)


def _horner_phi(width, xf, p):
    """Host mirror of ``es_gather``'s kernel value at point ``p`` (row, variable, skip)."""
    from pyrite.montecarlo.spectrum.cxr._fourier_spread import _horner_table

    rows, s_max = _horner_table(width)
    half, hs = 0.5 * width, 0.5 * s_max
    if p in (0, width - 1):
        y = (xf if p == 0 else 1.0 - xf) / half
        s = np.sqrt(y * (2.0 - y))
        upper = s > hs
        t = 2.0 * (s - np.where(upper, hs, 0.0)) / hs - 1.0
        row = np.where(upper, width if p == 0 else width + 1, p)
    else:
        t, row = 2.0 * xf - 1.0, np.full(xf.shape, p)
    phi = rows[row, -1]
    for k in range(rows.shape[1] - 2, -1, -1):
        phi = phi * t + rows[row, k]
    z = (xf - half + p) / half
    return np.where(1.0 - z * z <= 0.0, 0.0, phi)


@pytest.mark.parametrize("width", range(2, 17))
def test_gather_kernel_polynomials_stay_inside_their_bound(width):
    """Host-only (#1987): every point's polynomial is within HORNER_PHI_ERROR of the ES kernel.

    Covers the edge pieces' split, the skipped ``|z| = 1`` terms and both
    ends of the first-point offset ``xf`` in [0, 1).
    """
    from pyrite.montecarlo.spectrum.cxr._fourier_spread import _BETA_PER_WIDTH, HORNER_PHI_ERROR

    beta, half = _BETA_PER_WIDTH * width, 0.5 * width
    xf = np.r_[0.0, np.linspace(0.0, 1.0, 40001)[1:-1], np.nextafter(1.0, 0.0)]
    for p in range(width):
        z = (xf - half + p) / half
        arg = 1.0 - z * z
        exact = np.where(arg > 0.0, np.exp(beta * (np.sqrt(np.clip(arg, 0.0, None)) - 1.0)), 0.0)
        assert np.max(np.abs(_horner_phi(width, xf, p) - exact)) <= HORNER_PHI_ERROR
    assert _horner_phi(width, np.array([0.0]), 0)[0] == 0.0  # z_0 = -1: no term


def test_gather_spreader_matches_atomic_across_batches_and_wrap(cp, monkeypatch):
    """Batched warp gather (#1297) = atomic spread up to FP64 summation order.

    Phases sit on and next to multiples of 2 pi (the fine-grid wrap) and in a
    dense cluster (many copies per fine point, several warp items); a tiny
    batch cap forces several batches, one rectangle each or shared.
    """
    from pyrite.montecarlo.spectrum.cxr import _fourier_spread

    rng = np.random.default_rng(1297)
    edge = 2 * np.pi * rng.integers(-3, 4, 300) + rng.normal(scale=1e-3, size=300)
    phase = np.r_[edge, 2 * np.pi * np.arange(-2, 3), rng.normal(1.0, 1e-4, 3000)]
    phase = np.r_[phase, rng.uniform(-30.0, 30.0, 4000)]
    rows = rng.normal(size=(2, phase.size))
    rects = [(1, 40, 0, phase.size), (40, 300, 1000, 6000), (300, 5000, 5500, phase.size)]
    monkeypatch.setattr(_fourier_spread, "_BATCH_SOURCES", 5000)
    assert list(_fourier_spread._batches([phase.size, 5000, phase.size - 5500])) == [
        (0, 1),
        (1, 2),
        (2, 3),
    ]
    d_phase, d_rows = cp.asarray(phase), cp.asarray(rows)
    got = list(_fourier_spread.es_gather_moments(d_phase, d_rows, rects, eps=1e-9))
    for (j0, j1, lo, hi), (g0, g1, moments) in zip(rects, got, strict=True):
        assert (g0, g1) == (j0, j1)
        atomic = es_mode_transform(
            d_phase[lo:hi], d_rows[:, lo:hi], j0, j1, eps=1e-9, spread="atomic"
        )
        scale = abs(rows[:, lo:hi]).sum(axis=1)[:, None]
        assert np.all(abs(cp.asnumpy(moments - atomic)) <= 1e-13 * scale)
        exact = direct_mode_transform(phase[lo:hi], rows[:, lo:hi], j0, j1)
        assert np.all(abs(cp.asnumpy(moments) - exact) <= 2e-8 * scale)
    monkeypatch.setattr(_fourier_spread, "_BATCH_SOURCES", 1 << 23)
    together = list(_fourier_spread.es_gather_moments(d_phase, d_rows, rects, eps=1e-9))
    for (_, _, a), (_, _, b) in zip(got, together, strict=True):
        np.testing.assert_allclose(
            cp.asnumpy(a), cp.asnumpy(b), rtol=0, atol=1e-12 * abs(rows).sum()
        )


def test_unknown_spreader_is_refused(cp):
    with pytest.raises(ValueError, match="spread"):
        es_mode_transform(cp.zeros(3), cp.zeros((2, 3)), 1, 4, spread="tiles")
    with pytest.raises(ValueError, match="spread"):
        cuda_positive_modes(np.ones(1), np.ones(1), np.ones(1), 0.0, 1.0, spread="tiles")


def test_gather_batches_respect_the_fine_grid_cap(monkeypatch):
    """Host-only: a batch closes before its shared fine grid passes ``_BATCH_FINE`` (#1320)."""
    from pyrite.montecarlo.spectrum.cxr import _fourier_spread

    monkeypatch.setattr(_fourier_spread, "_BATCH_FINE", 100)
    batches = list(_fourier_spread._batches([5, 5, 5, 5], [60, 30, 20, 200]))
    assert batches == [(0, 2), (2, 3), (3, 4)]
    assert list(_fourier_spread._batches([5, 5])) == [(0, 2)]


def _mixed_width_lines():
    """A broad Fourier line (P ~ 6e5 eV) next to lines far narrower than a bin."""
    rng = np.random.default_rng(1320)
    e = np.r_[rng.uniform(600.0, 1100.0, 200), 820.0, 640.0, 1010.0, 900.0]
    width = np.r_[rng.uniform(0.5, 40.0, 200), 900.0, 0.002, 0.01, 0.05]
    w = np.r_[rng.uniform(-1.0, 1.0, 200), 1.0, 3.0, -2.0, 1.5]
    return e, np.pi / width, w


@pytest.mark.parametrize("cap", [None, 1 << 12])
def test_over_cap_lines_take_near_far_without_huge_workspaces(cp, cap):
    """Lines of ~3e8 modes leave the Fourier route; the spectrum matches exact bins (#1320).

    Before #1320 the 0.002 eV line asked for ~3e8 modes (a 75 GiB kernel-transform
    workspace). The default cap sends the three narrowest lines to near/far; a
    small cap also moves part of the random set, exercising both routes together.
    """
    from pyrite.montecarlo.spectrum.cxr import _fourier_cuda
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import uniform_bin_axis
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean

    e, a, w = _mixed_width_lines()
    grid = 500.0 + 0.25 * np.arange(2401)
    edges = np.r_[grid - 0.125, grid[-1] + 0.125]
    exact = w @ _host_bin_mean(a, e, edges, 1 / np.diff(edges), exact_widths=None)
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    kwargs = {} if cap is None else {"max_line_modes": cap}
    device = cp.asnumpy(
        _fourier_cuda.cuda_fourier_bin_mean_reduce(
            cp.asarray(e), cp.asarray(a), cp.asarray(w), uniform_bin_axis(grid), **kwargs
        )
    )
    assert pool.total_bytes() < 2 << 30
    # Near/far takes float32 line inputs and the far envelope (sinc-bin-near-far).
    assert np.max(abs(device - exact)) < 1e-5 * np.abs(exact).max()
    assert abs(device.sum() - exact.sum()) < 1e-6 * np.abs(w * np.pi / a).sum()


def test_over_cap_near_far_keeps_fp64_positions_at_high_energy(cp):
    """Over-cap lines at E ~ 1e5 eV are placed to FP64, not float32 ``E`` (#1320).

    The near/far kernel takes float32 positions: half an ulp of 1e5 eV is
    4e-3 eV, above the 0.002 eV line width. Lines sitting 1e-3 eV from a bin
    edge move whole bins' worth of mass if ``E`` is rounded un-shifted.
    """
    from pyrite.montecarlo.spectrum.cxr import _fourier_cuda
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import uniform_bin_axis
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean

    e, a, w = _mixed_width_lines()
    shift = 99_000.0
    grid = 99_500.0 + 0.25 * np.arange(2401)
    edges = np.r_[grid - 0.125, grid[-1] + 0.125]
    e = e + shift
    # The three narrow lines (last three): FP64-exact offsets of 1e-3 eV from edges.
    e[-3:] = edges[[800, 1200, 1600]] + 1e-3
    exact = w @ _host_bin_mean(a, e, edges, 1 / np.diff(edges), exact_widths=None)
    device = cp.asnumpy(
        _fourier_cuda.cuda_fourier_bin_mean_reduce(
            cp.asarray(e),
            cp.asarray(a),
            cp.asarray(w),
            uniform_bin_axis(grid),
            max_line_modes=1 << 12,
        )
    )
    # Shifted float32 positions leave <= 2**-24 |E - c0| (~5e-5 here: lines 1 meV
    # from edges, the worst case); un-shifted float32 E gives ~9e-3 (host emulation).
    assert np.max(abs(device - exact)) < 1e-4 * np.abs(exact).max()
    assert abs(device.sum() - exact.sum()) < 1e-6 * np.abs(w * np.pi / a).sum()


# ---- shared-mode runs (#1392) ---------------------------------------------------
def test_device_type2_uses_backend_mesh_and_matching_factors(cp):
    from pyrite.montecarlo.spectrum.cxr import _fourier_spread as es

    # Two output points isolate the interpolation path. A prime retained-mode
    # count makes the ROCm padding observable without a large FFT or grid.
    modes, j0, eps = 4099, 7, 1e-12
    coeffs = np.linspace(-1.0, 1.0, modes) * np.exp(0.17j * np.arange(modes))
    x = np.array([-0.4, 0.3])
    plans = {}
    got = es.es_mode_evaluate(cp.asarray(coeffs), j0, cp.asarray(x), eps=eps, plans=plans)
    length = 8232 if cp.cuda.runtime.is_hip else 8198
    width = es.es_width(eps)
    np.testing.assert_allclose(
        cp.asnumpy(plans[modes, length, width]),
        es._deconvolution(np, modes, length, width),
        rtol=1e-13,
    )
    want = np.exp(1j * np.outer(x, j0 + np.arange(modes))) @ coeffs
    assert np.max(np.abs(cp.asnumpy(got) - want)) <= 10 * eps * np.abs(coeffs).sum()


@pytest.mark.parametrize(("modes", "j0", "eps"), [(1, 0, 1e-12), (37, 0, 1e-9), (4097, 5, 1e-12)])
def test_device_type2_matches_direct_sums_and_the_host_type2(cp, monkeypatch, modes, j0, eps):
    """Validation: cxr-line-fourier-reduction"""
    from pyrite.montecarlo.spectrum.cxr import _fourier_host
    from pyrite.montecarlo.spectrum.cxr._fourier_spread import es_mode_evaluate

    rng = np.random.default_rng(1392)
    coeffs = rng.normal(size=modes) + 1j * rng.normal(size=modes)
    x = rng.uniform(-30.0, 30.0, 400)
    want = np.exp(1j * np.outer(x, np.arange(j0, j0 + modes))) @ coeffs
    plans = {}
    got = cp.asnumpy(es_mode_evaluate(cp.asarray(coeffs), j0, cp.asarray(x), eps=eps, plans=plans))
    ((_, length, _),) = plans
    l1 = np.abs(coeffs).sum()
    assert np.abs(got - want).max() <= 10 * eps * l1
    # Match the internal sampling grid to isolate backend arithmetic.
    monkeypatch.setattr(_fourier_host, "_type2_fine_size", lambda modes, width: length)
    host = _fourier_host.host_es_mode_evaluate(coeffs, j0, x, eps=eps)
    assert np.abs(got - host).max() <= 1e-12 * l1


def test_device_shared_mode_runs_match_the_host_and_exact_bin_means(cp):
    """Device shared-mode runs = host shared-mode runs within the device NUFFT
    and fp32-direct tolerances; exact bin means within the route bound.

    Validation: cxr-line-fourier-reduction, cxr-line-broad-interpolation
    """
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean
    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import cuda_fourier_runs_reduce
    from pyrite.montecarlo.spectrum.cxr._fourier_host import host_fourier_runs_reduce

    rng = np.random.default_rng(1392)
    E = np.r_[rng.uniform(600.0, 1100.0, 300), 820.0, 950.0]
    a = np.pi / np.r_[rng.uniform(0.5, 40.0, 300), 900.0, 1500.0]
    w = np.r_[rng.uniform(-1.0, 1.0, 300), 1.0, 0.7]
    w[::9] = 0.0
    axes = [(600.0, 0.25, 801), (801.0, 0.4, 300), (922.0, 0.25, 400), (1100.0, 0.31, 64)]
    got = cuda_fourier_runs_reduce(*(cp.asarray(v) for v in (E, a, w)), axes)
    host = host_fourier_runs_reduce(E, a, w, axes)
    mass = np.abs(w * np.pi / a).sum()
    for part, ref, (c0, h, n) in zip(got, host, axes, strict=True):
        centres = c0 + h * np.arange(n)
        edges = np.r_[centres - 0.5 * h, centres[-1] + 0.5 * h]
        exact = w @ _host_bin_mean(a, E, edges, np.full(n, 1.0 / h))
        part = cp.asnumpy(part)
        assert np.abs(part - ref).max() <= 1e-8 * mass
        assert np.abs(part - exact).max() <= 1e-6 * np.abs(exact).max()


def test_fused_moment_combine_is_bitwise_the_cupy_combine(cp):
    """#1481: one-launch combine = ``out[j0:j1] += m[0] - t m[1]`` on the same spectra.

    The gather itself sums atomically (not reproducible run to run), so both
    combines consume the same yielded spectra; overlapping mode ranges check
    the accumulation order into ``out``.
    """
    from pyrite.montecarlo.spectrum.cxr import _fourier_spread

    rng = np.random.default_rng(1481)
    phase = cp.asarray(rng.uniform(-40.0, 40.0, 6000))
    rows = cp.asarray(rng.normal(size=(2, phase.size)))
    rects = [(1, 64, 0, 6000), (64, 96, 100, 3000), (1, 33, 2000, 5999), (33, 545, 0, 4000)]
    dt = 2.0 * np.pi / 1234.5
    fused = cp.zeros(546, dtype=cp.complex128)
    ref = cp.zeros_like(fused)
    spectra = _fourier_spread._gather_spectra(phase, rows, rects, eps=1e-9)
    for j0, j1, spectrum, deconv in spectra:
        m = j1 - j0
        centred = cp.arange(-(m // 2), m - m // 2) % spectrum.shape[1]
        moments = spectrum[:, centred] * deconv
        t = dt * cp.arange(j0, j1, dtype=cp.float64)
        ref[j0:j1] += moments[0] - t * moments[1]
        _fourier_spread.combine_moments(fused, j0, j1, spectrum, deconv, dt)
    if cp.cuda.runtime.is_hip:
        # HIP CuPy can contract complex elementwise arithmetic in the reference.
        np.testing.assert_allclose(cp.asnumpy(fused), cp.asnumpy(ref), rtol=8e-15, atol=1e-13)
    else:
        np.testing.assert_array_equal(cp.asnumpy(fused), cp.asnumpy(ref))
    assert cp.asnumpy(fused[1:545]).all()  # every rectangle-covered mode


def test_batched_moment_combine_preserves_overlapping_addition_order(cp, monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _fourier_spread

    ranges = [(1, 3), (3, 5), (1, 3), (1, 3)]
    spectra = cp.zeros((4, 2, 8), dtype=cp.complex128)
    spectra[:, 0, :] = cp.asarray([2.0**54, 7, -(2.0**54), 1])[:, None] * (1 + 1j)
    monkeypatch.setattr(
        _fourier_spread, "_gather_spectrum_batches", lambda *args, **kwargs: [(ranges, spectra)]
    )
    deconv = cp.ones(2, dtype=cp.float64)
    monkeypatch.setattr(_fourier_spread, "_gather_deconvolution", lambda *args: deconv)
    out = cp.zeros(5, dtype=cp.complex128)
    _fourier_spread.es_gather_accumulate(None, None, None, out, 0.1)
    np.testing.assert_array_equal(cp.asnumpy(out), [0, 1 + 1j, 1 + 1j, 7 + 7j, 7 + 7j])


@pytest.mark.parametrize("top", [0, 1, 7, 64, 700, 5000])
def test_device_cutoff_plan_equals_host_plan(cp, top):
    """#1481: the device odd-prefix plan returns the host per-bit rows, in order."""
    from pyrite.montecarlo.spectrum.cxr._fourier_cutoffs import cutoff_rectangle_array

    rng = np.random.default_rng(top + 1481)
    counts = np.sort(rng.integers(0, top + 1, 3000))
    counts[-1] = top
    got = cp.asnumpy(cutoff_rectangle_array(cp.asarray(counts), xp=cp))
    np.testing.assert_array_equal(got, cutoff_rectangle_array(counts))
    with pytest.raises(ValueError, match="sorted"):
        cutoff_rectangle_array(cp.asarray([2, 1]), xp=cp)


def test_device_envelope_at_series_boundary(cp):
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import _envelope_node_sums
    from pyrite.montecarlo.spectrum.cxr._fourier_cuda import _device_envelope_node_sums

    # P = pi makes the device's scaled coordinates exactly the node offsets.
    boundary = np.array([np.nextafter(0.2, 0.0), 0.2, np.nextafter(0.2, 1.0)])
    nodes = np.resize(np.r_[-boundary, boundary], 24)
    energies, weights = np.array([0.0]), np.array([1.0])
    actual = _device_envelope_node_sums(cp.asarray(energies), cp.asarray(weights), nodes, np.pi)
    expected = _envelope_node_sums(energies, weights, nodes, np.pi)
    # The direct form subtracts terms of order 25 at the series boundary.
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=2e-14)
