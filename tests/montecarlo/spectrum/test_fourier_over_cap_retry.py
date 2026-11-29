"""#1500: narrow lines get a second Fourier pass, on both backends."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.cxr import _fourier_host
from pyrite.montecarlo.spectrum.cxr._bin_fourier import (
    FOURIER_MAX_LINE_MODES,
    FOURIER_RESIDUAL_TOL,
    fourier_period,
    image_residual_bounds,
)
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import _host_bin_mean


def _backend_routes(backend):
    if backend == "cuda":
        cp = pytest.importorskip("cupy")
        try:
            available = cp.cuda.runtime.getDeviceCount() > 0
        except cp.cuda.runtime.CUDARuntimeError:
            available = False
        if not available:
            pytest.skip("no GPU available")
        from pyrite.montecarlo.spectrum.cxr import _fourier_cuda as mod

        uniform = mod.cuda_fourier_bin_mean_reduce
        shared = mod.cuda_fourier_runs_reduce
        modes_name = "cuda_positive_modes"
        near_name = "_near_far_lines"
        to_host = cp.asnumpy
        xp = cp
        options = {"direct_precision": "fp64", "eps": 1e-12}
    else:
        mod = _fourier_host
        uniform = mod.host_fourier_bin_mean_reduce
        shared = mod.host_fourier_runs_reduce
        modes_name = "_positive_modes"
        near_name = "host_near_far_bin_mean_reduce"
        to_host = np.asarray
        xp = np
        options = {}

    return mod, uniform, shared, modes_name, near_name, to_host, xp, options


@pytest.mark.parametrize("backend", ["host", "cuda"])
@pytest.mark.parametrize("segmented", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("broad", [False, True])
def test_over_cap_retry(monkeypatch, backend, segmented, fallback, broad):
    """Two Fourier periods coexist with broad and residual near/far routes.

    Validation: cxr-line-fourier-reduction, cxr-line-broad-interpolation
    """
    mod, uniform, shared, modes_name, near_name, to_host, xp, options = _backend_routes(backend)

    axes = [(500.0, 0.5, 201)]
    if segmented:
        axes.append((605.0, 1.0, 51))
    E = np.array([530.0, 551.25, 560.0])
    width = np.array([100.0, 1.0, 1.2])
    w = np.array([1.0, -0.8, 0.5])
    if fallback:
        E = np.r_[E, 570.25]
        width = np.r_[width, 0.01]
        w = np.r_[w, 0.3]
    a = np.pi / width
    cap = 1024
    P = max(fourier_period(E, a, *axis)[1] for axis in axes)
    assert np.array_equal(np.floor(P / width) > cap, width < 100.0)
    P_retry = max(fourier_period(E[1:], a[1:], *axis)[1] for axis in axes)
    assert np.array_equal(np.floor(P_retry / width[1:]) > cap, width[1:] < 0.1)

    # Calculate the periods before introducing a line that must be removed
    # by the broad route. Its width must not inflate either Fourier period.
    if broad:
        E = np.r_[E, 580.0]
        a = np.r_[a, np.pi / 10000.0]
        w = np.r_[w, -0.2]

    transforms = []
    fallback_lines = []
    broad_lines = []
    modes = getattr(mod, modes_name)
    near = getattr(mod, near_name)
    broad_reduce = mod.broad_bin_mean_reduce

    def record_modes(E, a, w, c0, period, *args, **kwargs):
        transforms.append((period, to_host(E).copy()))
        assert np.floor(2.0 * to_host(a) / (2.0 * np.pi / period)).max() <= cap
        return modes(E, a, w, c0, period, *args, **kwargs)

    def record_near(E, a, w, axis):
        fallback_lines.append(to_host(E).copy())
        return near(E, a, w, axis)

    def record_broad(E, a, w, *args, **kwargs):
        broad_lines.append(to_host(E).copy())
        return broad_reduce(E, a, w, *args, **kwargs)

    monkeypatch.setattr(mod, modes_name, record_modes)
    monkeypatch.setattr(mod, near_name, record_near)
    monkeypatch.setattr(mod, "broad_bin_mean_reduce", record_broad)
    kwargs = dict(broad_width_eV=1000.0 if broad else None, max_line_modes=cap, **options)
    arrays = tuple(xp.asarray(x) for x in (E, a, w))
    if segmented:
        results = shared(*arrays, axes, **kwargs)
    else:
        results = [uniform(*arrays, axes[0], **kwargs)]
    assert len(transforms) == 2
    assert sorted(p for p, _ in transforms) == [P_retry, P]
    assert sorted(np.concatenate([e for _, e in transforms])) == sorted(E[:3])
    assert len(fallback_lines) == (len(axes) if fallback else 0)
    for e in fallback_lines:
        np.testing.assert_array_equal(e, [570.25])
    assert len(broad_lines) == (len(axes) if broad else 0)
    for e in broad_lines:
        np.testing.assert_array_equal(e, [580.0])

    for (c0, h, n), result in zip(axes, results, strict=True):
        edges = c0 + h * (np.arange(n + 1) - 0.5)
        exact = w @ _host_bin_mean(a, E, edges, np.full(n, 1.0 / h), exact_widths=None)
        # Image bound is 2*tau per Fourier line peak, plus numerical error.
        # For the remaining near/far line allow its existing far-envelope bound.
        bound = 2 * FOURIER_RESIDUAL_TOL * np.abs(w[:3]).sum() + 1e-9
        if fallback:
            bound += 1.3e-5 * abs(w[3])
        if broad:
            bound += FOURIER_RESIDUAL_TOL * abs(w[-1])
        assert np.max(np.abs(to_host(result) - exact)) <= bound


@pytest.mark.parametrize("backend", ["host", "cuda"])
@pytest.mark.parametrize("segmented", [False, True])
def test_all_over_cap_keeps_near_far(monkeypatch, backend, segmented):
    """An entirely rejected set stays on near/far, without a Fourier pass.

    Validation: cxr-line-fourier-reduction
    """
    mod, uniform, shared, modes_name, near_name, to_host, xp, options = _backend_routes(backend)
    axes = [(500.0, 0.5, 201)]
    if segmented:
        axes.append((605.0, 1.0, 51))
    E = np.array([530.0, 551.25])
    a = np.pi / np.array([0.001, 0.002])
    w = np.array([1.0, -0.8])
    cap = 16
    period = max(fourier_period(E, a, *axis)[1] for axis in axes)
    assert np.all(np.floor(a * period / np.pi) > cap)

    calls = []
    near = getattr(mod, near_name)
    arrays = tuple(xp.asarray(x) for x in (E, a, w))
    expected = [to_host(near(*arrays, axis)) for axis in axes]

    def record_near(E, a, w, axis):
        calls.append((to_host(E).copy(), axis))
        return near(E, a, w, axis)

    def unexpected_modes(*args, **kwargs):
        pytest.fail("all-over-cap lines must not enter Fourier synthesis")

    monkeypatch.setattr(mod, near_name, record_near)
    monkeypatch.setattr(mod, modes_name, unexpected_modes)
    kwargs = dict(broad_width_eV=None, max_line_modes=cap, **options)
    if segmented:
        actual = shared(*arrays, axes, **kwargs)
    else:
        actual = [uniform(*arrays, axes[0], **kwargs)]
    assert len(calls) == len(axes)
    for (centres, axis), expected_axis, got, want in zip(
        calls, axes, actual, expected, strict=True
    ):
        np.testing.assert_array_equal(centres, E)
        assert axis == expected_axis
        np.testing.assert_array_equal(to_host(got), want)


@pytest.mark.slow
def test_retry_at_1320_scale_against_exact_sampled_bins(monkeypatch):
    """Exercise the production cap and actual #1500 synthetic replay scale.

    Validation: cxr-line-fourier-reduction
    """
    rng = np.random.default_rng(1500)
    axes = [(50.125, 0.25, 100_000), (25_050.225, 0.45585, 2_064_550)]
    width = np.r_[55_500.0, rng.uniform(1.1, 5.6, 12_888)]
    E = np.r_[480_000.0, rng.uniform(100.0, 965_000.0, 12_888)]
    w = rng.uniform(0.1, 1.0, width.size)
    a = np.pi / width
    primary = max(fourier_period(E, a, *axis)[1] for axis in axes)
    retry = max(fourier_period(E[1:], a[1:], *axis)[1] for axis in axes)
    cap = FOURIER_MAX_LINE_MODES
    np.testing.assert_array_equal(np.floor(primary / width) > cap, width < 10.0)
    assert np.max(np.floor(retry / width[1:])) <= cap

    calls = []
    modes = _fourier_host._positive_modes

    def record_modes(E, a, w, c0, period, *args, **kwargs):
        calls.append((period, E.size))
        return modes(E, a, w, c0, period, *args, **kwargs)

    def unexpected_near(*args, **kwargs):
        pytest.fail("the production-scale synthetic retry should rescue every narrow line")

    monkeypatch.setattr(_fourier_host, "_positive_modes", record_modes)
    monkeypatch.setattr(_fourier_host, "host_near_far_bin_mean_reduce", unexpected_near)
    results = _fourier_host.host_fourier_runs_reduce(E, a, w, axes)
    assert calls == [(retry, 12_888), (primary, 1)]
    for axis, result in zip(axes, results, strict=True):
        _check_exact_samples(E, a, w, axis, result, primary, retry, rng)


def _check_exact_samples(E, a, w, axis, result, primary, retry, rng):
    """Check band edges, strongest lines, peak, and deterministic random bins."""
    c0, h, n = axis
    assert result.shape == (n,)
    assert np.isfinite(result).all()
    # Exact per-line image bounds, evaluated with each subset's actual shared
    # period and this run's own span. The extra term covers numerical error,
    # not the near/far allowance (that route must never have been called).
    bound = 1e-9 * np.abs(w).sum()
    for subset, period in ((slice(0, 1), primary), (slice(1, None), retry)):
        span = fourier_period(E[subset], a[subset], *axis)[2]
        pointwise, _ = image_residual_bounds(a[subset], period, span, h, n * h)
        bound += float(np.abs(w[subset]) @ pointwise)

    # Sample actual line cores, not just uniform random bins (which mostly
    # miss the narrow peaks). Keep the exact reference O(lines * samples).
    inside = np.flatnonzero((E >= c0 - h / 2) & (E < c0 + (n - 0.5) * h))
    strongest = inside[np.argsort(w[inside])[-16:]]
    cores = np.rint((E[strongest] - c0) / h).astype(np.int64)
    indices = np.unique(
        np.clip(
            np.r_[0, 1, n - 2, n - 1, np.argmax(result), cores, rng.integers(n, size=24)],
            0,
            n - 1,
        )
    )
    for index in indices:
        edges = c0 + h * (index + np.array([-0.5, 0.5]))
        exact = w @ _host_bin_mean(a, E, edges, np.array([1.0 / h]), exact_widths=None)
        assert abs(result[index] - exact[0]) <= bound, (axis, index, bound)
