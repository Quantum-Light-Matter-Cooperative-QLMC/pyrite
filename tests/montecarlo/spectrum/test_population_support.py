"""Common-bin prefix support: no changed edges, bound the discarded mass."""

import numpy as np
import pytest
from scipy.integrate import quad

from pyrite.montecarlo.spectrum.cxr import _population_support as support


def test_prefix_preserves_centers_and_bounds_mass():
    e = np.array([20.0, 25.0, 40.0])
    a = np.array([1.0, 2.0, 3.0])
    w = np.array([1.0, 2.0, 0.2])
    edges = np.linspace(0.0, 20000.0, 2001)
    plan = support.plan_prefix(e, a, w, edges, 1e-3)
    assert 0 < plan.bins < len(edges) - 1
    assert edges[plan.bins] > e.max()
    # Numerically integrate the omitted spectrum over the same bins, using
    # quadrature of the smooth envelope as a stricter check on the actual sinc.
    cut, top = edges[plan.bins], edges[-1]
    upper = sum(
        quad(lambda x, wi=wi, ai=ai, ri=ri: wi / (ai * (x - ri)) ** 2, cut, top)[0]
        for ri, ai, wi in zip(e, a, w, strict=True)
    )
    lower = sum(
        quad(
            lambda x, wi=wi, ai=ai, ri=ri: wi * np.sinc(ai * (x - ri) / np.pi) ** 2,
            ri - np.pi / (2 * ai),
            ri + np.pi / (2 * ai),
        )[0]
        for ri, ai, wi in zip(e, a, w, strict=True)
    )
    assert upper / lower <= plan.relative_bound <= 1e-3


@pytest.mark.parametrize(
    "center,width,weight",
    [
        (19999.0, 1.0, 1.0),
        (20.0, 0.0, 1.0),
        (20.0, 1.0, -1.0),
        (20.0, np.nan, 1.0),
        (20001.0, 1.0, 1.0),
    ],
)
def test_refuses_uncertified_support(center, width, weight):
    edges = np.linspace(0.0, 20000.0, 2001)
    plan = support.plan_prefix(
        np.array([center]), np.array([width]), np.array([weight]), edges, 1e-3
    )
    assert plan.bins == edges.size - 1


def test_scope_and_common_edges(monkeypatch):
    from pyrite import _backend

    monkeypatch.setattr(_backend, "xp", np)
    edges = np.linspace(0.0, 20000.0, 2001)
    inv = 1 / np.diff(edges)
    e, a, w = np.array([20.0]), np.array([1.0]), np.array([1.0])
    out = np.zeros_like(inv)
    calls = []

    def reduce(_e, _a, _w, ed, iv, *, out, method, fourier_axis):
        calls.append((ed.copy(), iv.copy(), method, fourier_axis))
        out += 1
        return out

    def run(method="auto"):
        return support.reduce_supported_bins(
            reduce, e, a, w, edges, inv, out=out, method=method, fourier_axis=None
        )

    run()
    assert np.all(out == 1)
    out.fill(0)
    with support.population_support_override(1e-3) as stats:
        assert run() is out
    count = len(calls[-1][1])
    assert count < inv.size
    np.testing.assert_array_equal(calls[-1][0], edges[: count + 1])
    np.testing.assert_array_equal(calls[-1][1], inv[:count])
    assert np.all(out[:count] == 1) and np.all(out[count:] == 0)
    assert stats["pruned_flushes"] == 1
    assert stats["pairs_reduced"] == count
    with support.population_support_override(1e-3) as stats:
        run("segmented")
        run("fourier")  # #1572: measured negative; Fourier routes keep the full axis
    assert stats["reasons"] == {"unsupported_method": 2}
    assert calls[-1][2] == "fourier" and len(calls[-1][1]) == inv.size
    run()
    assert len(calls[-1][1]) == inv.size


@pytest.mark.parametrize("method", ["auto", "sparse"])
def test_device_reducer_prefix_parity(monkeypatch, method):
    cp = pytest.importorskip("cupy")
    try:
        devices = cp.cuda.runtime.getDeviceCount()
    except Exception:
        devices = 0
    if devices < 1:
        pytest.skip("CUDA/ROCm device required")
    from pyrite import _backend
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import run_bin_mean_reduction_kernel

    monkeypatch.setattr(_backend, "xp", cp)
    # Irregular common axis: a cropped axis rebuilt from nodes would alter
    # the final cell, whereas the actual common-edge prefix cannot do so.
    edges = np.r_[np.linspace(0.0, 100.0, 301), np.linspace(110.0, 20000.0, 1700)]
    widths = np.diff(edges)
    rng = np.random.default_rng(15)
    e = rng.uniform(20.0, 80.0, 64)
    a = rng.uniform(1.0, 3.0, 64)
    w = rng.uniform(0.1, 1.0, 64)
    args = tuple(cp.asarray(x) for x in (e, a, w, edges, 1.0 / widths))
    full = cp.zeros(widths.size, dtype=cp.float64)
    local = cp.zeros_like(full)
    run_bin_mean_reduction_kernel(*args, out=full, method=method)
    with support.population_support_override(1e-3) as stats:
        support.reduce_supported_bins(
            run_bin_mean_reduction_kernel, *args, out=local, method=method, fourier_axis=None
        )
    assert stats["pruned_flushes"] == 1
    reference, candidate = cp.asnumpy(full), cp.asnumpy(local)
    error = np.abs(candidate - reference)
    assert error @ widths / (reference @ widths) < 1.01e-3
    assert error.max() / reference.max() < 1e-3
