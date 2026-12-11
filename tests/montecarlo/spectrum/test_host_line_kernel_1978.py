"""Fused host CXR line kernel and rotation direct rectangles (#1978).

The fused kernel must build the same incoherent lines as the NumPy route up
to rounding, row by row, and both new kernels must not depend on thread
count.
"""

import numba
import numpy as np
import pytest

from pyrite.montecarlo import runner
from pyrite.montecarlo.spectrum.cxr import _fourier_host, _host_lines, _per_hkl
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override

from ..runner.test_fiber_history_replay_1527 import _case

VARIANTS = {"roll": {}, "quadrature": {"mosaic": True}, "sampled": {"joint": True}}


def _spectrum(case, tp, fused, monkeypatch):
    monkeypatch.setattr(_host_lines, "HOST_FUSED_LINES", fused)
    with bin_reduction_override("fourier", flush_lines=4096):
        return runner._spectrum_case(case, tp)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_fused_rows_match_numpy_rows(monkeypatch, variant):
    case = _case(8, 4, **VARIANTS[variant])
    tp = runner._transport_case(case, transport_core="per-electron")
    real = _per_hkl._reflection_lines
    rows = []

    def both(st, *args):
        monkeypatch.setattr(_host_lines, "HOST_FUSED_LINES", True)
        fused = real(st, *args)
        monkeypatch.setattr(_host_lines, "HOST_FUSED_LINES", False)
        reference = real(st, *args)
        monkeypatch.setattr(_host_lines, "HOST_FUSED_LINES", True)
        rows.append((fused, reference))
        return fused

    monkeypatch.setattr(_per_hkl, "_reflection_lines", both)
    calls = []
    kernel = _per_hkl.host_reflection_lines
    monkeypatch.setattr(
        _per_hkl, "host_reflection_lines", lambda *a, **k: calls.append(1) or kernel(*a, **k)
    )
    with bin_reduction_override("fourier", flush_lines=4096):
        runner._spectrum_case(case, tp)
    assert sum(r is not None for _, r in rows) >= 4
    assert len(calls) == len(rows)
    for fused, reference in rows:
        assert (fused is None) == (reference is None)
        if reference is None:
            continue
        np.testing.assert_array_equal(fused.idx, reference.idx)
        for name in ("E_r", "a_width", "weight", "T_abs"):
            want = np.asarray(getattr(reference, name))
            np.testing.assert_allclose(getattr(fused, name), want, rtol=1e-12, err_msg=name)
        assert len(fused.targets) == len(reference.targets)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_fused_spectrum_matches_numpy_route(monkeypatch, variant):
    case = _case(8, 4, **VARIANTS[variant])
    tp = runner._transport_case(case, transport_core="per-electron")
    reference = _spectrum(case, tp, False, monkeypatch)["spec"]
    actual = _spectrum(case, tp, True, monkeypatch)["spec"]
    assert reference.max() > 0
    assert np.abs(actual - reference).max() <= 1e-12 * reference.max()


def test_fused_spectrum_is_independent_of_thread_count(monkeypatch):
    case = _case(8, 4)
    tp = runner._transport_case(case, transport_core="per-electron")
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        serial = _spectrum(case, tp, True, monkeypatch)["spec"]
    finally:
        numba.set_num_threads(threads)
    assert np.array_equal(_spectrum(case, tp, True, monkeypatch)["spec"], serial)


def _rectangles(rng):
    """Random sorted-cutoff rectangles: wide and narrow, few and many lines."""
    rows, lo = [], 0
    for modes, lines in ((3, 5000), (31, 9000), (700, 40), (5000, 3), (1, 1), (64, 2049)):
        j0 = int(rng.integers(0, 200_000))
        rows.append((j0, j0 + modes, lo, lo + lines))
        lo += lines
    return np.array(rows, dtype=np.int64), lo


def _exact(phase, constant, linear, rectangles, dt, size):
    out = np.zeros(size, dtype=np.complex128)
    for j0, j1, lo, hi in rectangles:
        j = np.arange(j0, j1)[:, None]
        z = np.exp(-1j * j * phase[None, lo:hi])
        out[j0:j1] += z @ constant[lo:hi] - dt * j[:, 0] * (z @ linear[lo:hi])
    return out


def test_direct_rectangles_match_exact_phases_and_thread_count():
    rng = np.random.default_rng(1978)
    rectangles, n_lines = _rectangles(rng)
    phase = rng.uniform(0.0, 0.2, n_lines)
    constant = rng.uniform(0.5, 2.0, n_lines)
    linear = constant * rng.uniform(0.0, 1.0, n_lines)
    size, dt = int(rectangles[:, 1].max()), 1e-3
    exact = _exact(phase, constant, linear, rectangles, dt, size)
    outs = []
    threads = numba.get_num_threads()
    try:
        for n in (1, threads):
            numba.set_num_threads(n)
            out = np.zeros(size, dtype=np.complex128)
            _fourier_host._direct_rectangles(phase, constant, linear, rectangles, dt, out, 4 * n)
            outs.append(out)
    finally:
        numba.set_num_threads(threads)
    assert np.array_equal(outs[0], outs[1])
    scale = np.sum(np.abs(constant)) + np.sum(np.abs(linear)) * dt * size
    assert np.abs(outs[0] - exact).max() <= 1e-12 * scale
