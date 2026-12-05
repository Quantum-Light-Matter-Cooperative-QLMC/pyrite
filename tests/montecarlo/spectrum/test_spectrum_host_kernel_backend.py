"""The private ``PYRITE_KERNEL_BACKEND`` selector on the spectrum host routines.

``rust`` routes the CPU (NumPy) path of ``cxr/_recoil.py``,
``brem_lattice_share.py`` and ``segment_escape.py`` to their
``pyrite._native`` twins (selector: ``montecarlo/transport/_kernel_backend``;
bit parity of each twin: ``test_native_spectrum_host_parity.py``). The
default ``numba`` backend changes nothing. Per routed call site these tests
spy the dispatch -- the native twin runs under ``rust``, the NumPy reference
under the default -- with ``threads=numba.get_num_threads()``, and the
signed-zero-gated escape routines fall back to the reference when the
``numpy_signed_zero`` site is forced unreproducible.
"""

import numpy as np
import pytest
from numba import get_num_threads

import pyrite._native as native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.brem_lattice_share import (
    LatticeShareKernel,
    _kernel_at_T,
    _share_profiles,
)
from pyrite.montecarlo.spectrum.cxr._recoil import _line_recoil_terms, _quantum_line_factors
from pyrite.montecarlo.spectrum.segment_escape import mean_transmission, piece_mean_transmission
from tests.helpers.native_parity import assert_same_bits

BACKEND_ENV = "PYRITE_KERNEL_BACKEND"

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the host routines score the float64 NumPy backend only",
)


def _spy(monkeypatch, name, calls):
    reference = getattr(native, name)

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return reference(*args, **kwargs)

    monkeypatch.setattr(native, name, spy)


def _assert_routing(monkeypatch, run, native_name, expect_threads=True):
    """Run ``run`` under the default then under ``rust``, spying the twin.

    The native twin may only run under ``rust``; under the default backend
    ``run`` must use the NumPy reference (no twin call). Routed twins also
    receive ``threads=get_num_threads()``.
    """
    calls = []
    _spy(monkeypatch, native_name, calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = run()
    assert not calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = run()
    assert calls, f"{native_name} was not called under rust"
    for _args, kwargs in calls:
        if expect_threads:
            assert kwargs.get("threads") == get_num_threads(), (native_name, kwargs)
    return numba_result, rust_result


def _assert_bit_identical(monkeypatch, run, native_name):
    numba_result, rust_result = _assert_routing(monkeypatch, run, native_name)
    for got, want in zip(numba_result, rust_result, strict=True):
        assert_same_bits(got, want)


def _recoil_args(rng, n=64):
    return (
        0.0038620751509868307,
        1.0586,
        rng.uniform(-2.0, 2.0, n),
        rng.uniform(-2.0, 2.0, n),
        rng.uniform(-2.0, 2.0, n),
        rng.uniform(0.0, 20.0, n),
        rng.uniform(0.0, 5.0, n),
        rng.uniform(-1.0, 1.0, n),
        rng.uniform(-1.0, 1.0, n),
        rng.uniform(-1.0, 1.0, n),
    )


def test_quantum_line_factors_routing(monkeypatch):
    rng = np.random.default_rng(901)
    args = _recoil_args(rng)

    def run():
        return _quantum_line_factors(*args)

    _assert_bit_identical(monkeypatch, run, "spectrum_host_quantum_line_factors")


def test_line_recoil_terms_routing(monkeypatch):
    rng = np.random.default_rng(902)
    g2 = rng.uniform(0.0, 20.0, 64)
    n_dot_g = rng.uniform(-3.0, 3.0, 64)

    def run():
        r_num, r_den, inv_e = _line_recoil_terms(1.0586, g2, n_dot_g)
        return r_num, r_den, np.broadcast_to(inv_e, r_num.shape)

    _assert_bit_identical(monkeypatch, run, "spectrum_host_line_recoil_terms")


def test_quantum_line_factors_fallback(monkeypatch):
    """A float32 (or otherwise untaken) argument keeps the reference under ``rust``."""
    rng = np.random.default_rng(903)
    args = list(_recoil_args(rng, 8))
    args[5] = args[5].astype(np.float32)  # g2 in float32: reference computes in float32
    calls = []
    _spy(monkeypatch, "spectrum_host_quantum_line_factors", calls)
    monkeypatch.setenv(BACKEND_ENV, "rust")
    _quantum_line_factors(*args)
    assert not calls
    # ... and the float64 form routes.
    args[5] = args[5].astype(np.float64)
    _quantum_line_factors(*args)
    assert calls


def test_quantum_line_factors_empty_rows_route(monkeypatch):
    """Empty row arrays with scalar kinematics (a zone with no reflection) route."""
    rng = np.random.default_rng(904)
    args = list(_recoil_args(rng, 0))

    def run():
        return _quantum_line_factors(*args)

    numba_result, rust_result = _assert_routing(
        monkeypatch, run, "spectrum_host_quantum_line_factors"
    )
    for got, want in zip(rust_result, numba_result, strict=True):
        assert got.shape == want.shape == (0,)


def test_quantum_line_factors_broadcast_rows_route(monkeypatch):
    """A length-1 row NumPy broadcasts against longer rows routes, bit-identically."""
    rng = np.random.default_rng(905)
    args = list(_recoil_args(rng, 8))
    args[2] = args[2][:1]

    def run():
        return _quantum_line_factors(*args)

    _assert_bit_identical(monkeypatch, run, "spectrum_host_quantum_line_factors")


def _kernel(rng, g=5, tn=4, th=3, x=24):
    return LatticeShareKernel(
        np.geomspace(0.5, 8.0, g),
        np.geomspace(5.0, 100.0, tn),
        np.linspace(5.0, 170.0, th),
        np.geomspace(1.0e-3, 10.0, x + 1),
        rng.uniform(0.0, 2.0, (g, tn, th, x)),
        4000,
        48,
    )


def test_kernel_at_T_routing(monkeypatch):
    rng = np.random.default_rng(904)
    kernel = _kernel(rng)
    _assert_bit_identical(
        monkeypatch,
        lambda: (_kernel_at_T(kernel, 42.0),),
        "spectrum_host_kernel_at_T",
    )
    # A rows subset routes too, and out-of-range T keeps `None` without a call.
    calls = []
    _spy(monkeypatch, "spectrum_host_kernel_at_T", calls)
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rows = np.array([0, 2, 4], dtype=np.int64)
    got = _kernel_at_T(kernel, 42.0, rows)
    assert calls and got.shape == (3, kernel.theta_deg.size, kernel.x_edges.size - 1)
    assert _kernel_at_T(kernel, 200.0) is None
    assert len(calls) == 1


def test_share_profiles_routing(monkeypatch):
    rng = np.random.default_rng(905)
    kernel = _kernel(rng)
    g = np.geomspace(0.6, 7.5, 5)
    k = np.geomspace(10.0, 90000.0, 17)
    used = np.array([True, True, False, True, True])

    def run():
        rows, dens = _share_profiles(kernel, g, 42.0, k, used)
        return rows, dens

    _assert_bit_identical(monkeypatch, run, "spectrum_host_share_profiles")


def test_mean_transmission_routing(monkeypatch):
    rng = np.random.default_rng(906)
    a = rng.uniform(-5.0, 5.0, 128)
    b = a + rng.uniform(-1.0, 1.0, 128) * 10.0 ** rng.uniform(-8.0, 2.0, 128)
    _assert_bit_identical(
        monkeypatch, lambda: (mean_transmission(a, b),), "spectrum_host_mean_transmission"
    )


def test_piece_mean_transmission_routing(monkeypatch):
    rng = np.random.default_rng(907)
    n, p, k, m = 9, 3, 2, 4
    fraction = rng.uniform(0.0, 1.0, (n, p))
    path_start = rng.uniform(0.0, 50.0, (n, p, k))
    path_end = path_start + rng.uniform(-20.0, 20.0, (n, p, k))
    mu = rng.uniform(0.0, 0.5, (n, m, k))
    _assert_bit_identical(
        monkeypatch,
        lambda: (piece_mean_transmission(fraction, path_start, path_end, mu),),
        "spectrum_host_piece_mean_transmission",
    )


def test_mean_transmission_signed_zero_gate(monkeypatch):
    """With ``numpy_signed_zero`` forced unreproducible, the reference runs under ``rust``."""
    import pyrite._util.kernel_backend as kernel_backend_module

    rng = np.random.default_rng(908)
    a = rng.uniform(-5.0, 5.0, 64)
    b = a + rng.uniform(-1.0, 1.0, 64)
    a[0], b[0] = -0.0, 0.0  # the signed-zero tie
    calls = []
    _spy(monkeypatch, "spectrum_host_mean_transmission", calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = mean_transmission(a, b)
    assert not calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    monkeypatch.setattr(kernel_backend_module, "native_rounding_verified", lambda *sites: False)
    rust_result = mean_transmission(a, b)
    assert not calls  # the twin was not taken: the site is unreproducible
    assert_same_bits(rust_result, numba_result)
    # With the gate passing again, the twin routes.
    monkeypatch.setattr(
        kernel_backend_module,
        "native_rounding_verified",
        lambda *sites: "numpy_signed_zero" in sites,
    )
    mean_transmission(a, b)
    assert len(calls) == 1
    assert calls[0][1].get("threads") == get_num_threads()
