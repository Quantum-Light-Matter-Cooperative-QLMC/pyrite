"""Same-machine bit parity for the NumPy host routines of the spectrum scorers.

Compares every ported Rust host routine of ``pyrite._native``
(``spectrum_host_*``) with its NumPy reference in
``montecarlo/spectrum/cxr/_recoil.py``, ``brem_lattice_share.py`` and
``segment_escape.py`` bit for bit on fixed-seed random and adversarial
inputs: the ``hbar -> 0`` hook value and near-pole denominators of the recoil
factors, zero masses, ``d`` around the ``1e-4`` series switch and signed
zeros of the escape mean, thick absorbing optical depths, kernel ``T`` at
both ends of its node range, zero-mass kernel rows, ``|g|`` at the kernel's
range ends, and the realistic shapes the callers build.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.brem_lattice_share import (
    LatticeShareKernel,
    _kernel_at_T,
    _share_profiles,
)
from pyrite.montecarlo.spectrum.cxr._recoil import _line_recoil_terms, _quantum_line_factors
from pyrite.montecarlo.spectrum.segment_escape import mean_transmission, piece_mean_transmission
from tests.helpers.native_parity import assert_same_bits

#: Thread counts the parallel Rust kernels are checked at: 1 (inline, no
#: pool), 2 and 7 (an odd count catches chunk-boundary errors).
THREAD_COUNTS = (1, 2, 7)

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the host routines score the float64 NumPy backend only",
)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")


def _neighbors(nodes):
    """Each node and its immediate float64 neighbors."""
    nodes = np.asarray(nodes, dtype=np.float64)
    return np.concatenate((np.nextafter(nodes, -np.inf), nodes, np.nextafter(nodes, np.inf)))


def _recoil_inputs(rng, n):
    """Random line kinematics, plus the hook value and near-pole rows."""
    args = (
        0.0038620751509868307,  # hbar c / m c^2 [Angstrom]
        1.0586,  # gamma of a 30 keV electron
        rng.uniform(-2.0, 2.0, n),  # v.g
        rng.uniform(-2.0, 2.0, n),  # k.v
        rng.uniform(-2.0, 2.0, n),  # k.g
        rng.uniform(0.0, 20.0, n),  # g^2 (zero masses included below)
        rng.uniform(0.0, 5.0, n),  # k^2
        rng.uniform(-1.0, 1.0, n),  # v.e
        rng.uniform(-1.0, 1.0, n),  # g.e
        rng.uniform(-1.0, 1.0, n),  # k.e
    )
    if n >= 8:
        args[5][0] = 0.0  # zero mass: g2 = 0
        args[2][1] = args[5][1] / (2.0 * args[1])  # n_1 near its pole
        args[4][2] = -args[5][2] / (2.0 * args[0])  # n_2 near its pole
        args[3][3] = -0.0
        args[6][4] = -0.0
    return args


def test_quantum_line_factors_parity():
    rng = np.random.default_rng(801)
    for n in (1, 8, 257):
        args = _recoil_inputs(rng, n)
        ref_pxr, ref_f = _quantum_line_factors(*args)
        for threads in THREAD_COUNTS:
            pxr, f = _native.spectrum_host_quantum_line_factors(*args, threads=threads)
            assert_same_bits(pxr, ref_pxr)
            assert_same_bits(f, ref_f)
    # All-scalar call (the per-line scalar form of `cxr/_line_amplitude.py`).
    args = (0.0038620751509868307, 1.0586, 0.4, 0.1, -0.2, 2.5, 0.09, 0.3, -0.1, 0.0)
    ref_pxr, ref_f = _quantum_line_factors(*args)
    pxr, f = _native.spectrum_host_quantum_line_factors(*args, threads=2)
    assert_same_bits(np.atleast_1d(pxr), np.atleast_1d(ref_pxr))
    assert_same_bits(np.atleast_1d(f), np.atleast_1d(ref_f))
    # The hbar -> 0 hook value as `h`.
    args = (0.0, 1.0, 0.4, 0.1, -0.2, 2.5, 0.09, 0.3, -0.1, 0.0)
    ref_pxr, ref_f = _quantum_line_factors(*args)
    pxr, f = _native.spectrum_host_quantum_line_factors(*args, threads=1)
    assert_same_bits(np.atleast_1d(pxr), np.atleast_1d(ref_pxr))
    assert_same_bits(np.atleast_1d(f), np.atleast_1d(ref_f))


def test_line_recoil_terms_parity():
    rng = np.random.default_rng(802)
    for n in (1, 8, 257):
        gamma = 1.0586
        g2 = rng.uniform(0.0, 20.0, n)
        n_dot_g = rng.uniform(-3.0, 3.0, n)
        if n >= 2:
            g2[0] = 0.0
            n_dot_g[1] = -0.0
        ref = _line_recoil_terms(gamma, g2, n_dot_g)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_host_line_recoil_terms(gamma, g2, n_dot_g, threads=threads)
            assert_same_bits(got[0], ref[0])
            assert_same_bits(got[1], ref[1])
            assert_same_bits(got[2], np.broadcast_to(ref[2], (n,)))


def test_mean_transmission_parity():
    rng = np.random.default_rng(803)
    n = 4001
    a = rng.uniform(-5.0, 5.0, n)
    b = a + rng.uniform(-1.0, 1.0, n) * 10.0 ** rng.uniform(-8.0, 2.0, n)
    # Adversarial: the 1e-4 series switch (and its neighbors), signed-zero
    # ties of `minimum`, zero difference, and thick absorbing segments.
    a[:8] = [0.0, -0.0, 1.0, -1.0, 700.0, -700.0, 3.0, 0.25]
    b[:8] = [0.0, 0.0, 1.0 + 1.0e-4, -1.0 + 9.9999999e-5, 701.0, 1.0e-5, 3.0, -0.0]
    b[8] = a[8] + np.nextafter(1.0e-4, np.inf)
    b[9] = a[9] + np.nextafter(1.0e-4, -np.inf)
    ref = mean_transmission(a, b)
    for threads in THREAD_COUNTS:
        got = _native.spectrum_host_mean_transmission(a, b, threads=threads)
        assert_same_bits(got, ref)


def test_piece_mean_transmission_parity():
    rng = np.random.default_rng(804)
    for n, p, k, m in ((1, 1, 1, 1), (11, 3, 2, 4), (37, 5, 3, 2)):
        fraction = rng.uniform(0.0, 1.0, (n, p))
        path_start = rng.uniform(0.0, 50.0, (n, p, k))
        path_end = path_start + rng.uniform(-20.0, 20.0, (n, p, k))
        mu = rng.uniform(0.0, 0.5, (n, m, k))
        if n >= 2 and p >= 2:
            fraction[0, 1] = 0.0  # a padding slot
            path_start[1, 0, :] = -0.0
            path_end[1, 0, :] = 0.0
        ref = piece_mean_transmission(fraction, path_start, path_end, mu)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_host_piece_mean_transmission(
                fraction, path_start, path_end, mu, threads=threads
            )
            assert got.shape == ref.shape
            assert_same_bits(got, ref)


def _kernel(rng, g=6, tn=5, th=4, x=40):
    """A synthetic kernel grid with zero-mass rows at the branch edges."""
    mass = rng.uniform(0.0, 2.0, (g, tn, th, x))
    mass[0, 0, 0, :] = 0.0
    mass[1, 2, :, :] = 0.0
    mass[2, :, 1, :] = 0.0
    return LatticeShareKernel(
        np.geomspace(0.5, 8.0, g),
        np.geomspace(5.0, 100.0, tn),
        np.linspace(5.0, 170.0, th),
        np.geomspace(1.0e-3, 10.0, x + 1),
        mass,
        4000,
        48,
    )


def test_kernel_at_T_parity():
    rng = np.random.default_rng(805)
    kernel = _kernel(rng)
    # T at both ends of the node range, just inside them, and between nodes.
    for t in (5.0, 100.0, 5.0000001, 99.999999, 23.7):
        ref = _kernel_at_T(kernel, t)
        for threads in THREAD_COUNTS:
            got = _native.spectrum_host_kernel_at_T(
                kernel.mass, kernel.T_keV, None, t, threads=threads
            )
            assert got.shape == ref.shape
            assert_same_bits(got, ref)
        rows = np.array([0, 2, 5], dtype=np.int64)
        ref = _kernel_at_T(kernel, t, rows)
        got = _native.spectrum_host_kernel_at_T(kernel.mass, kernel.T_keV, rows, t, threads=7)
        assert_same_bits(got, ref)
    # Out of range keeps `None` on the reference side.
    assert _kernel_at_T(kernel, 4.0) is None
    assert _kernel_at_T(kernel, 101.0) is None


def test_share_profiles_parity():
    rng = np.random.default_rng(806)
    kernel = _kernel(rng)
    used = np.array([True, False, True, True, False, True])
    for t in (5.0, 100.0, 42.0):
        # |g| at and beyond the kernel's range ends, k over the band.
        g = np.array([0.5, 8.0, 0.4, 8.5, 2.0, 4.0])
        k = np.geomspace(10.0, 90000.0, 25)
        for mask in (None, used):
            ref = _share_profiles(kernel, g, t, k, mask)
            for threads in THREAD_COUNTS:
                got = _native.spectrum_host_share_profiles(
                    kernel.g_invang,
                    g,
                    kernel.T_keV,
                    kernel.mass,
                    kernel.theta_deg,
                    kernel.x_edges,
                    t,
                    k,
                    mask,
                    threads=threads,
                )
                assert got is not None
                assert_same_bits(got[0], ref[0])
                assert got[1].shape == ref[1].shape
                assert_same_bits(got[1], ref[1])
    # No |g| in range: `None` from both sides.
    g_out = np.array([0.1, 20.0])
    assert _share_profiles(kernel, g_out, 42.0, np.array([100.0])) is None
    assert (
        _native.spectrum_host_share_profiles(
            kernel.g_invang,
            g_out,
            kernel.T_keV,
            kernel.mass,
            kernel.theta_deg,
            kernel.x_edges,
            42.0,
            np.array([100.0]),
            None,
        )
        is None
    )
