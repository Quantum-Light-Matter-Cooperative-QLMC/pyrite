"""Borrowed-input contracts of the GIL-held elementwise bindings.

The bindings changed to borrow C-contiguous float64 inputs and run while
holding the GIL (`spectrum_host_quantum_line_factors`,
`spectrum_host_line_recoil_terms`, `spectrum_host_polarization_terms`,
`spectrum_host_mean_transmission`, `spectrum_line_bracket`,
`spectrum_interp_index`, `spectrum_line_gather`, `spectrum_interp_gather1d`)
must keep bit parity with the NumPy references for every input layout --
C-contiguous, Fortran order, strided views and zero-stride broadcast views
where the binding accepts them -- must never modify an input array, and must
be bit-identical between ``threads=1`` and ``threads=4``. The line-interp
bindings require C-contiguous pair arrays, so their non-contiguous layouts
must raise a `ValueError` naming the argument instead.
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.cxr import _batched
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _interp_gather1d,
    _interp_gather_cxr_tables,
    _interp_index,
    _log_interp_fraction,
)
from pyrite.montecarlo.spectrum.cxr._recoil import _line_recoil_terms, _quantum_line_factors
from pyrite.montecarlo.spectrum.segment_escape import mean_transmission
from tests.helpers.native_parity import assert_same_bits

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the host routines score the float64 NumPy backend only",
)


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")


def _layouts(arr):
    """The same values as C-contiguous, Fortran-order, strided and broadcast."""
    return {
        "c-contiguous": np.ascontiguousarray(arr),
        "fortran-order": np.asfortranarray(arr),
        "strided-view": np.repeat(arr, 2, axis=-1)[..., ::2],
        "zero-stride": np.broadcast_to(arr[:1], arr.shape),
    }


def _assert_unmodified(args, snapshots):
    for arg, snap in zip(args, snapshots, strict=True):
        if isinstance(arg, np.ndarray):
            assert np.array_equal(arg, snap) and arg.dtype == snap.dtype


def _snapshot(args):
    return [a.copy() if isinstance(a, np.ndarray) else a for a in args]


# ---- the broadcast-capable host bindings accept every layout ----------------


def test_quantum_line_factors_layouts_bit_parity_and_immutability():
    rng = np.random.default_rng(901)
    n = 257
    base = (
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
    for layout, g2 in _layouts(base[5]).items():
        args = list(base)
        args[5] = g2
        ref = _quantum_line_factors(*args)  # the reference reads any strides
        snap = _snapshot(args)
        got1 = _native.spectrum_host_quantum_line_factors(*args, threads=1)
        got4 = _native.spectrum_host_quantum_line_factors(*args, threads=4)
        assert_same_bits(got1[0], ref[0])
        assert_same_bits(got1[1], ref[1])
        assert_same_bits(got4[0], got1[0])
        assert_same_bits(got4[1], got1[1])
        _assert_unmodified(args, snap)
        assert layout  # the loop really ran over every layout


def test_line_recoil_terms_layouts_bit_parity_and_immutability():
    rng = np.random.default_rng(902)
    n = 257
    gamma = 1.0586
    g2 = rng.uniform(0.0, 20.0, n)
    n_dot_g = rng.uniform(-3.0, 3.0, n)
    for layout, g2v in _layouts(g2).items():
        args = (gamma, g2v, n_dot_g)
        ref = _line_recoil_terms(*args)  # the reference reads any strides
        snap = _snapshot(args)
        got1 = _native.spectrum_host_line_recoil_terms(*args, threads=1)
        got4 = _native.spectrum_host_line_recoil_terms(*args, threads=4)
        assert_same_bits(got1[0], ref[0])
        assert_same_bits(got1[1], ref[1])
        assert_same_bits(got1[2], np.broadcast_to(ref[2], (n,)))
        for a, b in zip(got4, got1, strict=True):
            assert_same_bits(a, b)
        _assert_unmodified(args, snap)
        assert layout


def test_polarization_terms_layouts_bit_parity_and_immutability():
    rng = np.random.default_rng(903)
    nb, ng = 5, 11
    vx = rng.uniform(-1.0, 1.0, (nb, ng))
    vy = rng.uniform(-1.0, 1.0, (nb, ng))
    vz = rng.uniform(-1.0, 1.0, (nb, ng))
    ex = rng.uniform(-1.0, 1.0, (1, ng))
    ey = rng.uniform(-1.0, 1.0, (1, ng))
    ez = rng.uniform(-1.0, 1.0, (1, ng))
    g0 = rng.uniform(0.0, 0.5, (nb, 1))
    g1 = rng.uniform(0.0, 0.5, (nb, 1))
    g2 = rng.uniform(0.0, 0.5, (nb, 1))
    omega_res = rng.uniform(0.0, 5.0, (nb, ng))
    delta = rng.uniform(-1.0e-4, 1.0e-4, (nb, ng))
    for layout, vxv in _layouts(vx).items():
        args = (vxv, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta)
        # NumPy reference of `_batched._polarization_terms`'s fallback expressions.
        ref_v = vxv * ex + vy * ey + vz * ez
        ref_k = omega_res * delta * (g0 * ex + g1 * ey + g2 * ez)
        snap = _snapshot(args)
        got1 = _native.spectrum_host_polarization_terms(*args, threads=1)
        got4 = _native.spectrum_host_polarization_terms(*args, threads=4)
        assert_same_bits(got1[0], ref_v)
        assert_same_bits(got1[1], ref_k)
        assert_same_bits(got4[0], got1[0])
        assert_same_bits(got4[1], got1[1])
        _assert_unmodified(args, snap)
        assert layout


def test_mean_transmission_layouts_bit_parity_and_immutability():
    rng = np.random.default_rng(904)
    n = 4001
    a = rng.uniform(-5.0, 5.0, n)
    b = a + rng.uniform(-1.0, 1.0, n) * 10.0 ** rng.uniform(-8.0, 2.0, n)
    ref = mean_transmission(a, b)
    for layout, av in {
        "c-contiguous": a,
        "strided-view": np.repeat(a, 2)[::2],
        "zero-stride": np.broadcast_to(a[:1], (n,)),
    }.items():
        # The binding requires C-contiguous 1-D inputs; the strided and
        # broadcast views must raise a ValueError naming the argument.
        if layout == "c-contiguous":
            args = (av, b)
            snap = _snapshot(args)
            got1 = _native.spectrum_host_mean_transmission(*args, threads=1)
            got4 = _native.spectrum_host_mean_transmission(*args, threads=4)
            assert_same_bits(got1, ref)
            assert_same_bits(got4, got1)
            _assert_unmodified(args, snap)
        else:
            with pytest.raises(ValueError, match="tau_start"):
                _native.spectrum_host_mean_transmission(av, b, threads=1)


# ---- the line-interp bindings: borrowed C-contiguous, ValueError otherwise --


def _grid(rng, n=97):
    grid = np.concatenate(
        (
            np.linspace(1.0e3, 8.0e3, n - 8),
            np.array([8.0e3, 8.0e3 + 1.0e-9, 8.049e3, 8.05e3]),
            np.geomspace(9.0e3, 1.2e5, 4),
        )
    )
    return np.unique(grid)


def test_interp_index_borrowed_bits_immutable_threads_invariant():
    rng = np.random.default_rng(905)
    grid = _grid(rng)
    x = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, (6, 8))
    want = _interp_index(x, grid)
    snap = x.copy()
    got1 = _native.spectrum_interp_index(x, grid, threads=1)
    got4 = _native.spectrum_interp_index(x, grid, threads=4)
    for g, w in zip(got1, want, strict=True):
        if g.dtype == np.float64:
            assert_same_bits(g, w)
        else:
            assert np.array_equal(g, w)
    for a, b in zip(got4, got1, strict=True):
        if a.dtype == np.float64:
            assert_same_bits(a, b)
        else:
            assert np.array_equal(a, b)
    assert np.array_equal(x, snap)
    # Non-C-contiguous pair inputs are rejected with a ValueError naming `x`.
    with pytest.raises(ValueError, match="x"):
        _native.spectrum_interp_index(np.asfortranarray(x), grid, threads=1)
    with pytest.raises(ValueError, match="x"):
        _native.spectrum_interp_index(np.repeat(x, 2, axis=1)[:, ::2], grid, threads=1)


def test_gather1d_borrowed_bits_immutable_threads_invariant():
    rng = np.random.default_rng(906)
    grid = _grid(rng)
    x = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, (6, 8))
    f = rng.normal(1.0e-6, 1.0e-7, grid.size)
    idx, frac, below, above = _interp_index(x, grid)
    want = _interp_gather1d(idx, frac, below, above, f)
    snaps = [a.copy() for a in (idx, frac, below, above, f)]
    got1 = _native.spectrum_interp_gather1d(idx, frac, below, above, f, threads=1)
    got4 = _native.spectrum_interp_gather1d(idx, frac, below, above, f, threads=4)
    assert_same_bits(got1, want)
    assert_same_bits(got4, got1)
    for a, s in zip((idx, frac, below, above, f), snaps, strict=True):
        assert np.array_equal(a, s)
    with pytest.raises(ValueError, match="frac"):
        _native.spectrum_interp_gather1d(idx, np.asfortranarray(frac), below, above, f, threads=1)


def test_line_bracket_borrowed_bits_immutable_threads_invariant():
    rng = np.random.default_rng(907)
    grid = _grid(rng)
    nb, ng = 5, 11
    omega = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, (nb, ng))
    delta = rng.uniform(-1.0e-4, 1.0e-4, (nb, ng))
    grad2 = (rng.uniform(0.0, 0.5, nb) ** 2)[:, None]
    cxr = (rng.random(nb) < 0.7)[:, None]
    lo_keep, hi_keep = grid[0] * 0.9, grid[-1] * 1.1
    want = _batched._line_bracket(omega, delta, grad2, cxr, grid, lo_keep, hi_keep)
    args = (omega, delta, grad2, cxr)
    snaps = [a.copy() for a in args]
    got1 = _native.spectrum_line_bracket(
        omega, delta, grad2, cxr, grid, HBARC_EV_ANG, lo_keep, hi_keep, threads=1
    )
    got4 = _native.spectrum_line_bracket(
        omega, delta, grad2, cxr, grid, HBARC_EV_ANG, lo_keep, hi_keep, threads=4
    )
    for g, w in zip(got1, want, strict=True):
        if g.dtype == np.float64:
            assert_same_bits(g, w)
        else:
            assert np.array_equal(g, w)
    for a, b in zip(got4, got1, strict=True):
        if a.dtype == np.float64:
            assert_same_bits(a, b)
        else:
            assert np.array_equal(a, b)
    for a, s in zip(args, snaps, strict=True):
        assert np.array_equal(a, s)
    with pytest.raises(ValueError, match="omega_res"):
        _native.spectrum_line_bracket(
            np.asfortranarray(omega), delta, grad2, cxr, grid, HBARC_EV_ANG, lo_keep, hi_keep
        )


def test_line_gather_borrowed_bits_immutable_threads_invariant():
    rng = np.random.default_rng(908)
    grid = _grid(rng)
    x = rng.uniform(grid[0] * 0.5, grid[-1] * 1.5, (6, 8))
    idx, frac, below, above = _interp_index(x, grid)
    log_frac = _log_interp_fraction(x, grid, idx)
    n_rows, n_mu = 8, 2
    tables = tuple(rng.normal(0.0, 1.0, (n_rows, grid.size)) for _ in range(4))
    log_mu = rng.normal(-8.0, 2.0, (n_mu, grid.size))
    table_row = rng.integers(0, n_rows, x.shape[-1]).astype(np.int32)
    want = _interp_gather_cxr_tables(idx, frac, log_frac, below, above, *tables, log_mu, table_row)
    args = (idx, frac, log_frac, below, above, *tables, log_mu, table_row)
    snaps = [a.copy() for a in args]
    got1 = _native.spectrum_line_gather(*args, threads=1)
    got4 = _native.spectrum_line_gather(*args, threads=4)
    for g, w in zip(got1, want, strict=True):
        assert_same_bits(g, w)
    for a, b in zip(got4, got1, strict=True):
        assert_same_bits(a, b)
    for a, s in zip(args, snaps, strict=True):
        assert np.array_equal(a, s)
    with pytest.raises(ValueError, match="log_frac"):
        _native.spectrum_line_gather(
            idx,
            frac,
            np.asfortranarray(log_frac),
            below,
            above,
            *tables,
            log_mu,
            table_row,
            threads=1,
        )
