"""The batched CXR block kinematics and slope guard under ``rust`` are bit-exact.

``_block_prologue.block_kinematics`` (``block_n_dot_g`` then ``_cxr_kin_core``)
and the slope and guard of ``block_slope_keep`` route to
``spectrum_host_block_kinematics`` and ``spectrum_host_slope_allowed``.

Validation: line-recoil-in-medium-root
"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.cxr import _block_prologue, _native_line
from pyrite.montecarlo.spectrum.cxr._kernels import _cxr_kin_core
from pyrite.montecarlo.spectrum.cxr._recoil import _recoil_line_allowed, _recoil_slope_factor

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused twins serve the float64 NumPy backend only",
)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _block(nb=37, n_g=53, seed=862):
    """Production layouts: (nb, 1) rows, (1, N_g) reflections, (nb, N_g) blocks."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(nb, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    g = rng.normal(scale=3.0, size=(n_g, 3))
    bt = SimpleNamespace(
        gx=g[:, 0][None, :],
        gy=g[:, 1][None, :],
        gz=g[:, 2][None, :],
        g2=(g * g).sum(axis=1)[None, :],
        n_dot_g=rng.normal(size=n_g)[None, :],
    )
    denom = rng.uniform(1e-6, 1e-3, (nb, n_g))
    denom[0, :3] = (0.0, -1e-5, np.nan)
    delta = rng.uniform(0.0, 1e-5, (nb, n_g))
    delta[1, 0] = np.inf
    r_num = rng.uniform(0.0, 1e-9, (nb, n_g))
    r_den = rng.uniform(0.0, 1e-9, (nb, n_g))
    grad = rng.normal(size=(nb, 3))
    return (
        bt,
        grad,
        delta,
        (v[:, 0][:, None], v[:, 1][:, None], v[:, 2][:, None]),
        denom,
        r_num,
        r_den,
    )


def _reference(bt, grad, delta, v, denom, r_num, r_den):
    n_dot_g = _block_prologue.block_n_dot_g(bt, grad, delta)
    return _cxr_kin_core(*v, bt.gx, bt.gy, bt.gz, denom, bt.g2, n_dot_g, r_num, r_den)


@pytest.mark.parametrize("threads", [1, 2, 7])
def test_block_kinematics_is_bit_identical(monkeypatch, threads):
    bt, grad, delta, v, denom, r_num, r_den = _block()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _reference(bt, grad, delta, v, denom, r_num, r_den)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_native_line, "get_num_threads", lambda: threads)
    got = _block_prologue.block_kinematics(bt, grad, delta, *v, denom, r_num, r_den)
    assert len(got) == len(want) == 6
    for a, b in zip(got, want, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_block_kinematics_scalar_recoil_terms(monkeypatch):
    bt, grad, delta, v, denom, _, _ = _block(nb=5, n_g=7)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _reference(bt, grad, delta, v, denom, 0.0, 0.0)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    got = _block_prologue.block_kinematics(bt, grad, delta, *v, denom, 0.0, 0.0)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("n_g", list(range(1, 12)))
def test_block_kinematics_parity_row_tails(monkeypatch, n_g):
    """Every lane-group tail (row lengths 1 to 11 columns) is bit-identical
    across backends at 1 and 4 threads, with a zero denominator and an
    infinite delta in the mix."""
    rng = np.random.default_rng(940 + n_g)
    nb = 4
    v = rng.normal(size=(nb, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    g = rng.normal(scale=3.0, size=(n_g, 3))
    grad = rng.normal(size=(nb, 3))
    bt = SimpleNamespace(
        gx=g[:, 0][None, :],
        gy=g[:, 1][None, :],
        gz=g[:, 2][None, :],
        g2=(g * g).sum(axis=1)[None, :],
        n_dot_g=rng.normal(size=n_g)[None, :],
    )
    denom = rng.uniform(1e-6, 1e-3, (nb, n_g))
    denom[0, 0] = 0.0  # zero denominator of omega_res
    delta = rng.uniform(0.0, 1e-5, (nb, n_g))
    if n_g > 1:
        delta[1, 1] = np.inf
    r_num = rng.uniform(0.0, 1e-9, (nb, n_g))
    r_den = rng.uniform(0.0, 1e-9, (nb, n_g))
    vcols = (v[:, 0][:, None], v[:, 1][:, None], v[:, 2][:, None])
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _reference(bt, grad, delta, vcols, denom, r_num, r_den)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    for threads in (1, 4):
        monkeypatch.setattr(_native_line, "get_num_threads", lambda threads=threads: threads)
        got = _block_prologue.block_kinematics(bt, grad, delta, *vcols, denom, r_num, r_den)
        assert len(got) == len(want) == 6
        for a, b in zip(got, want, strict=True):
            assert a.shape == b.shape and a.dtype == b.dtype
            np.testing.assert_array_equal(_bits(a), _bits(b))


@pytest.mark.parametrize("threads", [1, 3])
def test_slope_keep_is_bit_identical(monkeypatch, threads):
    rng = np.random.default_rng(530)
    nb, n_g = 29, 41
    denom = rng.uniform(-1e-5, 1e-3, (nb, n_g))
    denom[0, 0] = np.nan
    omega = rng.uniform(1e2, 1e6, (nb, n_g))
    inv_e = rng.uniform(0.0, 2e-6, (nb, 1))
    inv_e[2] = 0.0
    gamma = rng.uniform(1.0, 60.0, (nb, 1))
    keep = rng.random((nb, n_g)) < 0.8
    want_slope = denom * _recoil_slope_factor(omega, inv_e)
    want_keep = keep & _recoil_line_allowed(denom, omega, inv_e, gamma)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_native_line, "get_num_threads", lambda: threads)
    slope, got_keep = _block_prologue.block_slope_keep(denom, omega, inv_e, gamma, keep)
    np.testing.assert_array_equal(_bits(slope), _bits(want_slope))
    assert got_keep.dtype == want_keep.dtype and np.array_equal(got_keep, want_keep)


def test_numba_and_non_spanning_shapes_keep_the_reference(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the native twin must not run here")

    monkeypatch.setattr(_native, "spectrum_host_block_kinematics", refuse)
    monkeypatch.setattr(_native, "spectrum_host_slope_allowed", refuse)
    bt, grad, delta, v, denom, r_num, r_den = _block(nb=4, n_g=6)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    _block_prologue.block_kinematics(bt, grad, delta, *v, denom, r_num, r_den)
    _block_prologue.block_slope_keep(denom, denom, 1e-7, 2.0, denom > 0)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    # v.g spans only (4, 1) when every g component is a scalar: the reference's
    # v_dot_g would not have the grid's shape, so the twin stands down.
    scalar_g = SimpleNamespace(gx=1.0, gy=2.0, gz=3.0, g2=bt.g2, n_dot_g=bt.n_dot_g)
    _block_prologue.block_kinematics(scalar_g, grad, delta, *v, denom, r_num, r_den)
    # gamma alone widening the grid: the reference slope keeps its own shape.
    _block_prologue.block_slope_keep(np.ones(4), np.ones(4), 1e-7, np.full((3, 1), 2.0), True)


def _escape_case(nb=31, n_g=47, n_pieces=3, seed=694):
    rng = np.random.default_rng(seed)
    n_seg = nb + 5
    path_start = rng.uniform(0.0, 50.0, (n_seg, n_pieces, 1))
    st = SimpleNamespace(
        escape_pieces=(
            rng.dirichlet(np.ones(n_pieces), n_seg),
            path_start,
            path_start + rng.uniform(0.0, 30.0, (n_seg, n_pieces, 1)),
        ),
        piece_fraction=rng.uniform(0.2, 1.0, n_seg),
    )
    omega = rng.uniform(1e3, 3e4, (nb, n_g))
    omega[0, 0] = np.nan
    blk = SimpleNamespace(
        sb=np.sort(rng.choice(n_seg, nb, replace=False)),
        mu=rng.uniform(1e-6, 1e-3, (nb, n_g)),
        E_res=omega * 1.97,
        slope=rng.uniform(-1e-6, 1e-3, (nb, n_g)),
        t_L=rng.uniform(1.0, 50.0, (nb, 1)),
        keep=rng.random((nb, n_g)) < 0.9,
        omega_res=omega,
    )
    A2 = rng.uniform(0.0, 1e-3, (nb, n_g))
    A2[1, 2] = np.inf
    A2[2, 3] = 0.0
    WM = rng.uniform(0.0, 1.0, (1, n_g))
    return st, blk, A2, WM


@pytest.mark.parametrize("threads", [1, 4])
def test_escape_weights_are_bit_identical(monkeypatch, threads):
    from pyrite.montecarlo.spectrum.cxr import _batched

    st, blk, A2, WM = _escape_case()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _batched._escape_weights(st, blk, A2, WM)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_native_line, "get_num_threads", lambda: threads)
    spy = Mock(wraps=_native.spectrum_host_escape_weights)
    monkeypatch.setattr(_native, "spectrum_host_escape_weights", spy)
    got = _batched._escape_weights(st, blk, A2, WM)
    spy.assert_called_once()
    assert len(got) == len(want) == 5
    for a, b in zip(got[:4], want[:4], strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_array_equal(_bits(a), _bits(b))
    assert got[4].dtype == want[4].dtype and np.array_equal(got[4], want[4])


def test_recoil_pair_tail_is_bit_identical(monkeypatch):
    bt, _grad, _delta, v, _denom, _r_num, _r_den = _block(nb=23, n_g=29, seed=19)
    rng = np.random.default_rng(19)
    st = SimpleNamespace(denom_all=rng.uniform(1e-6, 1e-3, 40))
    sb = np.sort(rng.choice(40, 23, replace=False))
    gamma = rng.uniform(1.5, 60.0, (23, 1))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _block_prologue.block_recoil_pair(st, bt, sb, *v, gamma)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    spy = Mock(wraps=_native.spectrum_host_recoil_pair_tail)
    monkeypatch.setattr(_native, "spectrum_host_recoil_pair_tail", spy)
    got = _block_prologue.block_recoil_pair(st, bt, sb, *v, gamma)
    spy.assert_called_once()
    assert len(got) == len(want) == 5
    for a, b in zip(got, want, strict=True):
        assert np.shape(a) == np.shape(b)
        np.testing.assert_array_equal(_bits(a), _bits(b))


def test_tail_twins_stand_down_under_numba(monkeypatch):
    from pyrite.montecarlo.spectrum.cxr import _batched

    def refuse(*args, **kwargs):
        raise AssertionError("the native twin must not run here")

    monkeypatch.setattr(_native, "spectrum_host_escape_weights", refuse)
    monkeypatch.setattr(_native, "spectrum_host_recoil_pair_tail", refuse)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    st, blk, A2, WM = _escape_case(nb=4, n_g=5)
    _batched._escape_weights(st, blk, A2, WM)
    bt, _grad, _delta, v, _denom, _r_num, _r_den = _block(nb=4, n_g=6)
    st2 = SimpleNamespace(denom_all=np.full(8, 1e-4))
    _block_prologue.block_recoil_pair(st2, bt, np.arange(4), *v, np.full((4, 1), 3.0))
