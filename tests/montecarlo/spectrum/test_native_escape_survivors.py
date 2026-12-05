"""``_line_reduce.escape_survivors`` under ``rust`` is the bit-exact compaction of
``_escape_weights`` and the survivor gathers of ``_batched_incoherent_block``.

Validation: segment-escape-average
"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.cxr import _batched, _line_reduce, _native_line

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused twin serves the float64 NumPy backend only",
)


def _case(nb, n_g, n_pieces=3, seed=694):
    """A block the way `_batched_block` hands it on, with NaN, infinite, zero
    and negative weights among the kept pairs."""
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
    omega.flat[0] = np.nan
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
    for k, value in enumerate((np.inf, 0.0, -1e-4, np.nan)):
        A2.flat[(k + 1) % A2.size] = value
    WM = rng.uniform(0.0, 1.0, (1, n_g))
    return st, blk, A2, WM


def _reference(st, blk, A2, WM):
    """`_escape_weights`, then the gathers `_batched_incoherent_block` makes."""
    _t_abs, _pref, a_width, weight, good = _batched._escape_weights(st, blk, A2, WM)
    gm_idx = np.flatnonzero(good.reshape(-1))
    return (
        gm_idx,
        blk.E_res.reshape(-1)[gm_idx],
        a_width.reshape(-1)[gm_idx],
        weight.reshape(-1)[gm_idx],
    )


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("shape", [(31, 47), (1, 1), (40, 997)])
def test_escape_survivors_are_bit_identical(monkeypatch, threads, shape):
    st, blk, A2, WM = _case(*shape)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = _reference(st, blk, A2, WM)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_native_line, "get_num_threads", lambda: threads)
    spy = Mock(wraps=_native.spectrum_host_escape_survivors)
    monkeypatch.setattr(_native, "spectrum_host_escape_survivors", spy)
    got = _line_reduce.escape_survivors(st, blk, A2, WM)
    spy.assert_called_once()
    assert len(got) == 4
    assert got[0].dtype == want[0].dtype == np.intp
    assert np.array_equal(got[0], want[0])
    for a, b in zip(got[1:], want[1:], strict=True):
        assert a.dtype == b.dtype == np.float64 and a.shape == b.shape
        np.testing.assert_array_equal(a.view(np.uint64), b.view(np.uint64))


def test_escape_survivors_stand_down(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the native twin must not run here")

    monkeypatch.setattr(_native, "spectrum_host_escape_survivors", refuse)
    st, blk, A2, WM = _case(4, 6)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert _line_reduce.escape_survivors(st, blk, A2, WM) is None
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    # A strided keep mask, or one of another shape, keeps the reference.
    strided = SimpleNamespace(**{**vars(blk), "keep": np.asfortranarray(blk.keep)})
    assert _line_reduce.escape_survivors(st, strided, A2, WM) is None
    narrow = SimpleNamespace(**{**vars(blk), "keep": blk.keep[:, :1].copy()})
    assert _line_reduce.escape_survivors(st, narrow, A2, WM) is None
