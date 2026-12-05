"""Bit parity of the fused incoherent CXR block against the native chain."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo import mc_cxr_spectrum
from pyrite.montecarlo.spectrum.cxr import (
    SpectrumRequest,
    _batched,
    _line_reduce,
    _native_line,
    _prepare_spectrum,
    _recoil,
)
from tests.montecarlo.spectrum.test_layered_batched_route import (
    GROOVE,
    GROOVE_N_HAT,
    HKLS,
    LAYERS,
    TILTED_N_HAT,
    _segments,
)

BACKEND = "PYRITE_KERNEL_BACKEND"
pytestmark = pytest.mark.skipif(
    xp is not np or np.dtype(REAL) != np.float64,
    reason="the fused block serves the float64 NumPy backend",
)


def _case(geometry):
    return dict(
        segments=_segments(),
        E_grid_eV=np.linspace(300.0, 12000.0, 240),
        crystal="mos2",
        hkl_list=HKLS,
        B_ang2=0.8,
        n_hat=GROOVE_N_HAT if geometry == "grooved" else TILTED_N_HAT,
        layers=LAYERS if geometry == "layered" else None,
        groove=GROOVE if geometry == "grooved" else None,
        mosaic_fwhm_rad=2e-3,
        mosaic_nodes=3,
    )


def _block(geometry="slab"):
    st = _prepare_spectrum(SpectrumRequest(**_case(geometry)))
    bt = _batched._batched_tables(st)
    # Verify the flat index is relative to a nonzero block start.
    return st, bt, slice(2, bt.n_seg - 1)


def _chain(st, bt, sb):
    blk = _batched._batched_block(st, bt, sb)
    a2, _, _ = _batched._line_amplitudes(st, bt, blk, False)
    return _line_reduce.escape_survivors(st, blk, a2, bt.WM, bt.escape_mu)


def _assert_float_bits(got, want):
    assert got.shape == want.shape and got.dtype == want.dtype == np.float64
    # Survivors here have finite output, so there are no competing NaN sources
    # whose sign or payload would need canonicalization.
    assert np.isfinite(want).all()
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


@pytest.mark.parametrize("geometry", ["slab", "layered", "grooved"])
def test_incoherent_block_survivors_match_native_chain(monkeypatch, geometry):
    monkeypatch.setenv(BACKEND, "rust")
    st, bt, sb = _block(geometry)
    want = _chain(st, bt, sb)
    assert want[0].size
    for threads in (1, 4, 11):
        monkeypatch.setattr(_native_line, "get_num_threads", lambda threads=threads: threads)
        got = _native_line.incoherent_block(st, bt, sb)
        assert got is not None
        assert got[0].dtype == want[0].dtype == np.intp
        np.testing.assert_array_equal(got[0], want[0])
        for actual, expected in zip(got[1:], want[1:], strict=True):
            _assert_float_bits(actual, expected)


@pytest.mark.parametrize("geometry", ["slab", "layered"])
def test_spectrum_with_and_without_fused_block(monkeypatch, geometry):
    monkeypatch.setenv(BACKEND, "rust")
    native = Mock(wraps=_native.spectrum_host_incoherent_block)
    chain = Mock(wraps=_batched._batched_block)
    monkeypatch.setattr(_native, "spectrum_host_incoherent_block", native)
    monkeypatch.setattr(_batched, "_batched_block", chain)
    case = _case(geometry)
    got = mc_cxr_spectrum(**case)
    native.assert_called()
    chain.assert_not_called()
    monkeypatch.setattr(_native_line, "incoherent_block", lambda *args: None)
    want = mc_cxr_spectrum(**case)
    chain.assert_called()
    assert np.any(want > 0)
    _assert_float_bits(got, want)


def test_incoherent_block_stands_down(monkeypatch):
    monkeypatch.setenv(BACKEND, "rust")
    st, bt, sb = _block()
    native = Mock(side_effect=AssertionError("fused dispatch should stand down"))
    monkeypatch.setattr(_native, "spectrum_host_incoherent_block", native)

    with monkeypatch.context() as m:
        m.setenv(BACKEND, "numba")
        assert _native_line.incoherent_block(st, bt, sb) is None
    with np.errstate(over="raise"):
        assert _native_line.incoherent_block(st, bt, sb) is None
    assert _native_line.incoherent_block(st, bt, sb, cxr_batch=object()) is None

    for overrides in ({"components": True}, {"coherent": True}, {"truncation_audit": {}}):
        with monkeypatch.context() as m:
            m.setattr(st, "request", replace(st.request, **overrides))
            assert _native_line.incoherent_block(st, bt, sb) is None

    for target, name, value in (
        (_native_line, "xp", SimpleNamespace(__name__="cupy")),
        (_native_line, "REAL", np.float32),
        (_native_line, "native_rounding_verified", lambda *args: False),
        (_recoil, "_RECOIL_HBARC_EV_ANG", 0.0),
        (st, "v_all", st.v_all.astype(np.float32)),
        (st, "escape_gradient", st.escape_gradient[:, :2]),
        (bt, "CHI_RE", np.asfortranarray(bt.CHI_RE)),
        (bt, "ROW_TABLE", np.full(bt.N_g, -1, dtype=np.int32)),
        (bt, "escape_mu", (lambda e: e,)),
    ):
        with monkeypatch.context() as m:
            m.setattr(target, name, value)
            assert _native_line.incoherent_block(st, bt, sb) is None
    native.assert_not_called()


def test_fused_empty_block_skips_reduction(monkeypatch):
    monkeypatch.setenv(BACKEND, "rust")
    st, bt, sb = _block()
    monkeypatch.setattr(st, "cxr_electron", np.zeros_like(st.cxr_electron))
    reduce = Mock(side_effect=AssertionError("empty block should skip reduction"))
    monkeypatch.setattr(_line_reduce, "reduce_lines", reduce)
    got = _native_line.incoherent_block(st, bt, sb)
    assert got is not None and all(a.size == 0 for a in got)
    assert _native_line.accumulate_incoherent_block(st, bt, sb, None)
    reduce.assert_not_called()
