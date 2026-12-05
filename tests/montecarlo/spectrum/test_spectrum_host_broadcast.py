"""N-D broadcasting of the line-factor twins and the CXR polarization twin.

``spectrum_host_quantum_line_factors``, ``spectrum_host_line_recoil_terms``
and ``spectrum_host_polarization_terms`` take, per argument, a Python float,
a NumPy float64 scalar or a float64 ndarray of any shape and strides
(``np.broadcast_to`` zero strides included), broadcast with NumPy's rules,
and return new C-contiguous float64 arrays of the broadcast shape -- all
bit-identical to the NumPy reference of ``cxr/_recoil.py`` and
``cxr/_batched.py::_polarization_terms``. Selector tests spy the dispatch:
the twins run under ``PYRITE_KERNEL_BACKEND=rust`` on the NumPy backend and
not under ``numba`` or with a non-float64 dtype. Shapes covered are the
production patterns of every caller: the ``(nb, N_g)`` batched block with
``(nb, 1)`` columns, ``(1, N_g)`` rows and scalars (``_batched.py``), the
per-reflection 1-D rows (``_per_hkl.py``, ``_line_amplitude.py``,
``_kernels.py``), the 1-D energy rows of ``zone_pxr.py`` and
``brem_lattice_share.py``, plus 0-d, empty, length-1, non-contiguous and
zero-stride inputs, NaN/inf/signed-zero/extreme magnitudes, ``threads=1``
against 4, and NumPy-style ``ValueError`` on incompatible shapes.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from numba import get_num_threads

import pyrite._native as native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.cxr._batched import _polarization_terms
from pyrite.montecarlo.spectrum.cxr._recoil import _line_recoil_terms, _quantum_line_factors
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


def _assert_bit_identical(monkeypatch, run, native_name):
    """``run`` routes to ``native_name`` under ``rust`` and matches bit for bit."""
    calls = []
    _spy(monkeypatch, native_name, calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = run()
    assert not calls, f"{native_name} was called under the default backend"
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = run()
    assert calls, f"{native_name} was not called under rust"
    for _args, kwargs in calls:
        assert kwargs.get("threads") == get_num_threads(), (native_name, kwargs)
    for got, want in zip(rust_result, numba_result, strict=True):
        assert got.shape == want.shape
        assert got.dtype == np.float64
        assert got.flags.c_contiguous
        assert_same_bits(got, want)
    return numba_result, rust_result


def _recoil_args_2d(rng, nb, ng):
    """The `_batched.py` block pattern: columns, rows, full grid and scalars."""

    def col():
        return rng.uniform(-2.0, 2.0, (nb, 1))

    def row():
        return rng.uniform(-1.0, 1.0, (1, ng))

    def full(lo, hi):
        return rng.uniform(lo, hi, (nb, ng))

    return (
        0.0038620751509868307,  # h
        col(),  # gamma
        col(),  # vdg
        col(),  # k_dot_v
        col(),  # k_dot_g
        full(0.0, 20.0),  # g2
        full(0.0, 5.0),  # k2
        full(-1.0, 1.0),  # v_dot_e
        row(),  # g_dot_e
        full(-1.0, 1.0),  # k_dot_e
    )


def _recoil_args_1d(rng, n):
    """The `_per_hkl.py` / `zone_pxr.py` / `brem_lattice_share.py` row pattern."""
    return (0.0038620751509868307, 1.0586) + tuple(rng.uniform(-2.0, 2.0, n) for _ in range(8))


def _pol_block(rng, nb, ng):
    """``(st, blk, ex, ey, ez)`` at the `_batched._polarization_terms` shapes."""
    st = SimpleNamespace(escape_gradient=rng.normal(size=(1, nb, 3)))
    blk = SimpleNamespace(
        sb=0,
        vx=rng.uniform(-1.0, 1.0, (nb, 1)),
        vy=rng.uniform(-1.0, 1.0, (nb, 1)),
        vz=rng.uniform(-1.0, 1.0, (nb, 1)),
        omega_res=rng.uniform(0.0, 5.0, (nb, ng)),
        delta=rng.uniform(-0.1, 0.1, (nb, ng)),
    )
    ex, ey, ez = (rng.uniform(-1.0, 1.0, (1, ng)) for _ in range(3))
    return st, blk, ex, ey, ez


# ---- production shape patterns -------------------------------------------------


def test_quantum_line_factors_batched_block_pattern(monkeypatch):
    """`_batched.py`: (nb, N_g) grid, (nb, 1) columns, (1, N_g) row, scalar h."""
    rng = np.random.default_rng(811)
    args = _recoil_args_2d(rng, nb=6, ng=13)

    def run():
        return _quantum_line_factors(*args)

    numba_result, rust_result = _assert_bit_identical(
        monkeypatch, run, "spectrum_host_quantum_line_factors"
    )
    for got in rust_result:
        assert got.shape == (6, 13)


def test_quantum_line_factors_1d_row_patterns(monkeypatch):
    """`_per_hkl.py` / `zone_pxr.py` / `brem_lattice_share.py`: 1-D rows + scalars."""
    rng = np.random.default_rng(812)
    for n in (1, 64, 257):
        args = _recoil_args_1d(rng, n)

        def run(args=args):
            return _quantum_line_factors(*args)

        numba_result, rust_result = _assert_bit_identical(
            monkeypatch, run, "spectrum_host_quantum_line_factors"
        )
        for got in rust_result:
            assert got.shape == (n,)


def test_line_recoil_terms_block_and_row_patterns(monkeypatch):
    """`_batched.py` (columns against the (nb, N_g) grid) and `_per_hkl.py` rows."""
    rng = np.random.default_rng(813)
    nb, ng = 5, 9
    gamma = rng.uniform(1.0, 2.0, (nb, 1))
    g2 = rng.uniform(0.0, 20.0, (nb, ng))
    n_dot_g = rng.uniform(-3.0, 3.0, (nb, ng))

    def run():
        r_num, r_den, inv_e = _line_recoil_terms(gamma, g2, n_dot_g)
        # inv_E rides on gamma alone, on both backends.
        assert inv_e.shape == gamma.shape
        return r_num, r_den, inv_e

    _assert_bit_identical(monkeypatch, run, "spectrum_host_line_recoil_terms")

    n = 48

    def run_rows():
        r_num, r_den, inv_e = _line_recoil_terms(1.0586, g2[0, :n], n_dot_g[0, :n])
        # inv_E is a scalar here; normalize to the output rows like the
        # kernel-backend test does.
        return r_num, r_den, np.ascontiguousarray(np.broadcast_to(inv_e, r_num.shape))

    _assert_bit_identical(monkeypatch, run_rows, "spectrum_host_line_recoil_terms")


def test_polarization_terms_batched_block_pattern(monkeypatch):
    """`_batched._polarization_terms`: (nb, N_g) block, (nb, 1) gradient columns,
    (1, N_g) polarization rows."""
    rng = np.random.default_rng(814)
    st, blk, ex, ey, ez = _pol_block(rng, nb=6, ng=13)

    def run():
        return _polarization_terms(st, blk, ex, ey, ez)

    numba_result, rust_result = _assert_bit_identical(
        monkeypatch, run, "spectrum_host_polarization_terms"
    )
    for got in rust_result:
        assert got.shape == (6, 13)


# ---- edge shapes and strides ---------------------------------------------------


def test_line_factors_0d_empty_and_length1_axes(monkeypatch):
    rng = np.random.default_rng(815)
    base = _recoil_args_2d(rng, 4, 7)

    # A 0-d array argument among scalars: the reference returns a 0-d array,
    # so does the twin.
    args = [0.0038620751509868307, np.array(1.0586), 0.4, 0.1, -0.2, 2.5, 0.09, 0.3, -0.1, 0.0]

    def run():
        return _quantum_line_factors(*args)

    numba_result, rust_result = _assert_bit_identical(
        monkeypatch, run, "spectrum_host_quantum_line_factors"
    )
    for got, want in zip(rust_result, numba_result, strict=True):
        assert isinstance(got, np.ndarray) and got.shape == ()
        assert_same_bits(got, want)

    # An empty g axis on every full-grid argument.
    args = list(base)
    for k in (5, 6, 7, 9):
        args[k] = rng.uniform(-2.0, 20.0, (4, 0))
    args[8] = rng.uniform(-1.0, 1.0, (1, 0))

    def run_empty():
        return _quantum_line_factors(*args)

    numba_result, rust_result = _assert_bit_identical(
        monkeypatch, run_empty, "spectrum_host_quantum_line_factors"
    )
    for got in rust_result:
        assert got.shape == (4, 0) and got.size == 0

    # Length-1 axes everywhere (a single reflection row and a single g node).
    args = list(_recoil_args_1d(rng, 1))
    args[5] = np.zeros((1, 1))  # g2 as a (1, 1) array among 1-D rows

    def run_len1():
        return _quantum_line_factors(*args)

    _assert_bit_identical(monkeypatch, run_len1, "spectrum_host_quantum_line_factors")


def test_line_factors_noncontiguous_and_zero_stride_inputs(monkeypatch):
    rng = np.random.default_rng(816)
    base = _recoil_args_2d(rng, 5, 8)
    full = rng.uniform(0.0, 20.0, (5, 8))
    variants = {
        "zero-stride": np.broadcast_to(full[:1, :], (5, 8)),
        "fortran-order": np.asfortranarray(full),
        "strided-view": np.repeat(full, 2, axis=1)[:, ::2],
    }
    for g2 in variants.values():
        assert g2.shape == (5, 8)
        args = list(base)
        args[5] = g2

        def run(args=args):
            return _quantum_line_factors(*args)

        _assert_bit_identical(monkeypatch, run, "spectrum_host_quantum_line_factors")


def test_polarization_terms_zero_stride_and_scalar_inputs(monkeypatch):
    rng = np.random.default_rng(817)
    st, blk, ex, ey, ez = _pol_block(rng, 4, 6)
    ex = np.broadcast_to(ex, (4, 6))  # zero stride

    def run():
        return _polarization_terms(st, blk, ex, ey, ez)

    _assert_bit_identical(monkeypatch, run, "spectrum_host_polarization_terms")


def test_polarization_terms_0d_direct():
    """All-0-d arguments: the twin returns 0-d arrays with the reference bits."""
    z = np.array
    vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta = (
        z(0.1),
        z(-0.2),
        z(0.3),
        z(1.0),
        z(0.0),
        z(0.5),
        z(0.7),
        z(0.0),
        z(0.0),
        z(2.0),
        z(0.01),
    )
    args = (vx, vy, vz, ex, ey, ez, g0, g1, g2, omega_res, delta)
    ref_v = vx * ex + vy * ey + vz * ez
    ref_k = omega_res * delta * (g0 * ex + g1 * ey + g2 * ez)
    one = native.spectrum_host_polarization_terms(*args, threads=1)
    four = native.spectrum_host_polarization_terms(*args, threads=4)
    for a, b in zip(one, four, strict=True):
        assert_same_bits(a, b)
    for got, want in zip(one, (ref_v, ref_k), strict=True):
        assert isinstance(got, np.ndarray) and got.shape == ()
        assert_same_bits(got, want)


# ---- scalar-only calls and special values --------------------------------------


def test_scalar_only_calls_return_scalars(monkeypatch):
    args = (0.0038620751509868307, 1.0586, 0.4, 0.1, -0.2, 2.5, 0.09, 0.3, -0.1, 0.0)
    calls = []
    _spy(monkeypatch, "spectrum_host_quantum_line_factors", calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = _quantum_line_factors(*args)
    assert not calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = _quantum_line_factors(*args)
    assert calls
    for got, want in zip(rust_result, numba_result, strict=True):
        assert np.ndim(got) == 0 and not isinstance(got, np.ndarray)
        assert_same_bits(np.atleast_1d(got), np.atleast_1d(want))

    def run_recoil():
        return _line_recoil_terms(1.0586, 2.5, -0.2)

    calls = []
    _spy(monkeypatch, "spectrum_host_line_recoil_terms", calls)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    numba_result = run_recoil()
    assert not calls
    monkeypatch.setenv(BACKEND_ENV, "rust")
    rust_result = run_recoil()
    assert calls
    for got, want in zip(rust_result, numba_result, strict=True):
        assert np.ndim(got) == 0 and not isinstance(got, np.ndarray)
        assert_same_bits(np.atleast_1d(got), np.atleast_1d(want))


def test_special_values_bit_identical(monkeypatch):
    rng = np.random.default_rng(818)
    nb, ng = 4, 6
    args = list(_recoil_args_2d(rng, nb, ng))
    for k, v in ((2, np.nan), (3, np.inf), (4, -np.inf), (7, -0.0)):
        args[k] = np.full((nb, 1), v)
    args[5] = np.where(rng.random((nb, ng)) < 0.3, np.nan, rng.uniform(0.0, 20.0, (nb, ng)))
    args[6] = 1.7976931348623157e308  # max float64
    args[8] = np.where(rng.random((nb, ng)) < 0.3, -0.0, rng.uniform(-1.0, 1.0, (nb, ng)))
    args[9] = 5e-324  # min subnormal

    def run():
        return _quantum_line_factors(*args)

    _assert_bit_identical(monkeypatch, run, "spectrum_host_quantum_line_factors")

    st, blk, ex, ey, ez = _pol_block(rng, nb, ng)
    blk.omega_res[0, 0] = np.inf
    blk.delta[1, 2] = np.nan
    blk.vx[2, 0] = -0.0

    def run_pol():
        return _polarization_terms(st, blk, ex, ey, ez)

    _assert_bit_identical(monkeypatch, run_pol, "spectrum_host_polarization_terms")


def test_threads_1_against_4(monkeypatch):
    """Parallel chunks never change bits: `threads=1` equals `threads=4`."""
    rng = np.random.default_rng(819)
    args = _recoil_args_2d(rng, 7, 33)
    monkeypatch.delenv(BACKEND_ENV, raising=False)
    ref_pxr, ref_f = _quantum_line_factors(*args)
    one = native.spectrum_host_quantum_line_factors(*args, threads=1)
    four = native.spectrum_host_quantum_line_factors(*args, threads=4)
    for a, b, r in zip(one, four, (ref_pxr, ref_f), strict=True):
        assert_same_bits(a, b)
        assert_same_bits(a, r)

    st, blk, ex, ey, ez = _pol_block(rng, 7, 33)
    grad = st.escape_gradient[0]
    p_args = (
        blk.vx,
        blk.vy,
        blk.vz,
        ex,
        ey,
        ez,
        grad[:, 0, None],
        grad[:, 1, None],
        grad[:, 2, None],
        blk.omega_res,
        blk.delta,
    )
    ref_v, ref_k = _polarization_terms(st, blk, ex, ey, ez)
    one = native.spectrum_host_polarization_terms(*p_args, threads=1)
    four = native.spectrum_host_polarization_terms(*p_args, threads=4)
    for a, b, r in zip(one, four, (ref_v, ref_k), strict=True):
        assert_same_bits(a, b)
        assert_same_bits(a, r)

    r_one = native.spectrum_host_line_recoil_terms(args[1], args[5], args[4], threads=1)
    r_four = native.spectrum_host_line_recoil_terms(args[1], args[5], args[4], threads=4)
    for a, b in zip(r_one, r_four, strict=True):
        assert_same_bits(a, b)


# ---- incompatible shapes --------------------------------------------------------


def test_incompatible_shapes_raise_value_error():
    with pytest.raises(ValueError, match="could not be broadcast"):
        native.spectrum_host_quantum_line_factors(
            0.003862,
            1.0586,
            np.ones(3),
            np.ones(4),
            np.ones(3),
            np.ones(3),
            np.ones(3),
            np.ones(3),
            np.ones(3),
            np.ones(3),
        )
    with pytest.raises(ValueError, match="could not be broadcast"):
        native.spectrum_host_line_recoil_terms(np.ones(3), np.ones(4), np.ones(3))
    with pytest.raises(ValueError, match="could not be broadcast"):
        native.spectrum_host_polarization_terms(
            np.ones((2, 1)),
            np.ones((2, 1)),
            np.ones((2, 1)),
            np.ones((1, 3)),
            np.ones((1, 3)),
            np.ones((1, 3)),
            np.ones((2, 1)),
            np.ones((2, 1)),
            np.ones((2, 1)),
            np.ones((3, 1)),
            np.ones((2, 3)),
        )
    # NumPy itself rejects the same shapes.
    with pytest.raises(ValueError, match="could not be broadcast"):
        np.ones(3) + np.ones(4)


def test_non_array_arguments_raise_value_error_naming_the_argument():
    with pytest.raises(ValueError, match="g2"):
        native.spectrum_host_line_recoil_terms(1.0586, np.ones(3, dtype=np.float32), np.ones(3))
    with pytest.raises(ValueError, match="k_dot_e"):
        native.spectrum_host_quantum_line_factors(*([0.003862] + [np.ones(3)] * 8), "not a number")


# ---- selector tests --------------------------------------------------------------


def test_twins_not_called_under_numba_or_non_float64(monkeypatch):
    rng = np.random.default_rng(820)
    args = list(_recoil_args_2d(rng, 3, 5))
    calls = []
    _spy(monkeypatch, "spectrum_host_quantum_line_factors", calls)
    _spy(monkeypatch, "spectrum_host_line_recoil_terms", calls)
    _spy(monkeypatch, "spectrum_host_polarization_terms", calls)
    monkeypatch.setenv(BACKEND_ENV, "numba")
    _quantum_line_factors(*args)
    _line_recoil_terms(args[1], args[5], args[4])
    st, blk, ex, ey, ez = _pol_block(rng, 3, 5)
    _polarization_terms(st, blk, ex, ey, ez)
    assert not calls

    # A non-float64 dtype keeps the reference under rust.
    monkeypatch.setenv(BACKEND_ENV, "rust")
    args32 = list(args)
    args32[5] = args[5].astype(np.float32)
    _quantum_line_factors(*args32)
    assert not calls
    _line_recoil_terms(1.0586, args[5].astype(np.float32), args[4])
    assert not calls
    st2, blk2, ex2, ey2, ez2 = _pol_block(rng, 3, 5)
    blk2.omega_res = blk2.omega_res.astype(np.float32)
    _polarization_terms(st2, blk2, ex2, ey2, ez2)
    assert not calls

    # The float64 forms route.
    _quantum_line_factors(*args)
    _line_recoil_terms(args[1], args[5], args[4])
    _polarization_terms(st, blk, ex, ey, ez)
    assert len(calls) == 3
