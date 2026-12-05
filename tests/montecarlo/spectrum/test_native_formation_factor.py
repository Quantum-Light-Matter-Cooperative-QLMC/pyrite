"""``formation_factor`` under ``rust`` is the bit-exact ``spectrum_host_formation_factor``
twin followed by NumPy's own complex assembly.

Validation: coherent-formation-absorption
"""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite._backend import REAL, xp
from pyrite.montecarlo.spectrum.cxr import _formation, _native_line

pytestmark = pytest.mark.skipif(
    getattr(xp, "__name__", "") != "numpy" or np.dtype(REAL) != np.dtype(np.float64),
    reason="the fused twin serves the float64 NumPy backend only",
)


def _case(n=23, n_e=301, seed=1201):
    """`formation_profile`'s layout: `v` per (row, energy), the piece
    coefficients per row; series-branch arguments, huge arguments (libm's
    argument reduction), signed zeros, an infinity, a NaN, zero coefficients."""
    rng = np.random.default_rng(seed)
    v = rng.normal(0.0, 30.0, (n, n_e))
    k = min(50, n_e)
    v[0, :k] = rng.uniform(-1.0e-3, 1.0e-3, k)
    v[1, :6] = (0.0, -0.0, 1.0e300, -1.0e22, np.inf, np.nan)
    apb = rng.uniform(0.0, 2.0, n)
    apb[2] = 0.0
    bma = rng.uniform(-1.0, 1.0, n)
    bma[3] = 0.0
    q = rng.uniform(-0.5, 0.5, n)
    q[0] = 0.0
    q[4] = 1.0e-4
    return v, apb[:, None], bma[:, None], q[:, None]


@pytest.mark.parametrize("threads", [1, 4])
def test_formation_factor_is_bit_identical(monkeypatch, threads):
    args = _case()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    with np.errstate(all="ignore"):
        want = _formation.formation_factor(*args)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_native_line, "get_num_threads", lambda: threads)
    spy = Mock(wraps=_native.spectrum_host_formation_factor)
    monkeypatch.setattr(_native, "spectrum_host_formation_factor", spy)
    with np.errstate(all="ignore"):
        got = _formation.formation_factor(*args)
    spy.assert_called_once()
    assert got.dtype == want.dtype == np.complex128 and got.shape == want.shape
    np.testing.assert_array_equal(got.view(np.uint64), want.view(np.uint64))


def test_formation_factor_stands_down(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the native twin must not run here")

    monkeypatch.setattr(_native, "spectrum_host_formation_factor", refuse)
    _, apb, bma, q = _case(n=6, n_e=9)
    # Finite arguments outside the series: the reference warns about nothing.
    v = np.random.default_rng(5).uniform(1.0, 10.0, (6, 9))
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    _formation.formation_factor(v, apb, bma, q)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    # NumPy's raise error state, and a `v` that does not span the grid.
    with np.errstate(invalid="raise"):
        _formation.formation_factor(v, apb, bma, q)
    _formation.formation_factor(v[:, :1], apb, bma, np.broadcast_to(q, v.shape).copy())
