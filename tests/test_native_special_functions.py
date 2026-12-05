"""Bounded-parity tests for the native special-function twins.

The channeling special functions (Bessel ``j0``/``jv``/``ive``, Hermite and
generalized Laguerre polynomials, Airy ``Ai``, Voigt profile) moved into the
Rust core (``pyrite-special``, bound in ``pyrite._native``) and are routed
through :mod:`pyrite.montecarlo.channeling._native_special` under
``PYRITE_KERNEL_BACKEND=rust``. This family is held to BOUNDED parity, not
bit-exact: each quantity below is compared with SciPy 1.18.1 over the argument
ranges its callers use, with the bound stated beside the test.

Measured worst errors against SciPy on this machine (arm64, SciPy 1.18.1):

- ``j0``, ``jv``: |diff| <= 1.3e-12 over ``x`` in [0, 1e9] (the phase rounding
  of ``x - pi/4`` at huge ``x`` dominates near zeros of ``J``); rtol 1e-12,
  atol 1e-11.
- ``ive``: rel <= 8e-14 over ``|v|`` <= 64, ``x`` in [0, 1.5e5] (the ranges
  ``decoherence_rate`` and ``bessel_gauss`` hit); rtol 1e-12.
- ``eval_hermite``: rel <= 9e-11 over ``n`` <= 64, ``|x|`` <= 20 (mpmath shows
  the Rust recurrence is the more accurate of the two there); rtol 1e-9.
- ``eval_genlaguerre``: rel <= 1.8e-11 over ``n`` <= 16, ``alpha`` in [0, 8],
  ``x`` in [0, 200]; rtol 1e-10.
- ``airy_ai``: |diff| <= 2.7e-14 over ``s`` in [-100, 30] (the
  ``airy_wavefunction`` check grid is [-80, 24]); rtol 1e-11, atol 1e-13.
- ``voigt_profile``: rel <= 1.2e-13 over detunings to 1e5 eV and widths
  0..200 eV (the ``wofz`` twin is bit-exact on the pinned build); rtol 1e-12.
"""

import numpy as np
import pytest
from scipy import special

from pyrite import _native
from pyrite.montecarlo.channeling import _native_special, emission, operators, states
from pyrite.quantum import _longitudinal


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)


def _set_backend(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)


# ---- each function against SciPy over its caller's range --------------------


def test_j0():
    x = np.concatenate(
        (
            np.linspace(0.0, 40.0, 8001),
            np.geomspace(40.0, 1e9, 4001),
            [-1e9, -40.0, -0.0, 0.0, np.inf, -np.inf, np.nan],
        )
    )
    got = _native.special_j0(x)
    ref = special.j0(x)
    # rtol 1e-12, atol 1e-11: the large-x phase rounding bounds the error
    # near zeros of J0; see the module docstring.
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-11, equal_nan=True)
    assert (
        _native.special_j0(1.0) == special.j0(1.0)
        or abs(_native.special_j0(1.0) - special.j0(1.0)) < 1e-15
    )


def test_jv_integer_orders():
    v = np.arange(-124, 125, dtype=float)
    x = np.concatenate((np.linspace(0.0, 2600.0, 5201), np.geomspace(2600.0, 1e9, 501), [0.0]))
    v_grid, x_grid = np.meshgrid(v, x, indexing="ij")
    got = _native.special_jv(v_grid, x_grid)
    ref = special.jv(v_grid, x_grid)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-11)
    # Negative arguments reflect for integer orders.
    np.testing.assert_allclose(
        _native.special_jv(v_grid, -x_grid), special.jv(v_grid, -x_grid), rtol=1e-12, atol=1e-11
    )
    # Scalar in, scalar out.
    assert isinstance(_native.special_jv(2, 3.0), float)
    assert abs(_native.special_jv(2, 3.0) - special.jv(2, 3.0)) < 1e-14


def test_ive_integer_orders():
    v = np.arange(0, 65, dtype=float)
    x = np.concatenate((np.linspace(0.0, 100.0, 2001), np.geomspace(100.0, 1.5e5, 2001)))
    v_grid, x_grid = np.meshgrid(v, x, indexing="ij")
    got = _native.special_ive(v_grid, x_grid)
    ref = special.ive(v_grid, x_grid)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(
        _native.special_ive(v_grid, -x_grid), special.ive(v_grid, -x_grid), rtol=1e-12, atol=0.0
    )


def test_eval_hermite():
    n = np.arange(0, 65, dtype=float)
    u = np.linspace(-20.0, 20.0, 4001)
    n_grid, u_grid = np.meshgrid(n, u, indexing="ij")
    got = _native.special_eval_hermite(n_grid, u_grid)
    ref = special.eval_hermite(n_grid.astype(np.int64), u_grid)
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=0.0)


def test_eval_genlaguerre():
    n = np.arange(0, 17, dtype=float)
    alpha = np.arange(0, 9, dtype=float)
    u = np.linspace(0.0, 200.0, 4001)
    n_grid, a_grid, u_grid = np.meshgrid(n, alpha, u, indexing="ij")
    got = _native.special_eval_genlaguerre(n_grid, a_grid, u_grid)
    ref = special.eval_genlaguerre(n_grid.astype(np.int64), a_grid, u_grid)
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=0.0)


def test_airy_ai():
    s = np.concatenate(
        (
            np.linspace(-100.0, 30.0, 40001),
            -np.geomspace(30.0, 1e6, 1001),
            np.geomspace(30.0, 1e6, 1001),
            [-12.0, -1.0, 0.0, 1.0, 12.0, np.nan],
        )
    )
    got = _native.special_airy_ai(s)
    ref = special.airy(s)[0]
    # Strict bound over the caller range [-100, 30]; beyond it the oscillatory
    # phase rounding of zeta grows with |s| (abs err <= 3e-9 at |s| = 1e6),
    # covered by the looser full-array atol.
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-8, equal_nan=True)
    mask = np.abs(s) <= 100.0
    np.testing.assert_allclose(got[mask], ref[mask], rtol=1e-11, atol=1e-13, equal_nan=True)


def test_voigt_profile():
    x = np.concatenate((np.linspace(-1e5, 1e5, 20001), [0.0, np.nan]))
    for sigma in (0.0, 1e-3, 0.5, 1.0, 2.0, 200.0):
        for gamma in (0.0, 0.4, 1.5, 200.0):
            if sigma == 0.0 and gamma == 0.0:
                continue
            got = _native.special_voigt_profile(x, sigma, gamma)
            ref = special.voigt_profile(x, sigma, gamma)
            np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-300, equal_nan=True)
    # Both widths zero is the delta function, as in SciPy.
    assert _native.special_voigt_profile(0.0, 0.0, 0.0) == np.inf
    assert _native.special_voigt_profile(1.0, 0.0, 0.0) == 0.0


# ---- bad input raises ValueError naming the argument -------------------------


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: _native.special_jv(0.5, 1.0), "v"),
        (lambda: _native.special_jv(np.array([2.5]), 1.0), "v"),
        (lambda: _native.special_jv(2.0, [1.0, 2.0]), "x"),
        (lambda: _native.special_ive(np.array([1.5]), 1.0), "v"),
        (lambda: _native.special_ive(1.0e7, 1.0), "v"),
        (lambda: _native.special_eval_hermite(-1, 1.0), "n"),
        (lambda: _native.special_eval_hermite(2.5, 1.0), "n"),
        (lambda: _native.special_eval_hermite(1.0e6, 1.0), "n"),
        (lambda: _native.special_eval_genlaguerre(1, 0.0, np.ones((2, 2), dtype=np.int64)), "x"),
        (lambda: _native.special_voigt_profile(1.0, -1.0, 1.0), "sigma"),
        (lambda: _native.special_voigt_profile(1.0, 1.0, -1.0), "gamma"),
        (lambda: _native.special_voigt_profile(1.0, np.nan, 1.0), "sigma"),
        (lambda: _native.special_j0(np.ones((2, 2), dtype=np.int64)), "x"),
        (lambda: _native.special_j0(np.asfortranarray(np.ones((2, 2)))), "C-contiguous"),
        (lambda: _native.special_jv(np.ones(3), np.ones(4)), "broadcast"),
        (lambda: _native.special_j0("nope"), "x"),
    ],
)
def test_bad_input_raises_value_error(call, message):
    with pytest.raises(ValueError, match=message):
        call()


# ---- selector tests: the dispatch routes per backend -------------------------


def test_dispatch_routes_to_native_under_rust(monkeypatch):
    calls = []
    real = _native.special_j0

    def spy(x):
        calls.append(np.asarray(x).shape)
        return real(x)

    monkeypatch.setattr(_native, "special_j0", spy)
    _set_backend(monkeypatch, "rust")
    got = _native_special.j0(np.array([0.0, 1.0, 2.0]))
    assert calls == [(3,)]
    np.testing.assert_allclose(got, special.j0([0.0, 1.0, 2.0]), rtol=1e-12, atol=1e-11)


def test_dispatch_routes_to_scipy_under_numba(monkeypatch):
    calls = []
    real = special.j0

    def spy(x):
        calls.append(np.asarray(x).shape)
        return real(x)

    monkeypatch.setattr(_native_special._scipy, "j0", spy)
    _set_backend(monkeypatch, "numba")
    got = _native_special.j0(np.array([0.0, 1.0, 2.0]))
    assert calls == [(3,)]
    np.testing.assert_allclose(got, real(np.array([0.0, 1.0, 2.0])), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("jv", (np.arange(-4, 5)[:, None], np.linspace(0.0, 30.0, 61)[None, :])),
        ("ive", (np.arange(0, 9)[:, None], np.linspace(0.0, 500.0, 61)[None, :])),
        ("eval_hermite", (3, np.linspace(-8.0, 8.0, 61))),
        ("eval_genlaguerre", (2, 3, np.linspace(0.0, 50.0, 61))),
        ("airy_ai", (np.linspace(-30.0, 10.0, 61),)),
        ("voigt_profile", (np.linspace(-50.0, 50.0, 61), 1.5, 0.4)),
    ],
)
def test_dispatch_matches_scipy_on_both_backends(monkeypatch, name, args):
    dispatch = getattr(_native_special, name)
    scipy_call = getattr(special, name if name != "airy_ai" else "airy")
    ref = scipy_call(*args)[0] if name == "airy_ai" else scipy_call(*args)
    results = {}
    for backend in ("numba", "rust"):
        _set_backend(monkeypatch, backend)
        results[backend] = np.asarray(dispatch(*args), dtype=float)
    np.testing.assert_allclose(results["rust"], results["numba"], rtol=1e-12, atol=1e-11)
    np.testing.assert_allclose(results["rust"], ref, rtol=1e-9, atol=1e-11)


# ---- routed channeling call sites under both backends ------------------------


def _decoherence_inputs():
    from pyrite.materials.channeling.potential import planar_profile

    profile = planar_profile("silicon", (1, 1, 0), 293.15)
    return profile, 17e6, [0.0, 1e-3, 2e-3, 0.5, 3.0]


def test_decoherence_rate_both_backends(monkeypatch):
    profile, energy, deltas = _decoherence_inputs()
    results = {}
    for backend in ("numba", "rust"):
        _set_backend(monkeypatch, backend)
        rate = operators.decoherence_rate(profile, energy, deltas)
        results[backend] = (rate.tds.copy(), rate.electronic.copy())
    # The Bessel/ive twins agree to <= 1.3e-12 absolute, so the quadrature
    # sums agree to rtol 1e-10 (measured worst 6e-13 relative).
    for got, want in zip(results["rust"], results["numba"], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-15)


def test_state_constructors_both_backends(monkeypatch):
    k = np.linspace(-6.0, 6.0, 241)
    x = np.linspace(-8.0, 8.0, 41)
    constructors = [
        lambda: states.hermite_gauss(2, 1, waist_ang=1.5),
        lambda: states.hermite_gauss(3, waist_ang=0.8, center_ang=0.2),
        lambda: states.laguerre_gauss(-2, 1, waist_ang=1.5, center_ang=(0.2, -0.1)),
        lambda: states.bessel_gauss(1, k_radial_inv_ang=3.0, waist_ang=3.0),
        lambda: states.airy(scale_ang=0.5, truncation=0.1),
        lambda: states.airy(scale_ang=0.3, truncation=0.2, dimension=2),
    ]
    for make in constructors:
        got = {}
        for backend in ("numba", "rust"):
            _set_backend(monkeypatch, backend)
            state = make()
            if state.dimension == 1:
                amp = np.asarray(state.amplitude(k), dtype=complex)
                wf = np.asarray(state.wavefunction(x), dtype=complex)
            else:
                amp = np.asarray(state.amplitude(k, k), dtype=complex)
                # Only radial states carry an analytic real space; the
                # separable 2D ones would need a huge momentum tensor.
                wf = (
                    np.asarray(state.wavefunction(x, x), dtype=complex)
                    if getattr(state, "real_space", None) is not None
                    else None
                )
            got[backend] = (amp, wf)
        for rust, numba in zip(got["rust"], got["numba"], strict=True):
            if rust is None:
                assert numba is None
                continue
            np.testing.assert_allclose(rust, numba, rtol=1e-9, atol=1e-12)


def test_airy_wavefunction_both_backends(monkeypatch):
    x = np.linspace(-40.0, 12.0, 5201)
    got = {}
    for backend in ("numba", "rust"):
        _set_backend(monkeypatch, backend)
        got[backend] = states.airy_wavefunction(x, scale_ang=0.5, truncation=0.1)
    np.testing.assert_allclose(got["rust"], got["numba"], rtol=1e-11, atol=1e-13)


def test_line_shape_both_backends(monkeypatch):
    x = np.linspace(2390.0, 2410.0, 501)
    got = {}
    for backend in ("numba", "rust"):
        _set_backend(monkeypatch, backend)
        got[backend] = np.asarray(
            [
                emission.line_shape(x, 2400.0, lorentz, sigma)
                for lorentz, sigma in ((0.2, 1.0), (0.0, 2.0), (1.5, 0.0))
            ]
        )
    np.testing.assert_allclose(got["rust"], got["numba"], rtol=1e-12, atol=1e-300)


def test_longitudinal_references_both_backends(monkeypatch):
    orders = np.arange(-6, 7)
    got = {}
    for backend in ("numba", "rust"):
        _set_backend(monkeypatch, backend)
        got[backend] = (
            _longitudinal.pinem_amplitudes(0.3 + 0.1j, orders),
            _longitudinal.pinem_bunching_closed_form(0.4 - 0.2j, 3, 0.37),
            _longitudinal.klystron_bunching(2, 1.7),
        )
    for rust, numba in zip(got["rust"], got["numba"], strict=True):
        np.testing.assert_allclose(np.asarray(rust), np.asarray(numba), rtol=1e-12, atol=1e-15)
