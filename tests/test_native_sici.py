"""Bit parity of the native sine/cosine integrals and the bin-mean host route."""

import numpy as np
import pytest
from scipy import special

from pyrite import _native
from pyrite._util import native_reference
from pyrite._util.kernel_backend import kernel_backend, native_rounding_verified
from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as bq
from tests.helpers.native_parity import assert_same_bits

_SITES = dict(_native.reference_sites())


def _sici_grid():
    """One dense grid per branch of the reference: tiny, series, 4..8, 8..huge."""
    rng = np.random.default_rng(2026)
    x = np.concatenate(
        (
            np.array([0.0, -0.0, np.inf, -np.inf, np.nan]),
            np.geomspace(np.finfo(np.float64).smallest_subnormal, 4.0, 4096),
            -np.geomspace(np.finfo(np.float64).smallest_subnormal, 4.0, 4096),
            np.linspace(-9.0, 9.0, 18_001),
            np.geomspace(4.0, 1.0e9, 8192),
            -np.geomspace(4.0, 1.0e9, 8192),
            np.geomspace(1.0e9, 1.79e308, 4096),
            -np.geomspace(1.0e9, 1.79e308, 4096),
            rng.uniform(-100.0, 100.0, 32_768),
            rng.uniform(4.0, 1.0e9, 32_768),
        )
    )
    for edge in (4.0, 8.0, 1.0e9):
        x = np.concatenate((x, np.nextafter([edge], np.inf), np.nextafter([edge], -np.inf)))
    return x


def test_sici_bit_identity_every_branch():
    x = _sici_grid()
    si, ci = _native.special_sici(x)
    expected_si, expected_ci = special.sici(x)
    assert_same_bits(si, expected_si)
    assert_same_bits(ci, expected_ci)


def test_sici_nan_sign_and_payload_propagate():
    bits = np.array(
        [
            0x7FF8000000000000,
            0xFFF8000000000000,
            0x7FF8000000000001,
            0xFFF8000000000001,
            0x7FF0000000000001,
            0xFFF7FFFFFFFFFFF,
        ],
        dtype=np.uint64,
    )
    x = bits.view(np.float64)
    si, ci = _native.special_sici(x)
    expected_si, expected_ci = special.sici(x)
    assert_same_bits(si, expected_si)
    assert_same_bits(ci, expected_ci)
    assert_same_bits(si, (bits | (1 << 51)).view(np.float64))


def test_sici_follows_the_scipy_site_mask():
    # A Horner step at this argument rounds differently fused vs plain, so the
    # twin reproduces SciPy only while the `scipy` site bit is installed.
    x = np.array([0.6355271054210843])
    mask = _native.reference_mask()
    bit = _SITES["scipy"]
    _native.reference_set_mask(mask | bit)
    try:
        si, ci = _native.special_sici(x)
        assert_same_bits(si, special.sici(x)[0])
        assert_same_bits(ci, special.sici(x)[1])
        _native.reference_set_mask(mask & ~bit)
        si_plain, ci_plain = _native.special_sici(x)
        assert si_plain.view(np.uint64)[0] != si.view(np.uint64)[0]
    finally:
        _native.reference_set_mask(mask)


def test_sici_shape_and_argument_errors():
    x = np.array([[0.5, 1.0], [4.0, 8.0]])
    si, ci = _native.special_sici(x)
    assert si.shape == x.shape and ci.shape == x.shape
    assert si.dtype == np.float64 and ci.dtype == np.float64
    expected = special.sici(x)
    assert_same_bits(si, expected[0])
    assert_same_bits(ci, expected[1])
    si, ci = _native.special_sici(np.empty((0, 3)))
    assert si.shape == (0, 3) and ci.shape == (0, 3)
    with pytest.raises(ValueError, match="x must be a C-contiguous array"):
        _native.special_sici(np.asfortranarray(np.arange(6.0).reshape(2, 3)))
    with pytest.raises(TypeError):
        _native.special_sici(np.array([1, 2, 3]))


def _si_minus_half_pi_grid():
    rng = np.random.default_rng(4242)
    t = np.concatenate(
        (
            np.array([0.0]),
            np.geomspace(np.finfo(np.float64).smallest_subnormal, 48.0, 8192),
            np.linspace(0.0, 100.0, 16_385),
            np.geomspace(48.0, 1.0e6, 4096),
            rng.uniform(0.0, 200.0, 16_384),
        )
    )
    return np.concatenate((t, np.nextafter([48.0], np.inf), np.nextafter([48.0], -np.inf)))


@pytest.mark.parametrize("backend", ["numba", "rust"])
def test_si_minus_half_pi_matches_scipy_reference(monkeypatch, backend):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", backend)
    monkeypatch.setattr(native_reference, "_verified", frozenset(_SITES))
    monkeypatch.setattr(native_reference, "_checked", frozenset(_SITES))
    t = _si_minus_half_pi_grid()
    expected = np.empty_like(t)
    near = t < bq._SI_ASYMPTOTIC_T
    expected[near] = special.sici(t[near])[0] - 0.5 * np.pi
    far = t[~near]
    y = 1.0 / (far * far)
    d, g = bq._asymptotic_series(y)
    expected[~near] = -((1.0 + d) / far * np.cos(far) + g * y * np.sin(far))
    assert_same_bits(bq.si_minus_half_pi(t), expected)


def test_si_minus_half_pi_routes_native_under_verified_rust(monkeypatch):
    from unittest.mock import Mock

    t = _si_minus_half_pi_grid()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = bq.si_minus_half_pi(t)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(native_reference, "_verified", frozenset(_SITES))
    monkeypatch.setattr(native_reference, "_checked", frozenset(_SITES))
    assert native_rounding_verified("scipy")
    spy = Mock(wraps=_native.special_sici)
    monkeypatch.setattr(_native, "special_sici", spy)
    assert_same_bits(bq.si_minus_half_pi(t), expected)
    spy.assert_called()


def test_si_minus_half_pi_falls_back_when_scipy_site_masked(monkeypatch):
    from unittest.mock import Mock

    t = _si_minus_half_pi_grid()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = bq.si_minus_half_pi(t)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(native_reference, "_verified", frozenset(_SITES) - {"scipy"})
    monkeypatch.setattr(native_reference, "_checked", frozenset(_SITES))
    assert not native_rounding_verified("scipy")
    native_spy = Mock(wraps=_native.special_sici)
    monkeypatch.setattr(_native, "special_sici", native_spy)
    scipy_spy = Mock(wraps=special.sici)
    monkeypatch.setattr(special, "sici", scipy_spy)
    assert_same_bits(bq.si_minus_half_pi(t), expected)
    native_spy.assert_not_called()
    scipy_spy.assert_called()


def test_kernel_backend_selector(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
    assert kernel_backend() == "numba"
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "  RUST ")
    assert kernel_backend() == "rust"
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "")
    assert kernel_backend() == "numba"
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "gpu")
    with pytest.raises(ValueError, match="PYRITE_KERNEL_BACKEND must be one of"):
        kernel_backend()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    assert not native_rounding_verified("scipy")


@pytest.fixture(autouse=True)
def _reference_backend(monkeypatch):
    monkeypatch.delenv("PYRITE_KERNEL_BACKEND", raising=False)
