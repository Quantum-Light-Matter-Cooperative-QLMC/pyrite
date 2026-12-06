"""Forced-native qualification of the deterministic CPU Compton primitives."""

import math
import os
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.transport import photon_scattering as scattering


@pytest.fixture(scope="module")
def native():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_COMPTON") != "1":
        pytest.importorskip("_pyrite_ferrite")
    return scattering._load_compton_profile_kernels(force_native=True)


def test_default_profile_kernels_skip_native_loader(monkeypatch):
    def unexpected_load(**kwargs):
        pytest.fail("default Compton profile kernels must be pure Python")

    monkeypatch.setattr(scattering, "load_native_cpu", unexpected_load)
    assert scattering._load_compton_profile_kernels() == (
        scattering._profile_cdf,
        scattering._profile_inverse,
        scattering._projected_momentum,
        scattering._doppler_ratio,
    )


def test_forced_profiles_fail_on_partial_wheel(monkeypatch):
    monkeypatch.setattr(
        scattering, "load_native_cpu", lambda **kwargs: SimpleNamespace(photon_profile_cdf=float)
    )
    with pytest.raises(RuntimeError, match="wheel with the kernels"):
        scattering._load_compton_profile_kernels(force_native=True)


@pytest.mark.parametrize("j0", [0.005, 0.05, 0.85, 2.0])
def test_profile_branches_and_endpoints(native, j0):
    python = scattering._load_compton_profile_kernels()
    momentum = [-math.inf, -137.0, -0.1, -0.0, 0.0, 0.1, 137.0, math.inf]
    levels = [
        0.0,
        math.nextafter(0.0, 1.0),
        0.01,
        math.nextafter(0.5, 0.0),
        0.5,
        math.nextafter(0.5, 1.0),
        0.99,
        math.nextafter(1.0, 0.0),
        1.0,
    ]
    assert native.cdf(j0, -math.inf) == 0.0
    assert native.cdf(j0, math.inf) == 1.0
    assert native.inverse(j0, 0.0) == -math.inf
    assert native.inverse(j0, 1.0) == math.inf
    # Allow libm exp/log rounding across architectures. A near-zero inverse
    # scales with 1/J0 because its numerator is the difference of two roots.
    for value in momentum:
        assert native.cdf(j0, value) == pytest.approx(python.cdf(j0, value), rel=4e-15, abs=0.0)
    for level in levels:
        assert native.inverse(j0, level) == pytest.approx(
            python.inverse(j0, level), rel=4e-15, abs=4e-16 / j0
        )


def test_projected_momentum_and_doppler_roots(native):
    python = scattering._load_compton_profile_kernels()
    for alpha, delta, tau_max in [(0.06, 1e-12, 0.99), (1.0, 0.5, 0.9), (6.0, 2.0, 0.95)]:
        tau_c = 1.0 / (1.0 + alpha * delta)
        for tau in np.linspace(0.0, tau_max, 21).tolist():
            momentum = python.projected_momentum(tau, tau_c, delta)
            assert struct.pack("d", native.projected_momentum(tau, tau_c, delta)) == struct.pack(
                "d", momentum
            )
            ratio = python.doppler_ratio(momentum, tau_c, delta, tau_max)
            assert struct.pack("d", native.doppler_ratio(momentum, tau_c, delta, tau_max)) == (
                struct.pack("d", ratio)
            )

    # A = 0 excludes the second root. q = A = 0 leaves the initialized ratio.
    assert native.doppler_ratio(2.0, 0.5, 2.0, 0.75) == python.doppler_ratio(2.0, 0.5, 2.0, 0.75)
    assert native.doppler_ratio(1.0, 1.0, 0.0, 0.75) == 0.75


@pytest.mark.parametrize(
    "kernel,args,error,message",
    [
        ("inverse", (0.0, 0.25), ZeroDivisionError, "float division by zero"),
        ("inverse", (0.0, 0.5), ZeroDivisionError, "float division by zero"),
        ("projected_momentum", (1.0, 1.0, 0.0), ZeroDivisionError, "float division by zero"),
        ("projected_momentum", (1.0, 1.0, -0.5), ValueError, "math domain error"),
        ("doppler_ratio", (0.0, 1.0, 0.0, 1.0), ZeroDivisionError, "float division by zero"),
    ],
)
def test_profile_errors_match_scalar_python(native, kernel, args, error, message):
    python = scattering._load_compton_profile_kernels()
    for implementation in (python, native):
        with pytest.raises(error, match=message):
            getattr(implementation, kernel)(*args)
