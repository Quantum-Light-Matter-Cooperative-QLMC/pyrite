"""Installed Ferrite wheel qualification of lattice-share profile interpolation."""

import importlib
import os
from inspect import isbuiltin

import numpy as np
import pytest

from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.spectrum.brem_lattice_share import (
    LatticeShareKernel,
    ProfileCache,
    _kernel_at_T,
    _kinematics,
    _share_profiles,
)

# The libm log/exp implementations can differ by a few ulps before arithmetic.
# Use a relative tolerance and demand exact zeros wherever the oracle has no support.
_RTOL = 128 * np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def native_lattice_share():
    if os.environ.get("PYRITE_REQUIRE_FERRITE_LATTICE_SHARE") == "1":
        extension = importlib.import_module("_pyrite_ferrite")
    else:
        extension = pytest.importorskip("_pyrite_ferrite")
    for name in ("spectrum_host_kernel_at_t", "spectrum_host_share_profiles"):
        assert isbuiltin(getattr(extension, name, None)), f"Missing compiled binding {name}"
    return extension


@pytest.fixture(scope="module")
def kernel():
    rng = np.random.default_rng(1281)
    mass = rng.uniform(0.1, 1.0, (5, 3, 5, 137))
    mass[1, 0] = 0.0
    mass[3, 2, 1] = 0.0
    mass[4, :, 0] = 0.0
    return LatticeShareKernel(
        np.geomspace(0.5, 12.0, 5),
        np.array([10.0, 30.0, 90.0]),
        np.array([0.0, 30.0, 60.0, 92.0, 180.0]),
        np.linspace(0.0, 1.05, mass.shape[-1] + 1),
        mass,
        1,
        1,
    )


def _native_profiles(native, kernel, g, T, k, used=None):
    _, beta = _kinematics(T)
    denominator = 1.0 - beta * np.cos(np.deg2rad(kernel.theta_deg))
    return native.spectrum_host_share_profiles(
        kernel.g_invang,
        g,
        np.log(kernel.T_keV),
        kernel.mass,
        kernel.x_edges,
        denominator,
        beta,
        HBARC_EV_ANG,
        np.log(T),
        k,
        used,
    )


@pytest.mark.parametrize("T", [10.0, 17.0, 30.0, 61.0, 90.0])
def test_kernel_rows_match_at_knots_and_between(native_lattice_share, kernel, T):
    native = native_lattice_share.spectrum_host_kernel_at_t
    for rows in (None, np.array([4, 1, 3, 1]), np.empty(0, dtype=np.int64)):
        actual = native(kernel.mass, np.log(kernel.T_keV), rows, np.log(T))
        expected = _kernel_at_T(kernel, T, rows)
        assert actual.shape == expected.shape
        assert actual.dtype == np.float64
        np.testing.assert_allclose(actual, expected, atol=0, rtol=_RTOL)


def test_masks_keep_order_and_duplicate_shells(native_lattice_share, kernel):
    g = np.array([13.0, kernel.g_invang[-1], 1.3, 0.2, 1.3, kernel.g_invang[0], 3.7])
    used = np.array([True, True, True, True, True, True, False])
    k = np.array([0.0, 1.0, 200.0, 1500.0, 4000.0, 100000.0])
    want = _share_profiles(kernel, g, 27.0, k, used)
    rows, got = _native_profiles(native_lattice_share, kernel, g, 27.0, k, used)
    np.testing.assert_array_equal(rows, [1, 2, 4, 5])
    np.testing.assert_array_equal(rows, want[0])
    np.testing.assert_array_equal(got[1], got[2])
    np.testing.assert_array_equal(got[..., -1], 0.0)
    np.testing.assert_allclose(got, want[1], atol=0, rtol=_RTOL)


def test_exact_photon_support_cut_and_centres(native_lattice_share, kernel):
    T = float(kernel.T_keV[0])
    g = kernel.g_invang[[0]]
    _, beta = _kinematics(T)
    theta = np.deg2rad(kernel.theta_deg)
    scales = HBARC_EV_ANG * g * beta / (1.0 - beta * np.cos(theta))
    edge_photons = kernel.x_edges[-1] * scales
    centre = 0.5 * (kernel.x_edges[10] + kernel.x_edges[11])
    k = np.r_[
        np.nextafter(edge_photons, -np.inf),
        edge_photons,
        np.nextafter(edge_photons, np.inf),
        centre * scales,
    ]
    expected = _share_profiles(kernel, g, T, k)
    rows, got = _native_profiles(native_lattice_share, kernel, g, T, k)
    np.testing.assert_array_equal(rows, expected[0])
    np.testing.assert_array_equal(got == 0, expected[1] == 0)
    np.testing.assert_allclose(got, expected[1], atol=0, rtol=_RTOL)
    assert np.diag(got[0, :, : theta.size]).min() > 0.0


def test_outside_grid_and_empty_photons(native_lattice_share, kernel):
    native = native_lattice_share.spectrum_host_kernel_at_t
    for T in (5.0, 100.0):
        assert native(kernel.mass, np.log(kernel.T_keV), None, np.log(T)) is None
        assert (
            _native_profiles(native_lattice_share, kernel, kernel.g_invang, T, np.ones(1)) is None
        )
    for T in np.nextafter(kernel.T_keV[[0, -1]], [-np.inf, np.inf]):
        k = np.array([500.0])
        want = _share_profiles(kernel, kernel.g_invang, T, k)
        got = _native_profiles(native_lattice_share, kernel, kernel.g_invang, T, k)
        if want is None:
            assert got is None
        else:
            np.testing.assert_array_equal(got[0], want[0])
            np.testing.assert_allclose(got[1], want[1], atol=0, rtol=_RTOL)
    mask = np.zeros(kernel.g_invang.size, dtype=bool)
    assert (
        _native_profiles(native_lattice_share, kernel, kernel.g_invang, 30.0, np.ones(1), mask)
        is None
    )
    assert _native_profiles(native_lattice_share, kernel, np.array([0.1]), 30.0, np.ones(1)) is None
    rows, got = _native_profiles(native_lattice_share, kernel, kernel.g_invang, 30.0, np.empty(0))
    np.testing.assert_array_equal(rows, np.arange(kernel.g_invang.size))
    assert got.shape == (kernel.g_invang.size, kernel.theta_deg.size, 0)


def test_qualification_binding_checks_input_shapes(native_lattice_share, kernel):
    native = native_lattice_share.spectrum_host_kernel_at_t
    with pytest.raises(ValueError, match="matching kernel grid"):
        native(kernel.mass, np.log(kernel.T_keV[:1]), None, np.log(30.0))
    with pytest.raises(ValueError, match="rows must index"):
        native(kernel.mass, np.log(kernel.T_keV), np.array([-1]), np.log(30.0))
    with pytest.raises(ValueError, match="mass must be C-contiguous"):
        native(kernel.mass[..., ::-1], np.log(kernel.T_keV), None, np.log(30.0))
    with pytest.raises(ValueError, match="used mask must match"):
        _native_profiles(
            native_lattice_share, kernel, kernel.g_invang, 30.0, np.ones(1), np.ones(1, dtype=bool)
        )


def test_native_misses_stitch_into_the_existing_cache(native_lattice_share, kernel, monkeypatch):
    from pyrite.montecarlo.spectrum import brem_lattice_share

    g = kernel.g_invang
    k = np.linspace(50.0, 8000.0, 71)
    T = 30.25
    expected = _share_profiles(kernel, g, T, k)
    cache = ProfileCache()
    seen = []

    def native_rows(kernel, missing_g, T, k):
        seen.append(missing_g.size)
        return _native_profiles(native_lattice_share, kernel, missing_g, T, k)[1]

    monkeypatch.setattr(brem_lattice_share, "_profile_rows", native_rows)
    first = np.arange(g.size) < 2
    _share_profiles(kernel, g, T, k, first, cache)
    for _ in range(2):
        rows, dens = _share_profiles(kernel, g, T, k, cache=cache)
        np.testing.assert_array_equal(rows, expected[0])
        np.testing.assert_allclose(dens, expected[1], atol=0, rtol=_RTOL)
    assert seen == [2, g.size - 2]
