"""Installed Ferrite wheel qualification of lattice-share interpolation and staging."""

import importlib
import os
from dataclasses import replace
from inspect import isbuiltin

import numpy as np
import pytest

from pyrite._bremslib_table import BremsLibBremsstrahlungTable, solid_angle_integral
from pyrite.materials.crystal import HBARC_EV_ANG
from pyrite.montecarlo.runner import lattice_share as runner_share
from pyrite.montecarlo.spectrum import brem_lattice_share
from pyrite.montecarlo.spectrum.brem_lattice_share import (
    LatticeShareKernel,
    ProfileCache,
    _FerriteShare,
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
    for name in ("kernel_at_t", "share_profiles", "share_integrals", "share_theta_delta"):
        symbol = f"spectrum_host_{name}"
        assert isbuiltin(getattr(extension, symbol, None)), f"Missing compiled binding {symbol}"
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


def test_native_angular_weights_and_correction_order(native_lattice_share, kernel):
    ferrite = _FerriteShare()
    theta = np.linspace(0.0, np.pi, 137)
    ddcs = np.broadcast_to(np.linspace(1.0, 3.0, theta.size), (3, 4, theta.size))
    touched = np.array([True, False, True])
    got = ferrite.integral(theta, ddcs, touched)
    np.testing.assert_array_equal(got[~touched], 0.0)
    np.testing.assert_allclose(got[touched], 8 * np.pi, rtol=_RTOL, atol=0)
    np.testing.assert_allclose(
        got[touched], solid_angle_integral(theta, ddcs[touched]), rtol=_RTOL, atol=0
    )

    delta = np.arange(15, dtype=float).reshape(5, 3)
    query = np.r_[-1.0, kernel.theta_deg, 50.0, 181.0, np.nan]
    expected = np.array([np.interp(query, kernel.theta_deg, col) for col in delta.T])
    np.testing.assert_allclose(
        ferrite.theta_delta(query, kernel.theta_deg, delta), expected, rtol=_RTOL, atol=0
    )


@pytest.fixture
def staging(native_lattice_share, kernel, monkeypatch):
    staged_kernel = replace(kernel, mass=kernel.mass * 1e-14)
    monkeypatch.setattr(runner_share, "_kernel", lambda: staged_kernel)
    monkeypatch.setattr(brem_lattice_share, "_PROFILE_CACHE", ProfileCache())
    calls = []

    def spy(name):
        binding = getattr(native_lattice_share, name)

        def count(*args):
            calls.append((name.removeprefix("spectrum_host_"), args[1].size))
            return binding(*args)

        monkeypatch.setattr(native_lattice_share, name, count)

    for name in ("share_profiles", "share_integrals", "share_theta_delta"):
        spy(f"spectrum_host_{name}")
    return _FerriteShare(), calls


def test_runner_staging_preserves_cache_order_and_table_normalization(staging):
    ferrite, calls = staging
    T = np.array([8.0, 10.0, 25.0, 30.0, 90.0, 100.0])
    kappas = np.array([0.0, 0.02, 0.06, 0.25, 1.0])
    theta = np.deg2rad(np.array([0.0, 10.0, 30.0, 60.0, 83.0, 92.0, 121.0, 180.0]))
    ddcs = np.broadcast_to(np.linspace(1.0, 2.0, theta.size), (T.size, kappas.size, theta.size))
    table = BremsLibBremsstrahlungTable(
        14,
        "Si-key",
        "Si-digest",
        T,
        kappas,
        np.full(T.size, 0.99),
        solid_angle_integral(theta, ddcs),
        theta,
        ddcs,
    )
    tables = {"Si": table, "C": replace(table, atomic_number=6, key="C-key", digest="C-digest")}
    radiator = {"crystal": "silicon", "B_ang2": 0.46}
    hkls = [(1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0)]
    composition = [("C", 0.02), ("Si", 0.049)]

    def stage(hkls, native=None):
        return runner_share._corrected_tables(
            radiator, hkls, composition, tables, 10.0, _ferrite=native
        )

    expected, expected_records, expected_shells = stage(hkls)
    stage(hkls[:2], ferrite)
    assert [size for name, size in calls if name == "share_profiles"] == [2] * 4
    calls.clear()
    for fresh_rows in ([2] * 4, []):
        got, records, shells = stage(hkls, ferrite)
        assert [size for name, size in calls if name == "share_profiles"] == fresh_rows
        assert sum(name == "share_theta_delta" for name, _ in calls) == 8
        assert sum(name == "share_integrals" for name, _ in calls) == 4
        assert list(got) == list(tables)
        assert shells == expected_shells == len(hkls)
        for element, record, expected_record in zip(
            ("C", "Si"), records, expected_records, strict=True
        ):
            assert record["element"] == expected_record["element"] == element
            assert record["clamped_nodes"] == expected_record["clamped_nodes"]
            assert record["removed_fraction"] == pytest.approx(
                expected_record["removed_fraction"], abs=_RTOL
            )
            actual, want = got[element], expected[element]
            assert actual.key == want.key and actual.digest == want.digest
            np.testing.assert_array_equal(actual.scaled_ddcs_mb_sr[[0, -1]], ddcs[[0, -1]])
            assert np.any(actual.scaled_ddcs_mb_sr[1:-1] < ddcs[1:-1])
            np.testing.assert_allclose(
                actual.scaled_ddcs_mb_sr, want.scaled_ddcs_mb_sr, rtol=_RTOL, atol=0
            )
            np.testing.assert_allclose(
                actual.scaled_sdcs_mb, want.scaled_sdcs_mb, rtol=_RTOL, atol=0
            )
            np.testing.assert_allclose(
                actual.scaled_sdcs_mb,
                solid_angle_integral(theta, actual.scaled_ddcs_mb_sr),
                rtol=_RTOL,
                atol=0,
            )
        calls.clear()


def test_runner_isotropic_staging_and_subtraction(staging):
    ferrite, calls = staging
    args = ({"crystal": "silicon", "B_ang2": 0.46}, [(1, 1, 1), (2, 2, 0)], [("Si", 0.049)], 30.0)
    want, _ = runner_share._isotropic_shares(*args)
    got, _ = runner_share._isotropic_shares(*args, _ferrite=ferrite)
    k = np.array([200.0, 700.0, 1500.0, 100000.0])
    expected = want["Si"].sigma_nodes(k)
    actual = got["Si"].sigma_nodes(k)
    assert any(name == "share_profiles" for name, _ in calls)
    assert sum(name == "share_integrals" for name, _ in calls) == actual.shape[0]
    assert not actual.flags.writeable
    assert actual[:, :2].max() > 0
    np.testing.assert_array_equal(actual[:, -1], 0.0)
    np.testing.assert_allclose(actual, expected, rtol=_RTOL, atol=0)
    calls.clear()
    assert got["Si"].sigma_nodes(k) is actual
    T = np.array([25.0, 40.0])
    dsig = np.full((2, k.size), actual.max())
    reduced = brem_lattice_share.without_isotropic_share(dsig, got["Si"], T, k, np)
    ref = brem_lattice_share.without_isotropic_share(dsig, want["Si"], T, k, np)
    assert not calls
    np.testing.assert_array_equal(reduced[0], dsig[0])
    np.testing.assert_allclose(reduced[1], ref[1], rtol=_RTOL, atol=0)
