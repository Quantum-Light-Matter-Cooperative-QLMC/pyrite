"""Quasi-static strain/tilt ensemble input (#1340).

Validation: strain-quasi-static-ensemble
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrite.materials.catalog import load_material_catalog
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import CRYSTALS, _orientation_R, reciprocal_g_vector
from pyrite.materials.emission import _sample_g, photon_energies
from pyrite.materials.strain import (
    LatticeStrain,
    LineEnsemble,
    QuasiStaticDistribution,
    line_energy_ensemble,
    strain_lattice,
    strained_catalog,
    strained_planar_profile,
)

SI = "silicon"


@pytest.fixture(scope="module")
def catalog():
    return load_material_catalog(None)


def test_arcsine_nodes_integrate_even_moments_exactly():
    a = 3e-4
    x, w = QuasiStaticDistribution(0.0, a).nodes(4)
    assert w.sum() == pytest.approx(1.0)
    # <x^2> = a^2/2, <x^4> = 3 a^4/8 (exact for degree <= 7).
    assert w @ x**2 == pytest.approx(a**2 / 2, rel=1e-13)
    assert w @ x**4 == pytest.approx(3 * a**4 / 8, rel=1e-13)
    xe, we = QuasiStaticDistribution(0.0, a).nodes(4, even=True)
    assert xe.size == 4 and np.all(xe > 0)
    assert we @ xe**6 == pytest.approx(5 * a**6 / 16, rel=1e-12)  # 8-point accuracy


def test_gaussian_nodes_and_degenerate_limits():
    x, w = QuasiStaticDistribution(1e-3, 2e-4, "gaussian").nodes(5)
    assert w @ x == pytest.approx(1e-3, rel=1e-13)
    assert w @ (x - 1e-3) ** 2 == pytest.approx(4e-8, rel=1e-12)
    x0, w0 = QuasiStaticDistribution(2e-4, 0.0).nodes(9)
    assert x0.tolist() == [2e-4] and w0.tolist() == [1.0]
    with pytest.raises(ValueError, match="zero offset"):
        QuasiStaticDistribution(1e-4, 1e-4).nodes(2, even=True)


def test_isotropic_strain_scales_cell_and_zero_is_identity():
    lattice = CRYSTALS[SI]["lattice"]
    assert strain_lattice(lattice, LatticeStrain(0.0)) == (lattice, 1.0)
    scaled, factor = strain_lattice(lattice, LatticeStrain(1e-3))
    assert scaled["a"] == lattice["a"] * 1.001 and factor == pytest.approx(1.001**3)
    _, g0 = reciprocal_g_vector((2, 2, 0), lattice)
    _, g1 = reciprocal_g_vector((2, 2, 0), scaled)
    assert g0 / g1 == pytest.approx(1.001, rel=1e-14)


def test_biaxial_strain_moves_normal_and_in_plane_spacings():
    lattice = CRYSTALS[SI]["lattice"]
    strain = LatticeStrain.biaxial(1e-3, (0, 0, 1), poisson_ratio=0.28)
    eps_n = -2 * 0.28 / 0.72 * 1e-3
    scaled, factor = strain_lattice(lattice, strain)
    assert factor == pytest.approx(1.001**2 * (1 + eps_n), rel=1e-13)
    for hkl, expected in (((0, 0, 4), 1 + eps_n), ((4, 0, 0), 1.001)):
        _, g0 = reciprocal_g_vector(hkl, lattice)
        _, g1 = reciprocal_g_vector(hkl, scaled)
        assert g0 / g1 == pytest.approx(expected, rel=1e-12)
    assert (scaled["alpha"], scaled["beta"], scaled["gamma"]) == (90.0, 90.0, 90.0)


def test_strained_catalog_and_profile_never_touch_the_registry(catalog):
    before = dict(CRYSTALS[SI])
    copy = strained_catalog(catalog, SI, LatticeStrain(2e-3))
    assert copy.crystals[SI].V_cell == pytest.approx(catalog.crystals[SI].V_cell * 1.002**3)
    assert catalog.crystals[SI].lattice["a"] == before["lattice"]["a"]
    assert strained_catalog(catalog, SI, LatticeStrain(0.0)) is catalog
    strained_planar_profile(SI, (1, 1, 0), LatticeStrain(2e-3))
    assert dict(CRYSTALS[SI]) == before


def test_zero_strain_planar_profile_is_bitwise():
    ref = planar_profile(SI, (1, 1, 0))
    got = strained_planar_profile(SI, (1, 1, 0), LatticeStrain(0.0))
    assert np.array_equal(ref.potential_eV, got.potential_eV)
    assert ref.period_ang == got.period_ang
    strained = strained_planar_profile(SI, (1, 1, 0), LatticeStrain(1e-3))
    assert strained.period_ang / ref.period_ang == pytest.approx(1.001, rel=1e-14)


def _cbs_geometry(catalog, psi_rad):
    """Forward CBS on Si (004), a plane normal to the (440) cut: u.g = g sin(tilt)."""
    g, _ = _sample_g(catalog, SI, (0, 0, 4))
    return {
        "tilt_deg": np.degrees(psi_rad),
        "tilt_azim_deg": float(np.degrees(np.arctan2(g[1], g[0]))),
        "theta_obs_deg": 0.0,
        "hkl": (0, 0, 4),
        "catalog": catalog,
    }


def test_cbs_tilt_shift_matches_analytic_cot_psi(catalog):
    psi, delta = 5e-3, 1e-4
    geometry = _cbs_geometry(catalog, psi)
    shifted = line_energy_ensemble(
        SI, 16.92e6, tilt=QuasiStaticDistribution(delta), recoil=False, **geometry
    )
    exact = np.sin(psi + delta) / np.sin(psi) - 1
    assert shifted.mean_eV / shifted.aligned_eV - 1 == pytest.approx(exact, rel=1e-10)
    assert exact == pytest.approx(delta / np.tan(psi), rel=1e-4)
    # Arcsine ensemble: second moment (dE/dpsi)^2 a^2/2 to first order in a.
    a = 1e-4
    spread = line_energy_ensemble(
        SI, 16.92e6, tilt=QuasiStaticDistribution(0.0, a), recoil=False, **geometry
    )
    assert spread.rms_eV == pytest.approx(
        spread.aligned_eV * a / np.tan(psi) / np.sqrt(2), rel=1e-3
    )


def test_pxr_strain_and_tilt_levers(catalog):
    common = {"theta_obs_deg": 90.0, "hkl": (2, 2, 0), "tilt_deg": 45.0, "catalog": catalog}
    eps = 1e-3
    strained = line_energy_ensemble(
        SI, 16.92e6, strain=QuasiStaticDistribution(eps), recoil=False, **common
    )
    assert strained.mean_eV / strained.aligned_eV == pytest.approx(1 / (1 + eps), rel=1e-12)
    # (220) lies along the (440) cut, so theta_B = 90 deg - tilt_deg.
    for tilt_deg in (45.0, 15.0):
        tilted = line_energy_ensemble(
            SI,
            16.92e6,
            tilt=QuasiStaticDistribution(1e-5),
            recoil=False,
            **{**common, "tilt_deg": tilt_deg},
        )
        slope = (tilted.mean_eV / tilted.aligned_eV - 1) / 1e-5
        assert slope == pytest.approx(-1.0 / np.tan(np.radians(90.0 - tilt_deg)), rel=1e-3)


def _pure_stretch_ratio(catalog, hkl, strain, tilt_deg, azim_deg, crystal=SI):
    """Classical line ratio for ``g -> F^-1 g`` in the unstrained sample frame."""
    spec = catalog.crystals[crystal]
    lattice = spec.lattice
    frame = _orientation_R(lattice, spec.beam_uvw, 0.0, surface_hkl=spec.surface_hkl)
    g, _ = reciprocal_g_vector(hkl, lattice)
    n, _ = reciprocal_g_vector(strain.normal_hkl, lattice)
    n = n / np.linalg.norm(n)
    eps, eps_n = strain.strain, strain.normal_ratio * strain.strain
    deform = (1 + eps) * np.eye(3) + (eps_n - eps) * np.outer(n, n)
    t, a = np.radians(tilt_deg), np.radians(azim_deg)

    def projection(vector):  # beam . g in the sample frame (photon_energies convention)
        v = frame @ vector
        return abs(-np.sin(t) * (np.cos(a) * v[0] + np.sin(a) * v[1]) + np.cos(t) * v[2])

    return projection(np.linalg.solve(deform, g)) / projection(g)


@pytest.mark.parametrize("hkl", [(1, 1, 1), (3, 1, 1)])
def test_biaxial_film_strain_is_a_pure_stretch_in_the_sample_frame(catalog, hkl):
    strain = LatticeStrain.biaxial(1e-3, (4, 4, 0), poisson_ratio=0.28)
    g, _ = _sample_g(catalog, SI, hkl)
    azim = float(np.degrees(np.arctan2(g[1], g[0]))) + 90.0  # first-order roll sensitivity
    ens = line_energy_ensemble(
        SI,
        16.92e6,
        strain=QuasiStaticDistribution(strain.strain),
        strain_mode=strain,
        hkl=hkl,
        tilt_deg=45.0,
        tilt_azim_deg=azim,
        theta_obs_deg=90.0,
        catalog=catalog,
        recoil=False,
    )
    expected = _pure_stretch_ratio(catalog, hkl, strain, 45.0, azim)
    assert ens.mean_eV / ens.aligned_eV == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    ("normal", "hkl", "lever"),
    [
        ((0, 1, 0), (1, 1, 1), 0.2578),
        ((0, 1, 0), (3, 1, 1), -0.5801),
        ((0, 1, 1), (1, 1, 1), -0.9990),
    ],
)
def test_biaxial_in_plane_normal_on_a_reciprocal_axis_cut(catalog, normal, hkl, lever):
    # Diamond (400) cut: the old roll probe could be the cut normal itself (#1340 re-verification).
    strain = LatticeStrain.biaxial(1e-3, normal, poisson_ratio=0.28)
    g, _ = _sample_g(catalog, "diamond", hkl)
    azim = float(np.degrees(np.arctan2(g[1], g[0]))) + 90.0
    ens = line_energy_ensemble(
        "diamond",
        16.92e6,
        strain=QuasiStaticDistribution(strain.strain),
        strain_mode=strain,
        hkl=hkl,
        tilt_deg=45.0,
        tilt_azim_deg=azim,
        theta_obs_deg=90.0,
        catalog=catalog,
        recoil=False,
    )
    ratio = ens.mean_eV / ens.aligned_eV
    assert ratio == pytest.approx(
        _pure_stretch_ratio(catalog, hkl, strain, 45.0, azim, crystal="diamond"), rel=1e-10
    )
    assert (ratio - 1) / strain.strain == pytest.approx(lever, abs=1e-3)


@pytest.mark.parametrize("normal", [(1, 1, 1), (1, 0, 0), (2, 1, 0)])
def test_biaxial_line_ensemble_refuses_a_normal_oblique_to_the_cut(catalog, normal):
    # Neither along nor normal to the (440) cut: the slab normal would rotate.
    # (100) and (210) leave a single roll probe untouched, so the cut itself is checked.
    with pytest.raises(ValueError, match="slab normal"):
        line_energy_ensemble(
            SI,
            16.92e6,
            strain=QuasiStaticDistribution(1e-3),
            strain_mode=LatticeStrain.biaxial(0.0, normal, poisson_ratio=0.28),
            hkl=(2, 2, 0),
            catalog=catalog,
        )


def test_zero_amplitude_ensemble_is_the_aligned_line(catalog):
    common = {"theta_obs_deg": 90.0, "hkl": (2, 2, 0), "tilt_deg": 30.0, "catalog": catalog}
    ens = line_energy_ensemble(
        SI, 9e6, tilt=QuasiStaticDistribution(0.0, 0.0), strain=QuasiStaticDistribution(), **common
    )
    direct = photon_energies(SI, 9e6, tilt_deg=30.0, theta_obs_deg=90.0, hkl=(2, 2, 0))[0]
    assert ens.energies_eV.shape == (1, 1)
    assert ens.mean_eV == ens.aligned_eV == direct
    grid = np.linspace(direct - 50, direct + 50, 2001)
    shape = ens.spectrum(grid, 5.0)
    assert np.trapezoid(shape, grid) == pytest.approx(1.0, rel=1e-6)


def test_ensemble_without_a_resonance_reports_nan():
    ens = LineEnsemble(
        np.zeros(1), np.ones(1), np.zeros(1), np.ones(1), np.full((1, 1), np.nan), np.nan
    )
    assert ens.lost_weight == 1.0
    assert np.isnan(ens.mean_eV) and np.isnan(ens.rms_eV)
    assert np.all(np.isnan(ens.spectrum(np.array([1e3, 2e3]), 5.0)))


@pytest.mark.parametrize("crystal", ["hopg", "mos2"])
def test_basal_biaxial_strain_keeps_uniaxial_thermal_rows(crystal):
    strain = LatticeStrain.biaxial(1e-3, (1, 0, 0), poisson_ratio=0.28)
    strained = strained_planar_profile(crystal, (0, 0, 1), strain)
    ref = planar_profile(crystal, (0, 0, 1))
    assert strained.thermal_projected
    assert strained.period_ang / ref.period_ang == pytest.approx(1.001, rel=1e-12)


def test_strain_validation():
    with pytest.raises(ValueError, match="greater than -1"):
        LatticeStrain(-1.0)
    with pytest.raises(ValueError, match="normal_ratio"):
        LatticeStrain(1e-3, (0, 0, 1))
    with pytest.raises(ValueError, match="needs normal_hkl"):
        LatticeStrain(1e-3, normal_ratio=-0.5)
