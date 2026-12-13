"""Conditional emission above the BremsLib ceiling. Validation: high-energy-brem-angular"""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport.hard_radiative import (
    _sample_polar,
    build_radiative_partition,
    hard_radiative_photon_at_energy,
    sample_hard_radiative_photon,
)
from pyrite.montecarlo.transport.high_energy_angles import _schiff_ratio, angular_transfer
from pyrite.validation.brem_angular import angular_window_rad, enclosed_angle, gate_tolerance
from pyrite.validation.brem_sources import SeltzerBergerTable
from tests.helpers.bremslib import synthetic_bremslib_arrays


@pytest.fixture
def isotropic():
    arrays = synthetic_bremslib_arrays(np.array([50.0, 100.0]))
    arrays["ddcs_mb_sr"].fill(1)
    return prepare_bremslib_table(arrays, atomic_number=6)


def test_opt_in_photon_keeps_energy_and_momentum(isotropic):
    sb = SeltzerBergerTable(np.array([100.0, 10000.0]), np.array([0.0, 1.0]), np.ones((6, 2, 2)))
    p = build_radiative_partition(
        isotropic, 1e10, 1e3, seltzer_berger=sb, plasma_energy_eV=31.0, radiation_length_ang=9e8
    )
    incoming = np.array([0.6, 0.0, 0.8])
    with pytest.raises(ValueError, match="angular model"):
        hard_radiative_photon_at_energy(p.table, 1e10, 1e9, incoming, 0.3, 0.2)
    photon = sample_hard_radiative_photon(p, incoming, 0.7, 0.3, 0.2, schiff_angles=True)
    assert photon.energy_eV == p.sample_photon_energy(0.7)
    assert photon.energy_eV + photon.electron_energy_eV == pytest.approx(1e10)
    assert np.linalg.norm(photon.direction) == pytest.approx(1.0, abs=1e-14)

    def momentum(t):
        return np.sqrt(t * (t + 2 * 510998.95))

    np.testing.assert_allclose(
        momentum(1e10) * incoming,
        momentum(photon.electron_energy_eV) * photon.electron_direction
        + photon.energy_eV * photon.direction
        + photon.target_momentum_eV_c,
        atol=1e-6,
    )


def test_soft_isotropic_inverse_and_poles(isotropic):
    law = angular_transfer(isotropic, 10000.0, 0.0)

    def doppler(t):
        gamma = 1 + t / 0.51099895
        return gamma + np.sqrt(gamma**2 - 1)

    d = doppler(10000) / doppler(100)
    np.testing.assert_allclose(
        law.density_sr([0, np.pi]) * 4 * np.pi, [d * d, 1 / d**2], rtol=1e-12
    )
    for u in (0.001, 0.5, 0.999):
        a = _sample_polar(law.anchor_rad, law.anchor_density_sr, u)
        assert law.polar_rad(a) == pytest.approx(
            2 * np.arctan2(np.sqrt(u), d * np.sqrt(1 - u)), rel=1e-11
        )


def test_silicon_schiff_ratio():
    # Independent 2BS evaluation at corresponding angles, k/T = 0.8.
    theta = 0.00005025271154489979
    ratio = _schiff_ratio(14, 10000.0, 0.8, theta) / _schiff_ratio(14, 100.0, 0.8, 0.005)
    assert ratio == pytest.approx(1.0795424352177614, rel=1e-12)


@pytest.mark.parametrize("energy", [100.0, 300.0, 1000.0, 10000.0])
def test_full_sphere_and_tip(isotropic, energy):
    law = angular_transfer(isotropic, energy, 0.73)
    theta = law.polar_rad(np.linspace(0, np.pi, 90001))
    integral = np.trapezoid(law.density_sr(theta) * 2 * np.pi * np.sin(theta), theta)
    assert integral == pytest.approx(1.0, abs=5e-6)
    if energy == 100:
        np.testing.assert_allclose(law.density_sr(theta), 1 / (4 * np.pi), rtol=1e-12)
    tip = angular_transfer(isotropic, energy, isotropic.top_reduced_energy[-1])
    np.testing.assert_array_equal(
        angular_transfer(isotropic, energy, 1.0).anchor_density_sr, tip.anchor_density_sr
    )


def test_transfer_bounds(isotropic):
    for energy, x in [(99.0, 0.1), (10001.0, 0.1), (300.0, -1.0), (300.0, 1.1)]:
        with pytest.raises(ValueError, match="anchor <="):
            angular_transfer(isotropic, energy, x)
    with pytest.raises(ValueError, match="angular anchor"):
        angular_transfer(isotropic, 300.0, 0.1, anchor_MeV=30.0)


def test_held_out_bremslib_angles():
    from pyrite.xsgen._errors import TableNotFoundError
    from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

    try:
        tables = load_bremsstrahlung_tables(["Si", "W"])
    except TableNotFoundError as exc:
        pytest.skip(str(exc))
    for table in tables.values():
        # Above 30 MeV only the soft row is independent of 2BS.
        for anchor, energy in [(15.0, 30.0), (30.0, 100.0)]:
            (row,) = np.flatnonzero(np.isclose(table.incident_energy_keV, energy * 1e3))
            theta = np.linspace(0, angular_window_rad(energy), 10001)
            for j, x in enumerate(table.nominal_reduced_energy):
                tolerance = gate_tolerance(table.atomic_number, x) if energy == 30 else None
                if x == 0:
                    tolerance = 0.06
                if tolerance is None:
                    continue
                reference = np.interp(theta, table.theta_rad, table.scaled_ddcs_mb_sr[row, j])
                law = angular_transfer(table, energy, x, anchor_MeV=anchor)
                for q in (0.5, 0.9):
                    predicted = enclosed_angle(theta, law.density_sr(theta), q)
                    assert predicted == pytest.approx(
                        enclosed_angle(theta, reference, q), rel=tolerance
                    )

    # arXiv:1307.6771 Fig. 11 at the soft intercept. Approximate cone
    # fractions read from the elastic-only curves, two percentage point budget.
    law = angular_transfer(tables["Si"], 855 - 0.51099895, 0)
    for mrad, fraction in [(0.21, 0.10), (0.6, 0.41), (1.2, 0.68), (4.0, 0.94)]:
        theta = np.linspace(0, mrad * 1e-3, 10001)
        flux = np.trapezoid(2 * np.pi * np.sin(theta) * law.density_sr(theta), theta)
        assert flux == pytest.approx(fraction, abs=0.02)
