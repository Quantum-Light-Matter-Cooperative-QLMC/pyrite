"""Independent limits for the diamond transfer budget."""

import numpy as np
import pytest

from checks.channeling_submev_joint import transfer_bins
from checks.channeling_submev_tail import aperture, integrate
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, tds_kernel
from pyrite.montecarlo.channeling.operators import _site_densities, _transverse_covariances

UNIT = (np.array([0.0, 1.0]), np.ones(2))


def test_asymmetric_ring():
    # Only the negative x cap is excluded at unit radius.
    for sides in ((0.5, 1), (1, 0.5)):
        np.testing.assert_allclose(aperture(np.array([0, 1, 2]), *sides, 1), [1, 2 / 3, 0])


def test_full_sphere():
    # D = 1 - exp(-mu), unit column and isotropic unit cross section.
    row = integrate(1, 0.5, 0.25, 1, 2, 2, 2, UNIT, 16)
    assert row["elsepa"] == row["elsepa_log"]
    data = row["elsepa"]
    assert data["missed"] == 0
    for b, depth, moment in (
        (0.5, data["retained"], data["transport_retained"]),
        (1, data["retained"] + data["backward"], data["transport_total"]),
    ):
        assert depth == pytest.approx(4 * np.pi * (b + np.exp(-b) - 1), abs=1e-13)
        assert moment == pytest.approx(8 * np.pi * (b**2 / 2 + (1 + b) * np.exp(-b) - 1), abs=1e-13)


def test_frozen_sites_and_incomplete_panel():
    args = (1, 0.5, 0, 1, 1, 1, 1)
    assert all(v == 0 for d in integrate(*args, UNIT, 8).values() for v in d.values())
    with pytest.raises(ValueError, match="full increasing"):
        integrate(*args, (np.array([0, 0.9]), UNIT[1]), 8)


def test_projected_depth_matches_joint_zero_harmonic():
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=9)
    depth = 1000 * np.trace(sum(transfer_bins(profile, kernel, 4, 16)), axis1=1, axis2=2).real.sum()
    gamma, beta = longitudinal_kinematics(500_000)
    step = profile.g_inv_ang / 3
    polar = integrate(
        gamma * beta * M_E_EV / HBARC_EV_ANG,
        beta,
        _transverse_covariances(profile)["C"][0],
        1000 * _site_densities(profile, 0)["C"][0].real,
        27.5 * step,
        29.5 * step,
        64,
        UNIT,
        16,
    )
    # Allow for the two-node Cartesian x bins and polar aperture quadrature.
    assert depth == pytest.approx(polar["projected"]["retained"], abs=1e-7)
