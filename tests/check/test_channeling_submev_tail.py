"""Independent limits for the diamond transfer budget."""

import numpy as np
import pytest

from checks.channeling_submev_joint import transfer_bins
from checks.channeling_submev_tail import aperture, integrate, weighted_kick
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


@pytest.mark.parametrize("h, spacing, count", [(9, 4, 16), (13, 128 / 17, 13), (17, 128 / 17, 17)])
def test_projected_depth_matches_joint_zero_harmonic(h, spacing, count):
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=h)
    depth = (
        1000
        * np.trace(sum(transfer_bins(profile, kernel, spacing, count)), axis1=1, axis2=2).real.sum()
    )
    gamma, beta = longitudinal_kinematics(500_000)
    step = profile.g_inv_ang / 3
    polar = integrate(
        gamma * beta * M_E_EV / HBARC_EV_ANG,
        beta,
        _transverse_covariances(profile)["C"][0],
        1000 * _site_densities(profile, 0)["C"][0].real,
        (3 * h + 0.5) * step,
        (3 * h + 2.5) * step,
        spacing * count,
        UNIT,
        16,
    )
    # Allow for the two-node Cartesian x bins and polar aperture quadrature.
    assert depth == pytest.approx(polar["projected"]["retained"], abs=1e-7)


def test_weighted_kick_isotropic_sphere():
    # Saturated diffuse factor. Subtract the solid angle of a rectangle
    # by integrating its projected area / cos(theta) in Cartesian coordinates.
    from scipy.integrate import dblquad

    dcs = np.array([0, 0.001, 1]), np.ones(3)
    sides = (0.2, 0.4, 0.5)

    def signed(x, y):
        if not x and not y:
            return 2
        assert x < -0.2 or x > 0.4 or y > 0.5
        assert x * x + y * y < 0.8**2
        return 3 if x > 0 else 1

    result = weighted_kick(1, 1e6, 1, sides, dcs, [(1, 0, 0), (0.8, 0, 0)], signed, 16)
    for label, x, delta in (("minus", 0.2, -0.5), ("plus", 0.4, 0.5)):
        rectangle, _ = dblquad(lambda y, x: 1 / np.sqrt(1 - x * x - y * y), 0, x, -0.5, 0.5)
        row = result[label]
        assert row["excluded"] == pytest.approx(0.6 * np.pi, abs=1e-12)
        assert row["admitted"] == pytest.approx(0.4 * np.pi - rectangle, abs=1e-12)
        assert row["relative_change"] == pytest.approx(delta * row["admitted"], abs=1e-12)


def test_weighted_kick_constant_and_frozen_limits():
    dcs = np.array([0, 0.001, 1]), np.ones(3)
    for variance in (0, 1):
        result = weighted_kick(
            1, variance, 1, (0.4, 0.4, 0.5), dcs, [(1, -0.1, 0.1)], lambda x, y: 3, 8
        )
        assert result["plus"] == result["minus"]
        assert result["plus"]["relative_change"] == 0
        for key in ("admitted", "excluded"):
            assert (result["plus"][key] > 0) == bool(variance)


def test_projected_density_phase_and_positivity():
    from checks.channeling_submev_scattering import density_jump

    # n(x) = 2 - sin(gx), integrate independently on a periodic grid.
    phase = np.arange(16) * (2 * np.pi / 16)
    wave = np.exp(1j * np.outer(phase, [-1, 0, 1]))
    expected = wave.conj().T @ ((2 - np.sin(phase))[:, None] * wave) / 32
    jump = density_jump(np.array([2, 0.5j, 0]), 1)
    np.testing.assert_allclose(jump @ jump, expected, atol=3e-15, rtol=0)
    assert np.linalg.eigvalsh(jump).min() > 0
    with pytest.raises(ValueError, match="negative projected"):
        density_jump(np.array([1, 2, 0]), 1)
    with pytest.raises(ValueError, match="all density"):
        density_jump(np.array([1, 0]), 1)


def test_local_uniform_limit():
    from dataclasses import replace

    from checks.channeling_submev_scattering import local_response, single_kick

    model = planar_profile("diamond", (1, 1, 1))
    uniform = replace(model, nuclear_density=np.array([3, 0, 0, 0, 0]))
    args = (uniform, 1, 2, 0.81 + 0.04j, 0.25)
    change, rate = local_response(*args, 8)
    assert rate == pytest.approx(1, abs=1e-13, rel=0)
    assert abs(change(0, 0)) < 1e-14
    base = np.trapezoid(single_kick(*args, 0, 0, 8))
    shifted = np.trapezoid(single_kick(*args, -40, 80, 8))
    assert change(-40, 80) == pytest.approx(shifted / base - 1, abs=1e-13, rel=0)


def test_local_free_electron():
    from dataclasses import replace

    from checks.channeling_submev_scattering import local_response

    model = planar_profile("diamond", (1, 1, 1))
    free = replace(model, potential_eV=np.zeros_like(model.potential_eV))
    with pytest.raises(ValueError, match="nonzero baseline"):
        local_response(free, 1, 2, 1, 0.25, 8)
    # A free plane wave samples the cell mean, even for nonuniform nuclei.
    _, rate = local_response(free, 1, 2, 0.81 + 0.04j, 0.25, 8)
    assert rate == pytest.approx(1, abs=1e-13, rel=0)


def test_local_kick_scalar_reference():
    # Independent three-order free-wave calculation in cr-submev-local-kick.
    # Allow for cancellation in the subtraction of MeV longitudinal energies.
    from dataclasses import replace

    from checks.channeling_submev_scattering import local_response

    profile = replace(
        planar_profile("diamond", (1, 1, 1)),
        period_ang=2 * np.pi / 3,
        nuclear_density=np.array([1, 0.3j, 0]),
        potential_eV=np.zeros(3, complex),
    )
    change, _ = local_response(profile, 0.8, 1, 0.82 + 0.12j, 0.31, 8)
    np.testing.assert_allclose(
        [change(0, 0), change(2.3, -8.4)], [-0.00004124220939, -0.01745769763], atol=1e-9, rtol=0
    )
