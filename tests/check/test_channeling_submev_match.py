"""Limiting cases for the matched all-band film current (#585)."""

from dataclasses import replace

import numpy as np
import pytest

from checks.channeling_submev_match import beam_average, centred_states, cone, matched_mode
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import ALPHA_FS, HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, transverse_states
from pyrite.montecarlo.spectrum.transition_radiation import planar_transition_radiation


@pytest.fixture
def profile():
    return planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)


@pytest.mark.parametrize("eps", [1, 0.81 + 0.04j, 2.1 + 0.3j])
def test_straight_track(profile, eps):
    # The free bilinear is exactly a straight source at the midpoint velocity.
    free = replace(profile, potential_eV=np.zeros_like(profile.potential_eV))
    gamma, beta = longitudinal_kinematics(500_000)
    energy, theta, phi = 70, 0.25, 0.73
    direction = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    k = 0.35 * profile.g_inv_ang
    qx, qy = energy * direction[:2]
    initial = transverse_states(free, gamma, k, 4)
    final = transverse_states(free, gamma, k - qx / HBARC_EV_ANG, 4)
    amplitude = matched_mode(initial, final, energy, eps, theta, phi, 100)
    if eps == 1:
        np.testing.assert_allclose(amplitude, 0, atol=2e-15)
        return
    velocity = [(HBARC_EV_ANG * k - qx / 2) / (gamma * M_E_EV), -qy / (2 * gamma * M_E_EV), beta]
    expected = planar_transition_radiation(energy, direction, velocity, [(eps, 1000)])
    # Classical Fourier current in vacuum, only for this straight-track limit.
    power = np.sum(abs(amplitude.sum(axis=1)) ** 2)
    actual = ALPHA_FS * energy * (1000 / HBARC_EV_ANG) ** 2 * power / (4 * np.pi**2)
    assert actual == pytest.approx(float(expected), rel=1e-11, abs=0)


@pytest.mark.parametrize("at_zero", [False, True])
def test_bulk_dipole_limit(profile, at_zero):
    gamma, beta = longitudinal_kinematics(500_000)
    k = 0.35 * profile.g_inv_ang
    initial = transverse_states(profile, gamma, k, 12)
    # Extrapolate small photon transfer at fixed angle to isolate the
    # leading interband dipole. Check the p-polarized zero at cos(theta)=beta.
    mu = beta if at_zero else np.cos(0.25)
    sine = np.sqrt(1 - mu**2)
    energy = (initial.energies_eV[1] - initial.energies_eV[0]) / (1 - beta * mu)
    q = energy * sine / HBARC_EV_ANG
    px = HBARC_EV_ANG * (k + initial.orders * profile.g_inv_ang)

    def ratio(scale):
        final = transverse_states(profile, gamma, k - scale * q, 12)
        product = final.coefficients[:, 0].conj() * initial.coefficients[:, 1]
        speed = product @ (px - scale * q * HBARC_EV_ANG / 2) / (gamma * M_E_EV)
        return mu - beta * sine * product.sum() / (scale * speed)

    limit = (ratio(0.01) + ratio(-0.01)) / 2
    assert limit == pytest.approx((mu - beta) / (1 - beta * mu), abs=1e-7)


def test_independent_three_order_amplitudes(profile):
    # Direct propagation and field quadrature in cr-submev-transition-current.
    # 96 to 160 nodes changes the reference by <1.3e-15. Allow platform rounding.
    model = replace(profile, period_ang=2 * np.pi / 3, potential_eV=np.array([0, -2j, 1]))
    qx = 70 * np.sin(0.31) * np.cos(0.82) / HBARC_EV_ANG
    initial = transverse_states(model, 2, 0.8, 1)
    final = transverse_states(model, 2, 0.8 - qx, 1)
    actual = matched_mode(initial, final, 70, 0.82 + 0.12j, 0.31, 0.82, 100)
    expected = [
        [
            [
                -3.330574879021723e-05 + 1.644344103219042e-05j,
                5.9449710259182455e-05 + 6.0141120615324564e-05j,
                -5.469173542873351e-05 + 3.302679484115026e-05j,
            ],
            [0j, 0j, 0j],
        ],
        [
            [
                2.8956765391400387e-05 - 1.5298412305875742e-05j,
                -5.304695793296461e-05 - 5.3981534148076854e-05j,
                4.8960862727114126e-05 - 2.973703197398896e-05j,
            ],
            [
                -0.0004244398483916028 - 0.0022621235022282672j,
                0.006018566471594781 + 0.009080025993405976j,
                -0.0012288864254204473 + 0.001135530862121012j,
            ],
        ],
    ]
    np.testing.assert_allclose(actual, expected, atol=2e-14, rtol=0)


@pytest.mark.parametrize("shift", [-2, -1, 0, 1, 2])
def test_centred_basis_at_zone_edge(profile, shift):
    gamma, _ = longitudinal_kinematics(500_000)
    g = profile.g_inv_ang
    # Exact positive half edge and a crossing in both directions.
    for offset in (-1e-6, 0, 1e-6):
        k = (shift + 0.5 + offset) * g
        states = centred_states(profile, gamma, k, 5)
        assert -0.5 * g < states.k_inv_ang <= 0.5 * g
        np.testing.assert_allclose(
            states.k_inv_ang + states.orders * g, k + np.arange(-5, 6) * g, atol=1e-14
        )


@pytest.mark.parametrize("sign", [1, -1])
def test_transfer_across_zone_boundary(profile, sign):
    gamma, _ = longitudinal_kinematics(500_000)
    phi = np.pi if sign == 1 else 0.0
    energy, theta = 70, 0.25
    g = profile.g_inv_ang
    k = sign * 0.499 * g
    kf = k - energy * np.sin(theta) * np.cos(phi) / HBARC_EV_ANG
    initial = centred_states(profile, gamma, k, 6)
    final = centred_states(profile, gamma, kf, 6)
    assert final.orders[6] == sign
    # Ordinary centred-at-zero truncation would couple the wrong rows.
    with pytest.raises(ValueError, match="physical momenta"):
        matched_mode(initial, transverse_states(profile, gamma, kf, 6), energy, 1, theta, phi, 100)
    actual = matched_mode(initial, final, energy, 0.81 + 0.04j, theta, phi, 100)
    # Independently propagate in an unfolded basis using the potential
    # from the initial Hamiltonian with a diagonal kinetic-energy update.
    px = HBARC_EV_ANG * (k + initial.orders * g)
    qx = HBARC_EV_ANG * (k - kf)
    h = (initial.coefficients * initial.energies_eV) @ initial.coefficients.conj().T
    h += np.diag((qx**2 - 2 * px * qx) / (2 * gamma * M_E_EV))
    energies, vectors = np.linalg.eigh(h)
    unfolded = replace(initial, k_inv_ang=kf, energies_eV=energies, coefficients=vectors)
    expected = matched_mode(initial, unfolded, energy, 0.81 + 0.04j, theta, phi, 100)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-14)


def test_beam_average_matches_incident_wave_integral(profile):
    from math import erf

    gamma, beta = longitudinal_kinematics(500_000)
    result = beam_average(profile, 6, 32, 2, 1)
    assert result["incident_mass"] == pytest.approx(erf(6 / np.sqrt(2)), abs=2e-14, rel=0)
    # Integrate explicitly over the physical tilt in radians.
    angles, weights = np.polynomial.legendre.leggauss(32)
    expected = 0.0
    for tilt, weight in zip(0.012 * angles, 0.012 * weights, strict=True):
        k = tilt * gamma * beta * M_E_EV / HBARC_EV_ANG
        states = centred_states(profile, gamma, k, 6)
        density = np.exp(-0.5 * (tilt / 0.002) ** 2) / (0.002 * np.sqrt(2 * np.pi))
        expected += density * weight * cone(states, 70, 1, 0.25, 2)["total"]
    assert result["total"] == pytest.approx(expected, rel=1e-10, abs=0)
