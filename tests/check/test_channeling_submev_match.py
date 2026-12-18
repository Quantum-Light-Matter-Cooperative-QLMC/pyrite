"""Limiting cases for the matched all-band film current (#585)."""

from dataclasses import replace

import numpy as np
import pytest

from checks.channeling_submev_match import matched_mode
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
