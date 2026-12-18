"""Matched p-mode with a common random phase in both electron sectors."""

from dataclasses import replace

import numpy as np
import pytest

from checks.channeling_submev_match import centred_states, matched_mode
from checks.channeling_submev_scattering import compare, phase_errors, propagate, scattering_step
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics, tds_kernel


@pytest.fixture
def profile():
    return planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)


def test_independent_poisson_shifts(profile):
    # Independent Maxwell solution, direct depth quadrature and Poisson
    # shifts in cr-submev-scattering-overlap. Allow double rounding.
    model = replace(profile, period_ang=2 * np.pi / 3, potential_eV=np.array([0, 2j, 1]))
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=1)
    rates = np.zeros_like(kernel.momentum_kernel)
    rates[1, 1, 1] = rates[2, 0, 0] = 0.001
    kernel = replace(kernel, period_ang=model.period_ang, momentum_kernel=rates)
    power, trace = propagate(model, kernel, 0.8, 2, 70, 0.82 + 0.12j, 0.31, 100, 4)
    assert trace == pytest.approx(1, rel=0, abs=2e-14)
    assert power == pytest.approx(0.00011215624796502802, rel=0, abs=2e-16)


@pytest.mark.parametrize("steps", [1, 7, 32])
@pytest.mark.parametrize("eps", [1.0, 0.82 + 0.12j])
def test_common_phase_cancels(profile, steps, eps):
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=1)
    rates = np.zeros_like(kernel.momentum_kernel)
    rates[0, 1, 1] = 0.1
    kernel = replace(kernel, momentum_kernel=rates)
    gamma, _ = longitudinal_kinematics(500_000)
    k = 0.38 * profile.g_inv_ang
    states = centred_states(profile, gamma, k, 5)
    mode = matched_mode(states, states, 70, eps, 0, 0, 100)
    expected = np.sum(abs(mode[1].sum(axis=0)) ** 2)
    power, trace = propagate(profile, kernel, k, 5, 70, eps, 0, 100, steps)
    assert trace == pytest.approx(1, abs=2e-13, rel=0)
    assert power == pytest.approx(expected, rel=2e-12, abs=0)


def test_screen_preserves_positivity_and_common_history(profile):
    kernel = tds_kernel(profile, 500_000, n_cells=5, max_order=3)
    a = np.arange(9) + 1j
    pair = np.r_[a, 2j * a]
    rho = np.zeros((5, 18, 18), complex)
    rho[0] = np.outer(pair, pair.conj()) / np.vdot(a, a)
    mapped = scattering_step(kernel, 4, 1000)(rho)
    assert np.linalg.eigvalsh(mapped).min() > -1e-14
    block = mapped[:, :9, :9]
    np.testing.assert_allclose(mapped[:, 9:, :9], 2j * block, atol=1e-14)
    assert np.trace(block, axis1=1, axis2=2).sum() == pytest.approx(1, rel=0, abs=1e-14)
    assert np.trace(block[1]).real > 0


def test_zero_scattering_beam(profile):
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=3)
    row = compare(profile, kernel, 6, 4, 32, 0.81 + 0.04j, 0.25)
    assert row["zero_scattering"] == pytest.approx(row["coherent"], rel=1e-12, abs=0)
    assert row["max_trace_error"] < 1e-13


def test_padded_screen_drops_outward_kick(profile):
    # Start at the top order. A symmetric +/-G Poisson walk sends one
    # first-order kick to the opposite edge only on the periodic grid.
    kernel = tds_kernel(profile, 500_000, n_cells=1, max_order=1)
    rates = np.zeros_like(kernel.momentum_kernel)
    rate = 1e-6
    rates[0, 0, 0] = rates[0, 2, 2] = rate
    kernel = replace(kernel, momentum_kernel=rates)
    rho = np.zeros((1, 10, 10), complex)
    rho[0, 4, 4] = 1
    periodic = scattering_step(kernel, 2, 1)(rho)
    cropped = scattering_step(kernel, 2, 1, padding=3)(rho)
    assert periodic[0, 0, 0].real == pytest.approx(rate, abs=3 * rate**2)
    assert abs(cropped[0, 0, 0]) < 1e-14
    assert cropped[0, 3, 3].real == pytest.approx(rate, abs=3 * rate**2)
    assert cropped.trace(axis1=1, axis2=2).real.item() == pytest.approx(1 - rate, abs=3 * rate**2)


def test_free_phase_errors():
    gamma, beta = longitudinal_kinematics(500_000)
    p = gamma * beta * M_E_EV
    px = np.array([0, 0.1 * p, -0.1 * p])
    electron, curvature, mismatch = phase_errors(px, 70, 0, 1000)
    # Rationalize the square-root remainder and free forward difference.
    expected = 1000 / HBARC_EV_ANG * p * 0.1**4 / (2 * (1 + np.sqrt(0.99)) ** 2)
    np.testing.assert_allclose(electron, [0, expected, expected], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(curvature, 0)
    delta = 70 * (2 * gamma * M_E_EV - 70)
    z = np.sqrt(p**2 - px**2)
    exact = delta / (z + np.sqrt(z**2 - delta))
    np.testing.assert_allclose(
        mismatch, 1000 / HBARC_EV_ANG * (exact - 70 / beta), atol=2e-10, rtol=0
    )
    np.testing.assert_array_equal(phase_errors(px, 70, 0, 0), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="propagating"):
        phase_errors(np.array([p]), 70, 0, 1000)


def test_oblique_phase_difference():
    # Rationalize each longitudinal difference to retain the small recoil.
    gamma, beta = longitudinal_kinematics(500_000)
    p = gamma * beta * M_E_EV
    px = p * np.array([-0.15, 0.15])
    q = 70 * np.sin(0.25)
    _, curvature, mismatch = phase_errors(px, 70, 0.25, 1000)
    z = np.sqrt(p**2 - px**2)
    kick = q * (q - 2 * px)
    for loss, error in ((0, curvature), (70, mismatch)):
        delta = loss * (2 * gamma * M_E_EV - loss) + kick
        exact = delta / (z + np.sqrt(z**2 - delta))
        approximate = loss / beta + kick / (2 * p)
        np.testing.assert_allclose(
            error, 1000 / HBARC_EV_ANG * (exact - approximate), atol=2e-10, rtol=0
        )
