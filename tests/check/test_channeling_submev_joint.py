"""Joint thermal transverse transfers in the matched film."""

from dataclasses import replace
from math import factorial

import numpy as np
import pytest

from checks.channeling_submev_joint import (
    joint_generator,
    joint_power,
    partition_bins,
    transfer_bins,
)
from checks.channeling_submev_scattering import _screen, propagate
from pyrite.materials.channeling import planar_profile
from pyrite.montecarlo.channeling import tds_kernel


@pytest.fixture
def profile():
    return planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)


@pytest.mark.parametrize("forward", [True, False])
def test_collapsed_transfer(profile, forward):
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=2)
    bins = transfer_bins(profile, kernel, 4, 3)
    marginal = replace(kernel, momentum_kernel=sum(bins))
    k = 0.35 * profile.g_inv_ang
    expected = propagate(
        profile,
        marginal,
        k,
        4,
        70,
        0.85 + 0.04j,
        0.25,
        100,
        4,
        padding=4,
        recoil_py_eV=0 if forward else None,
    )
    # Zero y kick for forward dispersion. In the quadratic model the
    # common y phase cancels even with kicks (retain the entire walk).
    active = [sum(bins)] if forward else bins
    power, trace = joint_power(
        profile, kernel, active, 4, 14, 4, 4, 4, 0.85 + 0.04j, 0.25, forward=forward
    )
    np.testing.assert_allclose([power.sum(), trace.sum()], expected, rtol=2e-12, atol=0)


def test_cosine_transform(profile):
    # Compare the full x matrices, including off-diagonal harmonics.
    # Nearest-bin cosine averaging has leading error (eta*dq)^2 / 24.
    # Allow twice that plus 2e-4 for the omitted high-q tail.
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=2)
    bins = transfer_bins(profile, kernel, 1, 256)
    for eta in (0, 0.1):
        expected = tds_kernel(
            profile, 500_000, n_cells=3, max_order=2, out_of_plane_ang=eta
        ).momentum_kernel
        actual = sum(b * np.cos(j * eta) for j, b in enumerate(bins))
        assert np.linalg.norm(actual - expected) <= (eta**2 / 12 + 2e-4) * np.linalg.norm(expected)


def test_signed_y_walk(profile):
    # Unit-rate integral 0.01 over the slab. The difference of independent
    # Poisson counts has probabilities exp(-r) I_j(r). Compute the series
    # directly. Beyond five pairs the contribution is below 1e-25.
    kernel = tds_kernel(profile, 500_000, n_cells=1, max_order=1)
    zero = np.zeros_like(kernel.momentum_kernel)
    kick = zero.copy()
    kick[0, 1, 1] = 1e-5
    power, trace = joint_power(profile, kernel, [zero, kick], 12, 6, 2, 2, 4, 0.85 + 0.04j, 0.25)
    expected = []
    for j in range(7):
        term = 0.005**j / factorial(j)
        total = term
        for n in range(1, 6):
            term *= 0.005**2 / (n * (j + n))
            total += term
        expected.append(np.exp(-0.01) * total)
    np.testing.assert_allclose(trace, expected[:0:-1] + expected, rtol=0, atol=3e-14)
    np.testing.assert_allclose(power, power[::-1], rtol=0, atol=1e-16)
    assert power.min() >= -1e-16
    # A pure y kick changes the conditional emission through dispersion.
    assert not np.isclose(power[7] / trace[7], power[6] / trace[6], rtol=1e-5, atol=0)


def test_y_projection(profile):
    kernel = tds_kernel(profile, 500_000, n_cells=1, max_order=1)
    zero = np.zeros_like(kernel.momentum_kernel)
    kick = zero.copy()
    kick[0, 1, 1] = 1e-6
    # Keep only y=0 between the two half screens. Each discards a
    # probability r/2 + O(r^2), without renormalizing the survivors.
    _, trace = joint_power(profile, kernel, [zero, kick], 8, 0, 2, 2, 1, 1, 0.05, y_padding=4)
    assert trace.sum() == pytest.approx(0.999, rel=0, abs=1e-6)


def test_each_event_changes_both_momenta(profile):
    # Every kick changes (x order, y bin) by (±1, ±1). The two parities
    # must agree after any number of events. Independent marginal walks
    # would populate the axes at first order. At mean 0.01, wrapping into
    # the retained square takes at least nine events (<3e-24).
    kernel = tds_kernel(profile, 500_000, n_cells=1, max_order=1)
    zero = np.zeros_like(kernel.momentum_kernel)
    kick = zero.copy()
    kick[0, 0, 0] = kick[0, 2, 2] = 0.005
    generator = joint_generator(kernel, [zero, kick], 11, 11)
    rho = np.zeros((5, 10, 10), complex)
    rho[2, 2, 2] = 1
    mapped = _screen(2, np.exp(generator))(rho)
    probability = np.diagonal(mapped[:, :5, :5], axis1=1, axis2=2).real
    odd = np.indices((5, 5)).sum(axis=0) % 2 == 1
    np.testing.assert_allclose(probability[odd], 0, atol=1e-15)
    # Each diagonal neighbor receives one quarter of the one-event mass.
    # The total probability of three or more events is below 0.01^3/6.
    np.testing.assert_allclose(
        probability[1::2, 1::2], 0.0025 * np.exp(-0.01), rtol=0, atol=0.01**3 / 6
    )


def test_partition_singular_complex_orders():
    # Two retained orders see the same source, a third sees nothing.
    # The independent source lives entirely outside the inner window.
    shared = np.array([1j, 1, 0, 2j, -3])
    outside = np.array([2, 0, 0, 0, 1j])
    a = np.outer(shared, shared.conj())[None]
    b = np.outer(outside, outside.conj())[None]
    predicted, residual = partition_bins([a + b, a + b], 1, 0)
    np.testing.assert_allclose(predicted[0], a, atol=1e-14)
    np.testing.assert_allclose(residual[0], b, atol=1e-14)
    np.testing.assert_array_equal(predicted[1], 0)
    np.testing.assert_array_equal(residual[1], a + b)


def test_partition_independent_orders():
    diagonal = np.diag([1.0, 2.0, 3.0])[None]
    predicted, residual = partition_bins([diagonal], 0, 0)
    np.testing.assert_allclose(predicted[0], np.diag([0, 2, 0])[None])
    np.testing.assert_allclose(residual[0], np.diag([1, 0, 3])[None], atol=1e-15)


def test_partition_common_screen(profile):
    kernel = tds_kernel(profile, 500_000, n_cells=3, max_order=4)
    bins = transfer_bins(profile, kernel, 4, 3)
    channels = partition_bins(bins, 2, 1)
    generators = []
    for channel in channels:
        assert np.linalg.eigvalsh(channel).min() >= -1e-20
        generator = joint_generator(kernel, channel, 13, 9)
        np.testing.assert_allclose(generator[0, 0].diagonal(), 0, atol=1e-19)
        generators.append(generator)
    np.testing.assert_allclose(np.asarray(channels[1])[:2, :, 2:7], 0, atol=1e-20)
    np.testing.assert_allclose(sum(generators), joint_generator(kernel, bins, 13, 9), atol=1e-19)
