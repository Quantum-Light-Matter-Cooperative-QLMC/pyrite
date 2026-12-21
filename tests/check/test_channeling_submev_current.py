"""Depth-dependent 1→0 diagnostic (#585)."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from checks.channeling_submev_current import (
    calculate,
    compare,
    correlation,
    setup,
    weighted_overlap,
)
from checks.channeling_submev_width import response
from checks.channeling_submev_zone import split_zone, states_at, uniform_zone
from pyrite.materials.channeling import planar_profile
from pyrite.materials.crystal import HBARC_EV_ANG, M_E_EV
from pyrite.montecarlo.channeling import longitudinal_kinematics
from pyrite.montecarlo.channeling.emission import LineGroup


def test_coupled_modes_against_independent_boundary_integral():
    # Synthetic example from cr-submev-current-correlation. Complex off-diagonal
    # transfer distinguishes transpose from adjoint and tests the phase sign.
    gaps = np.array([5.0, 7.0])
    velocity = np.array([1, 2j])
    hv = 1973.269804 * 0.86
    k = 1j * np.diag(gaps) / hv + 1e-3 * np.array([[-3, 1j], [-1j, -4]])
    eigenvalues, right = np.linalg.eig(k)
    group = LineGroup(
        np.arange(2), velocity * np.sqrt(gaps), eigenvalues, right, np.linalg.inv(right), hv
    )
    populations = np.array([[0.4, 0.2], [0.35, 0.18], [0.31, 0.16], [0.27, 0.14], [0.23, 0.12]])
    matrix = correlation(group, gaps, populations, 200)
    np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-14)
    # Independent matrix elements printed to eight decimal places.
    assert matrix[0, 1] == pytest.approx(0.25531029 + 0.23568148j, abs=8e-9)
    assert np.linalg.eigvalsh(matrix)[0] == pytest.approx(0.32129609, abs=5e-9)
    # Independent quadrature tolerance 1e-14 plus rounding.
    actual = weighted_overlap(25.0, np.array([1, 2 + 0.1j, 0.1]), 0.8, 0.86, 80, matrix)
    np.testing.assert_allclose(
        actual, [0.254853835826764, 0.081790886746157, 0.014307915947388], rtol=0, atol=2e-14
    )
    with pytest.raises(ValueError, match="entrance"):
        correlation(group, gaps, 0 * populations, 200)


def test_collisionless_diamond_converges_to_coherent_mixture():
    context = setup(scattering=False)
    solver, _, _, gaps = context
    errors = []
    for count in (16, 32, 64):
        matrix, weights, row = calculate(context, 0.002, 10, count, 2)
        assert row["upper_entry"] == pytest.approx(row["upper_exit"], abs=1e-12)
        assert row["mean_current_square_relative"] == pytest.approx(1, abs=1e-12)
        result = compare(response("diamond"), solver.beta0, gaps, weights, matrix, 10, 0.25, 4, 1)
        errors.append(abs(result["film_over_frozen_film"] - 1))
    # Midpoint convergence is second order in depth for this smooth field.
    assert errors[2] < errors[1] / 3 < errors[0] / 9
    assert errors[2] < 1e-4


def test_scattered_diamond_record():
    folder = Path(__file__).resolve().parents[2] / "docs/validation/check-records/channeling-submev"
    record = json.loads((folder / "diamond-current.json").read_text())
    assert record["optical_sha256"] == response("diamond").source_sha256
    assert record["margin_eV"] == 0
    cases = record["cases"]
    assert {row["bloch_cells"] for row in cases} == {16, 32, 64}
    for case in cases:
        assert case["minimum_eigenvalue"] >= -1e-10
        assert sum(case["entry_current_weights"]) == pytest.approx(1)
        assert case["exit_bound"] + case["exit_flux"] == pytest.approx(1, abs=1e-5)
    reference = next(row for row in cases if row["depth_cells"] == 64 and row["thickness_nm"] == 10)
    context = setup()
    matrix, weights, actual = calculate(context, 0.002, 10, 64, 4)
    assert np.linalg.eigvalsh(matrix)[0] > 0
    assert actual["upper_exit"] == pytest.approx(reference["upper_exit"], rel=1e-9)
    assert 0 < actual["upper_exit"] < actual["upper_entry"]
    solver, _, blocks, gaps = context
    np.testing.assert_array_equal(blocks, reference["blocks"])
    # Replay both optical and electronic factors with the same discretization.
    cone = compare(response("diamond"), solver.beta0, gaps, weights, matrix, 10, 0.25, 6, 1)
    expected = next(item for item in reference["cones"] if item["half_angle_rad"] == 0.25)
    for field in ("film", "vacuum", "frozen_film", "frozen_vacuum"):
        assert cone[field] == pytest.approx(expected[field], rel=1e-9)


def test_bound_pair_quadrature_replays_frozen_diamond():
    folder = Path(__file__).resolve().parents[2] / "docs/validation/check-records/channeling-submev"
    record = json.loads((folder / "diamond-zone.json").read_text())
    current = json.loads((folder / "diamond-current.json").read_text())
    optics = response("diamond")
    assert record["optical_sha256"] == optics.source_sha256 == current["optical_sha256"]
    profile = planar_profile("diamond", (1, 1, 1), 293.15, bonding_charge=True)
    gamma, beta = longitudinal_kinematics(500_000)
    sigma = gamma * beta * M_E_EV * current["divergence_rad"] / (HBARC_EV_ANG * profile.g_inv_ang)
    solve = partial(states_at, profile, gamma, 12)

    fitted = split_zone(solve, optics, beta, sigma, 32, 8)
    edge = fitted["barrier_crossing_k_over_g"]
    assert not solve(edge - 1e-8).bound[1]
    assert solve(edge + 1e-8).bound[1]
    assert fitted["zone_fraction"] == pytest.approx(1 - 2 * edge, abs=1e-12)
    assert fitted["upper_entry"] == pytest.approx(record["split_zone"][0]["upper_entry"], abs=1e-9)
    # Compare to the independent lattice entry and frozen LineGroup reduction.
    grid = uniform_zone(solve, optics, beta, sigma, 16)
    ref = next(
        row
        for row in current["cases"]
        if row["bloch_cells"] == 16 and row["thickness_nm"] == 100 and row["depth_cells"] == 256
    )
    assert grid["upper_entry"] == pytest.approx(ref["upper_entry"], abs=1e-8)
    for cone, previous in zip(grid["cones"], ref["cones"][:2], strict=True):
        assert cone["half_angle_rad"] == previous["half_angle_rad"]
        reference = previous["frozen_film"] / previous["frozen_vacuum"]
        assert cone["film_over_vacuum"] == pytest.approx(reference, abs=1e-7)
    assert grid["upper_entry"] > fitted["upper_entry"]
