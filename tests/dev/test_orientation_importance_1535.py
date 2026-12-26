"""Frozen-panel checks for the joint orientation proposal."""

import numpy as np
import pytest

from tests.helpers import host_backend_only


def test_joint_cells_cover_roll_and_both_tilt_relations():
    from checks.orientation_importance_1535 import cells

    draws = np.array([[0.02, 0.3, 0.8], [0.7, 0.8, 0.7], [0.91, 0.9, 0.1]])
    bank, native = cells(draws)
    np.testing.assert_allclose(bank[np.arange(3), native], draws, rtol=1e-15)
    for i, rows in enumerate(bank):
        np.testing.assert_array_equal((4 * rows[:, 0]).astype(int), np.repeat(np.arange(4), 2))
        np.testing.assert_array_equal((rows[:, 1] < 0.5) != (rows[:, 2] < 0.5), [0, 1] * 4)
        np.testing.assert_allclose(rows[:, 1], draws[i, 1])
        np.testing.assert_allclose(rows[:, 2] % 0.5, draws[i, 2] % 0.5)


def test_conditional_variance_uses_complete_parent_once():
    from checks.orientation_importance_1535 import compare

    # Calibration has no support in cell 0. The held-out population includes
    # both a zero contributor and a parent contributing only in that cell.
    result = compare(np.array([[0.0, 1.0], [0.0, 1.0]]), np.array([[2.0, 0.0], [0.0, 0.0]]))
    assert result["probability"] == pytest.approx([0.05, 0.95])
    assert result["mean_mass"] == pytest.approx(0.5)
    # Selected estimate is 10 with probability .05 and otherwise zero.
    assert result["proposal_variance"] == pytest.approx(4.75)
    assert result["uniform_variance"] == pytest.approx(0.25)


@host_backend_only("frozen CPU transport and float64 mass reconstruction")
def test_native_cells_reconstruct_joint_screen_with_copies():
    from checks.orientation_importance_1535 import panel

    sample = panel(30, 16, 1)
    assert sample["copies"] > 0
    masses = np.asarray(sample["mass"])
    assert masses.shape == (16, 8)
    assert np.any(masses[:, 0] != masses[:, 1])  # change only the tilt relation
    assert np.any(masses[:, 0] != masses[:, 2])  # change only the roll quarter
    np.testing.assert_allclose(
        masses[np.arange(16), sample["native_cell"]], sample["native_mass"], rtol=1e-12, atol=0
    )
