"""Weighted flight estimator contracts. No physical multiplicity assumption."""

import numpy as np
import pytest

from checks.cxr_flight_sampling_411 import draw, select, sphere


def test_positive_full_sphere_rule():
    directions, omega = sphere(4)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1)
    assert omega.sum() == pytest.approx(4 * np.pi)
    assert np.all(omega > 0)
    np.testing.assert_allclose(omega @ directions, 0, atol=1e-14)


def test_joint_histogram_and_roulette_skip_before_scoring():
    # Conditional on survival, direction probabilities 1/4, 3/4.
    # Every retained mark weighs 4 * 4 / 0.5 = 32.
    bins = np.array([[1.0, 3.0], [4.0, 0.0]])
    calls = []

    def evaluate(j):
        calls.append(j)
        return bins[j]

    def sample(i):
        return draw(i, [0, 1], [1, 3], evaluate, 411, survival=0.5)

    count = 8192
    records = [sample(i) for i in range(count)]
    hist = np.zeros_like(bins)
    for record in records:
        if record:
            j, k, w = record
            assert w == 32
            hist[j, k] += w
    assert len(calls) == hist.sum() / 32 < count
    target = bins * np.array([[1], [3]])
    # Six marginal binomial standard errors, with forbidden bins exact.
    assert np.all(abs(hist / count - target) <= 6 * np.sqrt(target * (32 - target) / count))
    assert records[:32][::-1] == [sample(i) for i in reversed(range(32))]


def test_empty_and_invalid_marks():
    assert draw(0, [0], [1], lambda _: [0], 411) is None
    for bad in (-1, np.inf, np.nan):
        with pytest.raises(ValueError, match="intensity"):
            draw(0, [0], [1], lambda _, value=bad: [value], 411)
        with pytest.raises(ValueError, match="solid angles"):
            draw(0, [0], [bad], lambda _: [1], 411)
        with pytest.raises(ValueError, match="survival"):
            draw(0, [0], [1], lambda _: [1], 411, survival=bad)


def test_reject_substeps_and_incomplete_prefix():
    rows = dict(Ne=1, L_ang=np.ones(2), flight_id=np.array([0, 1]), substep_id=np.array([0, 0]))
    for patch in (dict(substep_id=np.array([0, 1])), dict(flight_id=np.array([0, 2])), dict(Ne=2)):
        with pytest.raises(ValueError, match="unsplit"):
            select(rows | patch, slice(1))
