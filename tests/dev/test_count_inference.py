"""The downloadable exposure example uses only the cached count prediction."""

import numpy as np
import pytest

from docs.examples.count_inference import INJECTED_SCALE, fit_exposure, synthetic_pair


@pytest.mark.parametrize(
    ("expected", "observed", "message"),
    [
        ([[1, 2]], [[1], [2]], "matching 2-D"),
        ([[0]], [[0]], "positive total"),
        ([[-1, 2]], [[0, 1]], "nonnegative"),
        ([[np.nan]], [[0]], "finite"),
        ([[1j]], [[0]], "real"),
        ([[1]], [[0.5]], "integers"),
        ([[1]], [[2**63]], "int64"),
        ([[1]], [[-1]], "nonnegative"),
        ([[0, 1]], [[1, 0]], "zero expected"),
    ],
)
def test_incompatible_count_images_are_refused(expected, observed, message):
    with pytest.raises(ValueError, match=message):
        fit_exposure(expected, observed)


def test_fixed_prediction_and_observation_are_separate():
    expected, observed = synthetic_pair()
    assert expected.shape == observed.shape == (16, 16)
    # Using the cached realization would inject a second layer of counting noise.
    assert np.any(expected != np.floor(expected))
    assert observed.dtype.kind in "iu"
    assert not np.shares_memory(expected, observed)
    np.testing.assert_array_equal(observed, synthetic_pair()[1])


@pytest.mark.slow
@pytest.mark.parametrize("empty", [False, True])
def test_pymc_recovers_the_conjugate_exposure_posterior(empty):
    pytest.importorskip("pymc")
    if empty:
        expected, observed = np.array([[0.0, 2.0]]), np.array([[0, 0]])
    else:
        expected, observed = synthetic_pair()
    draws = fit_exposure(expected, observed)
    shape, rate = 2 + observed.sum(), 2 + expected.sum()
    sd = np.sqrt(shape) / rate
    # A tenth of one posterior SD allows four Monte Carlo standard errors
    # at 1600 effective draws out of 8000. Test spread as well as location.
    assert draws.mean() == pytest.approx(shape / rate, abs=0.1 * sd)
    assert draws.std() == pytest.approx(sd, rel=0.1)
    if not empty:
        low, high = np.quantile(draws, [0.025, 0.975])
        assert low < INJECTED_SCALE < high
