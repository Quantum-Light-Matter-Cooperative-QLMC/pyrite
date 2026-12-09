"""Observed work ratios and admission of required observables."""

import pytest

from pyrite.montecarlo.runner.adaptive_report import work_attribution


def _requirement(**changes):
    return {
        "population": "lines",
        "uncertainty": 0.2,
        "remaining_allowance": 0.1,
        "variance_statistic": 0.25,
        "variance_target": 0.05,
        **changes,
    }


def test_work_ratio_attributes_joint_limit_to_its_observable_and_population():
    result = work_attribution(
        {
            "band": _requirement(),
            "yield": _requirement(population="continuum", uncertainty=0.3),
        }
    )
    assert result["observables"]["band"]["ratios"] == {"precision": 4.0, "variance": 5.0}
    assert result["required_work_ratio"] == pytest.approx(9)
    assert result["limiting_observable"] == "yield"
    assert result["limiting_criterion"] == "precision"
    assert result["limiting_population"] == "continuum"


@pytest.mark.parametrize(
    "state", ["missing", "unsupported", "insufficient", "unstable", "numerical_error_limited"]
)
def test_unresolved_work_keeps_known_ratios_and_suppresses_joint_ratio(state):
    result = work_attribution(
        {
            "band": _requirement(),
            "yield": _requirement(precision_state=state),
        }
    )
    assert result["observables"]["band"]["ratios"]["precision"] == 4
    assert result["observables"]["yield"]["states"]["precision"] == state
    assert result["required_work_ratio"] is None
    assert result["limiting_criterion"] is None


def test_missing_and_disabled_are_distinct_in_joint_attribution():
    result = work_attribution(
        {
            "absent": None,
            "yield": _requirement(variance_state="disabled"),
        }
    )
    assert result["observables"]["absent"]["states"]["precision"] == "missing"
    assert result["observables"]["yield"]["states"]["variance"] == "disabled"
    assert result["required_work_ratio"] is None
    single = work_attribution({"yield": _requirement(variance_state="disabled")})
    assert single["required_work_ratio"] == 4


@pytest.mark.parametrize("value", [None, float("inf"), float("nan"), -1.0, True])
def test_unavailable_or_invalid_measurements_leave_joint_work_unresolved(value):
    result = work_attribution({"yield": _requirement(uncertainty=value)})
    assert result["required_work_ratio"] is None
    assert result["observables"]["yield"]["states"]["precision"] == "insufficient"


def test_exhausted_numerical_allowance_has_an_explicit_state():
    result = work_attribution({"yield": _requirement(remaining_allowance=0.0)})
    assert result["required_work_ratio"] is None
    assert result["observables"]["yield"]["states"]["precision"] == "numerical_error_limited"
