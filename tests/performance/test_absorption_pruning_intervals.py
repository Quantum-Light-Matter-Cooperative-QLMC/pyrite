"""Offline #1939 intervals must enclose the full-estimator decision inputs."""

import runpy
from itertools import product
from pathlib import Path

import numpy as np
import pytest

_CHECK = runpy.run_path(
    str(Path(__file__).parents[2] / "checks/absorption_pruning_intervals_1939.py")
)
enclose = _CHECK["enclose"]
exact = _CHECK["exact"]
node_boxes = _CHECK["node_boxes"]


def test_all_corners_of_nonuniform_realization_box():
    output = np.arange(1.0, 9.0)
    low = output * 0.999
    high = output + 0.002
    row = enclose(output, low, high, 10.0)
    assert row["decision"] == "pass"
    for mask in product((False, True), repeat=8):
        result = exact(output, np.where(mask, low, high), 10.0)
        assert result["decision"] == "pass"
        for key, (left, right) in row["bounds"].items():
            assert left <= result[key] <= right


def test_borderline_precision_requires_full_readback():
    output = np.arange(1.0, 9.0)
    width = exact(output, output, 10.0)["radius"]
    low, high = output - 0.001, output + 0.001
    assert enclose(output, low, high, width)["decision"] == "fallback"
    assert enclose(output, low, high, width / 2)["decision"] == "fail"
    assert enclose(output, low, high, width * 2)["decision"] == "pass"


def test_zero_variance_and_dominant_realization():
    values = np.ones(8)
    assert enclose(values, values, values, 100.0)["decision"] == "fallback"
    values[-1] = 10
    row = enclose(values, values, values, 100.0)
    assert row["gates"] == {"radius": "pass", "guarded_vov": "fail", "max_share": "fail"}
    assert row["decision"] == exact(values, values, 100.0)["decision"] == "fail"


def test_retained_precision_change_can_have_either_sign():
    output = np.array([1.0, 1.0, 0.0])
    analog = np.array([1.0 - 1e-7, 1.0 + 1e-7, 1e-13])
    boxes = node_boxes(output, np.zeros(3))
    low, high = boxes["omission_only"]
    assert np.all((analog < low) | (analog > high))
    low, high = boxes["conditional_node_gate"]
    assert np.all((low <= analog) & (analog <= high))


@pytest.mark.parametrize("bound", [-1.0, np.nan, np.inf, 1e-5])
def test_bad_certificate_refused(bound):
    with pytest.raises(
        ValueError, match=r"invalid score or bound|certificate requires full-score audit"
    ):
        node_boxes(np.ones(1), np.array([bound]))
