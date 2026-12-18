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


def _single_layer():
    return dict(
        spectrum_launches=256,
        launches=256,
        escape_geometry={"single": 256},
        threads=128,
        row_tile=65536,
        node_split=1,
        reciprocal=True,
        refusals={},
        p0_launches=0,
        p0_attenuation=False,
        p0_coefficients="",
        mixed_cells=False,
        mixed_attenuation=False,
        compound_launches=0,
        reduce_launches=0,
    )


def test_fp64_contains_extreme_rounding_and_zero_omission():
    retained = np.array([1.0, 2.0])
    bound = np.array([1.0e-9, 0.0])
    # Worst directed relative errors at every stage in opposite directions.
    u = np.finfo(float).eps / 2
    gamma = 778 * u / (1 - 778 * u)
    for sign in (-1, 1):
        p = retained * (1 + sign * gamma)
        lo, hi = _CHECK["fp64_box"](p, bound, _single_layer())
        for dropped in (0, bound):
            analog = (retained + dropped) * (1 - sign * gamma)
            assert np.all((lo <= analog) & (analog <= hi))


@pytest.mark.parametrize(
    "change",
    [
        {"node_split": 2},
        {"threads": 64},
        {"mixed_attenuation": True},
        {"p0_launches": 1},
        {"refusals": {"empty_population": 1}},
        {"spectrum_launches": 257, "launches": 257, "escape_geometry": {"single": 257}},
    ],
)
def test_fp64_rejects_uncovered_dispatch(change):
    with pytest.raises(ValueError, match="unadmitted FP64 dispatch"):
        _CHECK["fp64_box"](np.ones(1), np.zeros(1), _single_layer() | change)


def test_timing_gate_uses_paired_auto_requests():
    rows = [
        dict(order=order, A={"seconds": 10.0}, F={"seconds": 20.0}, P={"seconds": 9.0})
        for order in ["APF", "PFA", "FAP", "PAF", "AFP", "FPA", "APF", "PFA"]
    ]
    rows[0]["P"]["seconds"] = 11.0
    assert _CHECK["timing"](rows)["timing_pass"]
    rows[1]["P"]["seconds"] = 11.0
    assert not _CHECK["timing"](rows)["timing_pass"]
    with pytest.raises(ValueError, match="unexpected timing order"):
        _CHECK["timing"](rows[1:])
