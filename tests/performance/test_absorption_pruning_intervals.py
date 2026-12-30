"""Offline #1939 intervals must enclose the full-estimator decision inputs."""

import runpy
from fractions import Fraction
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


def test_fp64_endpoints_enclose_the_exact_padded_formula():
    # One final nextafter can miss the upper endpoint for P=0.7, C=1e-9.
    tiny = np.finfo(float).smallest_subnormal
    p = np.array([0.7, 1.18, 2.0, tiny, 0.0, 0.0])
    c = np.array([1e-9, 1e-13, 0.0, 0.0, tiny, 0.0])
    lo, hi = _CHECK["fp64_box"](p, c, _single_layer())
    g = Fraction(786, 2**52 - 786)
    for x, y, lower, upper in zip(p, c, lo, hi, strict=True):
        assert 0 <= Fraction(lower) <= Fraction(x) * (1 - g) / (1 + g)
        assert Fraction(upper) >= (Fraction(x) / (1 - g) + Fraction(y)) * (1 + g)
    assert lo[-1] == hi[-1] == 0


def test_fp64_endpoints_reject_overflow_and_reduced_precision():
    box = _CHECK["fp64_box"]
    with pytest.raises(ValueError, match="overflow"):
        box(np.array([np.finfo(float).max]), np.zeros(1), _single_layer())
    for x, y in [(np.float32, np.float64), (np.float64, np.float32)]:
        with pytest.raises(ValueError, match="FP64"):
            box(np.ones(1, dtype=x), np.zeros(1, dtype=y), _single_layer())
        with pytest.raises(ValueError, match="invalid partition"):
            _CHECK["check_partition"](
                np.ones(1), np.ones(1, dtype=x), np.zeros(1, dtype=y), np.zeros(1), _single_layer()
            )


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


def test_partition_resolves_contributions_lost_in_subtraction():
    retained = np.array([1.0, 2.0])
    dropped = np.array([1e-20, 0.0])
    full = retained + dropped
    assert np.array_equal(full, retained)
    report = _CHECK["check_partition"](retained, full, dropped, 2 * dropped, _single_layer())
    assert report == {"positive_nodes": 1, "max_ratio": 0.5}


def test_partition_checks_drop_and_reconstruction_separately():
    retained = np.ones(1)
    dropped = np.array([1e-8])
    with pytest.raises(ValueError, match="dropped upper"):
        _CHECK["check_partition"](retained, retained + dropped, dropped, dropped, _single_layer())
    with pytest.raises(ValueError, match="reconstruct"):
        _CHECK["check_partition"](retained, retained, dropped, 2 * dropped, _single_layer())


def test_partition_rejects_rounding_to_the_nominal_boundary():
    p = np.ones(1)
    e = 786 * 2.0**-52
    d = np.array([2.0**-30])
    # D/(1-g) is strictly above D*(1+e) but rounds to it in binary64.
    with pytest.raises(ValueError, match="dropped upper"):
        _CHECK["check_partition"](p, p + d, d, d * (1 + e), _single_layer())

    # At the exact lower boundary for D=0, even a contribution too small
    # to change the rounded P+D puts F outside the reconstruction interval.
    f = p * (1 - 2 * e)
    zero = np.zeros(1)
    _CHECK["check_partition"](p, f, zero, zero, _single_layer())
    d = np.array([2.0**-70])
    with pytest.raises(ValueError, match="reconstruct"):
        _CHECK["check_partition"](p, f, d, 2 * d, _single_layer())


def test_changed_retained_kernel_input_rejected(tmp_path, monkeypatch):
    import json

    audit = _CHECK["audit_terms"]
    monkeypatch.setitem(audit.__globals__, "OFFSETS", (207,))
    logs = {k: {"blocks": [{"terms": ["a"] * 13}]} for k in "PFD"}
    logs["F"]["blocks"][0]["terms"][6] = "b"
    (tmp_path / "207.json").write_text(json.dumps(logs))
    with pytest.raises(ValueError, match="retained inputs differ"):
        audit(tmp_path, [{}], [{}])


def test_disjoint_photon_blocks_bound_per_node_depth():
    dispatch = _single_layer() | dict(
        spectrum_launches=320,
        launches=320,
        escape_geometry={"single": 320},
        scored_rows=320 * 65536,
    )
    verify = _CHECK["check_dispatch"]
    verify(dispatch, [40 * 65536] * 8)
    with pytest.raises(ValueError, match="unadmitted FP64 dispatch"):
        verify(dispatch, [257 * 65536, 63 * 65536])
    with pytest.raises(ValueError, match="launch count"):
        verify(dispatch, [40 * 65536] * 7)


def test_verified_disjoint_blocks_also_apply_to_the_partition_box():
    # Eight disjoint slices of a broad grid. All 320 launches together
    # update any one node at most 40 times.
    sizes = [40 * 65536] * 8
    dispatch = _single_layer() | dict(
        spectrum_launches=320,
        launches=320,
        escape_geometry={"single": 320},
        scored_rows=sum(sizes),
    )
    score = np.ones(8)
    zero = np.zeros(8)
    with pytest.raises(ValueError, match="unadmitted FP64"):
        _CHECK["fp64_box"](score, zero, dispatch)
    report = _CHECK["check_partition"](score, score, zero, zero, dispatch, block_rows=sizes)
    assert report["positive_nodes"] == 0
    with pytest.raises(ValueError, match="unadmitted FP64"):
        _CHECK["fp64_box"](score, zero, dispatch, block_rows=[257 * 65536, 63 * 65536])


@pytest.mark.parametrize("bad", [0, -1, True, 1.25])
def test_fp64_dispatch_refuses_invalid_block_population(bad):
    counts = [bad, 255 * 65536]
    dispatch = _single_layer() | dict(scored_rows=sum(counts))
    with pytest.raises(ValueError, match="positive integer"):
        _CHECK["check_dispatch"](dispatch, counts)
