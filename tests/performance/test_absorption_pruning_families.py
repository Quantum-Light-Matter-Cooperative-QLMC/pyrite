"""Fixed-prefix omission can bound uncertainty changes without replacing the monitor."""

import json
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from checks import absorption_pruning_families_1939 as family


def _cov(x, y):
    n = len(x)
    return Fraction(
        n * sum(a * b for a, b in zip(x, y, strict=True)) - sum(x) * sum(y), n * n * (n - 1)
    )


@pytest.mark.parametrize("n", [2, 3, 4])
def test_all_binary_allocations_respect_entrywise_limits(n):
    # Every family is a primary, including those with zero in both bands.
    for p, q, d, e in product(product((0, 1), repeat=n), repeat=4):
        f = tuple(a + b for a, b in zip(p, d, strict=True))
        g = tuple(a + b for a, b in zip(q, e, strict=True))
        delta = _cov(f, g) - _cov(p, q)
        means = tuple(Fraction(sum(u), n) for u in (p, q, d, e))
        radius = family.cross_term(*means)
        assert -radius / (n - 1) <= delta <= radius
        # Square the reverse triangle inequality to avoid an inexact square root.
        v, w = _cov(f, f), _cov(p, p)
        assert max(0, v + w - means[2] ** 2) ** 2 <= 4 * v * w


def test_aligned_and_disjoint_families_reach_opposite_endpoints():
    zero, one = (4, 0, 0, 0), (0, 4, 0, 0)
    twice = tuple(2 * x for x in zero)
    radius = family.cross_term(1, 1, 1, 1)
    assert _cov(twice, twice) - _cov(zero, zero) == radius
    assert _cov(twice, tuple(2 * x for x in one)) - _cov(zero, one) == Fraction(-radius, 3)


def test_exact_projection_preserves_small_weight_and_zero_certificate():
    p = np.array([1.0, 2.0])
    c = np.array([2.0**-50, 0.0])
    q = np.array([[1.0, 2.0**-60], [0.0, 0.5]])
    result = family.omission_limits(4, p, c, q)
    assert result["se"] == [2.0**-50, 0.0]
    e = Fraction(786, 2**52)
    s = (1 - e) / (1 - 2 * e)
    z = Fraction(1, 2**50)
    expected = 2 * (1 + Fraction(1, 2**59)) * s * z + z**2
    assert Fraction(result["upper"][0][0]) >= expected
    assert Fraction(result["lower"][0][0]) <= -expected / 3
    assert result["upper"][1][1] == result["lower"][1][1] == 0.0
    assert result["upper"][0][1] == result["upper"][1][0] > 0.0


@pytest.mark.parametrize("n,q", [(1, [[1, 1]]), (2, [[1, -1]]), (2, [[np.inf, 1]]), (2, [[1]])])
def test_invalid_projection_or_population_is_refused(n, q):
    with pytest.raises(ValueError, match="population"):
        family.omission_limits(n, np.ones(2), np.zeros(2), np.array(q, dtype=float))


def test_matrix_uses_one_row_per_primary_including_zeros():
    # The zero row must contribute to centering and to the divisor n(n-1).
    samples = np.array([[3.0, 0.0], [0.0, 6.0], [0.0, 0.0]])
    mean, covariance = family.moments(samples)
    np.testing.assert_array_equal(mean, [1, 2])
    np.testing.assert_array_equal(covariance, [[1, -1], [-1, 4]])
    samples[-1, -1] = -1
    with pytest.raises(ValueError, match="primary"):
        family.moments(samples)


def _fixed_scores():
    # Eight means 10..17 have sample variance 6. Alternating +/-1 around
    # each mean gives an estimated variance of 1/511 for that mean.
    signal = 10.0 + np.arange(8)[:, None] + np.tile([-1, 1], 256)
    return np.repeat(signal[:, :, None], 6, axis=2)


def test_fixed_budget_uses_all_histories_and_six_simultaneous_widths():
    from scipy.stats import t

    scores = _fixed_scores()
    result = family.fixed_group(scores, np.full(6, 4.0))
    assert result["joint_pass"] == [True] * 8
    assert result["coverage"] is None
    band = result["bands"]["total"]
    assert band["calibration"]["variance_calibration_ratio"] == pytest.approx(6 * 511)
    assert band["calibration"]["uncertainty_status"] == "unresolved"
    assert band["leave_one_out"][0] == pytest.approx(511 * 14 / 3)
    first = band["streams"][0]
    assert first["half_width"] == pytest.approx(t.ppf(1 - 0.01 / 12, 511) / np.sqrt(511))
    assert first["guarded_vov"] == pytest.approx(1 / 512)
    assert first["max_share"] == pytest.approx(1 / 512)
    # A sufficiently tight target in one column defeats the joint gate.
    assert family.fixed_group(scores, np.array([4, 4, 2, 4, 4, 4]))["joint_pass"] == [False] * 8


def test_fixed_budget_retains_zero_variance_and_tail_failures_in_the_group():
    scores = _fixed_scores()
    scores[0, :, 2] = 0
    scores[1, :, 2] = 1
    scores[1, -1, 2] += 0.1
    scores[2, :, 2] = 0.1  # The rounded mean can differ from every identical input.
    result = family.fixed_group(scores, np.full(6, 4.0))
    assert result["joint_pass"] == [False] * 3 + [True] * 5
    band = result["bands"]["L"]
    assert band["calibration"]["independent_campaigns"] == 8
    assert band["streams"][0]["half_width"] is None
    assert band["streams"][1]["half_width"] < band["allowance"]
    assert band["streams"][1]["max_share"] > 0.35
    assert band["streams"][2]["mean"] == 0.1
    assert band["streams"][2]["variance_mean"] == 0
    assert band["streams"][2]["half_width"] is None


def test_fixed_budget_refuses_prefixes_incomplete_groups_and_invalid_scales():
    scores = _fixed_scores()
    scales = np.ones(6)
    for incorrect in (scores[:-1], scores[:, :410], scores[:, :, :-1], scores.astype(np.float32)):
        with pytest.raises(ValueError, match="fixed"):
            family.fixed_group(incorrect, scales)
    with pytest.raises(ValueError, match="fixed"):
        family.fixed_group(scores, scales * 0)
    scores[1, -1, 3] = np.nan
    with pytest.raises(ValueError, match="fixed"):
        family.fixed_group(scores, scales)


def test_nominal_moments_round_only_after_centering_and_dividing():
    # The exact mean differs from one by one third of a binary64 spacing.
    # Even rounding that mean to 80-bit precision affects this covariance.
    high = np.nextafter(1.0, 2.0)
    samples = np.array([[1.0, high], [1.0, 1.0], [high, 1.0]])
    mean, covariance = family.moments(samples)
    np.testing.assert_array_equal(mean, [1.0, 1.0])
    scale = Fraction(1, 2**104)
    diagonal, off_diagonal = float(scale / 9), float(-scale / 18)
    np.testing.assert_array_equal(covariance, [[diagonal, off_diagonal], [off_diagonal, diagonal]])


def test_unrepresentable_nominal_covariance_is_refused():
    with pytest.raises(ValueError, match="unrepresentable"):
        family.moments(np.array([[0.0], [1e300]]))


def test_outward_rounding_on_underflow_and_overflow():
    p = np.ones(1)
    c = np.array([np.nextafter(0.0, 1.0)])
    report = family.omission_limits(2, p, c, np.array([[0.5]]))
    assert report["se"] == c.tolist()
    assert report["lower"][0][0] < 0 < report["upper"][0][0]
    with pytest.raises(ValueError, match="unrepresentable"):
        family.omission_limits(2, p, p * 1e-7, np.array([[1e300]]))


def _prefix():
    # The fourth primary is monitored in the first pass, then excluded at the stop.
    samples = np.array([[3.0, 0, 6, 2, 3, 0], [0, 6, 0, 2, 2, 1], [0, 0, 0, 0, 0, 0]])
    data = {"A": samples, "F": samples.copy(), "monitor": np.array([6.0, 0, 0, 9])}
    stats = {"mean": 2.0, "relative_se": 1.0}
    row = {
        "A": {
            "primary_scores": data["monitor"].tolist(),
            "bands": samples.mean(axis=0).tolist(),
            "sampling": {"realized_electrons": 3, "statistics": {"brem": stats}},
        },
        "F": {"bands": samples.mean(axis=0).tolist()},
    }
    return data, row


def test_scores_reconcile_monitor_and_separate_numerical_budgets():
    data, row = _prefix()
    row["A"]["bands"][0] += 9e-7
    row["F"]["bands"][0] += 9e-13
    reports = family.check_scores(data, row, "L")
    for report in reports.values():
        assert report["mean"][2] == 2.0
        assert report["covariance"][2][2] == 4.0
        assert report["covariance"][1][2] == -2.0


def test_block_plans_use_auto_position_and_recorded_offset(tmp_path):
    rounds = {"total": [{"offset": 0, "order": "AFP"}], "L": [{"offset": 11, "order": "PAF"}]}
    trace = [[["final", 4, 8192 + i, 1]] for i in range(6)]
    log = tmp_path / "run.log"

    def write():
        log.write_text(
            "POLICY throughput 16384 0.85 16\n"
            + "".join(f"BLOCKS {json.dumps(record)}\n" for record in trace)
        )

    write()
    assert family.block_plans(tmp_path, rounds) == {0: (16384, trace[0]), 11: (16384, trace[4])}
    trace[5][-1][3] = 2
    write()
    with pytest.raises(ValueError, match="final partitions"):
        family.block_plans(tmp_path, rounds)


def test_throughput_workers_are_bound_to_their_offset_group():
    def files(name):
        return {Path(k): v for k, v in family.WORKER_FILES[name].items()}

    first, second = files("throughput"), files("isolated")
    family.check_worker(first, "throughput", 0)
    family.check_worker(second, "throughput", 30)
    # The single-process replay of the second group failed at offset 33.
    with pytest.raises(ValueError, match="family worker"):
        family.check_worker(first, "throughput", 30)
    with pytest.raises(ValueError, match="family worker"):
        family.check_worker(second, "throughput", 0)
    for path in first:
        with pytest.raises(ValueError, match="family worker"):
            family.check_worker({**second, path: first[path]}, "throughput", 30)


def _aligned():
    data, _ = _prefix()
    for k in "AF":
        data["full_" + k] = np.vstack((data[k], [0, 0, 9, 0, 0, 0]))
    data["retained_F"] = data["F"].copy()
    # Two blocks for the monitor, one for the retained score. The extra
    # columns have room for one but must still use the observed two.
    head = ["monitor", 12, 8192, 2]
    tail = ["final", 6, 8192, 1]
    plan = (16384, [head, head, tail, tail])
    counts = {"monitor": [[12, 8192, 2, 2]] * 2}
    meta = dict(
        n=3, counts=counts, dispatch={}, monitor={"compound_refusals": {"element_count": 2}}
    )
    for arm in "AFR":
        for band in family.study.BANDS:
            key = f"{arm}_{band}"
            used = 1 if arm == "R" else 2
            counts[key] = [[6 * used, 16384, 1, used]]
            meta["dispatch"][key] = {"compound_refusals": {"element_count": used}}
    return data, meta, plan


@pytest.mark.parametrize(
    ("array", "index", "error"),
    [
        ("full_A", (3, 2), "active column"),
        ("full_F", (0, 1), "prefix"),
        ("full_A", (1, 4), "prefix"),
        ("retained_F", (2, 5), "FP64 prefix"),
    ],
)
def test_matched_population_requires_original_suffix_and_both_prefixes(array, index, error):
    data, meta, plan = _aligned()
    family.check_aligned(data, meta, "L", plan)
    data[array][index] += 1
    with pytest.raises(ValueError, match=error):
        family.check_aligned(data, meta, "L", plan)


def test_fixed_budget_detects_paired_difference_after_stopping():
    data, meta, _ = _aligned()
    family.check_population(data, meta, "L")
    data["full_F"][-1, 3] = 1
    with pytest.raises(ValueError, match="paired primary scores"):
        family.check_population(data, meta, "L")


@pytest.mark.parametrize(
    "decision",
    [
        [6, 16384, 1, 2],
        [12, 4096, 3, 2],
        [12, 6143, 2, 2],  # One byte short of supporting the reported block count.
        [12, 16384, 1, 1],
        [12, 16385, 1, 2],
    ],
)
def test_matched_columns_refuse_changed_or_overcommitted_partitions(decision):
    data, meta, plan = _aligned()
    meta["counts"]["F_L"] = [decision]
    with pytest.raises(ValueError, match="electron partition"):
        family.check_aligned(data, meta, "L", plan)
    meta["counts"]["F_L"] = [[12, 16384, 1, 2]]
    meta["dispatch"]["R_soft"]["compound_refusals"]["element_count"] = 2
    with pytest.raises(ValueError, match="call count"):
        family.check_aligned(data, meta, "L", plan)


@pytest.mark.parametrize(("arm", "excess"), [("A", 2e-6), ("F", 2e-12), ("F", np.nan)])
def test_scores_reject_wrong_band_mean(arm, excess):
    data, row = _prefix()
    row[arm]["bands"][0] += excess
    with pytest.raises(ValueError, match="family means"):
        family.check_scores(data, row, "L")


def test_scores_reject_wrong_prefix_even_if_band_means_are_identical():
    data, row = _prefix()
    data["A"] = data["A"][::-1]
    with pytest.raises(ValueError, match="monitor"):
        family.check_scores(data, row, "L")
    data, row = _prefix()
    data["monitor"][-1] = 0.0
    with pytest.raises(ValueError, match="monitor"):
        family.check_scores(data, row, "L")
    data, row = _prefix()
    data["A"] = data["A"][:, :1]
    with pytest.raises(ValueError, match="count"):
        family.check_scores(data, row, "L")


def test_monitor_uncertainty_must_match_active_covariance():
    data, row = _prefix()
    row["A"]["sampling"]["statistics"]["brem"]["relative_se"] = 0.8
    with pytest.raises(ValueError, match="statistics"):
        family.check_scores(data, row, "L")


@pytest.mark.parametrize("arm", ["A", "F"])
def test_paired_columns_reject_permuted_families_with_unchanged_mean(arm):
    data, row = _prefix()
    data[arm][:, 1] = np.roll(data[arm][:, 1], 1)
    with pytest.raises(ValueError, match="paired"):
        family.check_scores(data, row, "L")


@pytest.mark.parametrize(
    "field",
    [
        "p0_launches",
        "mixed_cells",
        "mixed_attenuation",
        "compound_launches",
        "spectrum_launches",
        "refusals",
    ],
)
def test_fp64_requires_unmixed_band_reductions_on_every_column(field):
    info = {
        "launches": 4,
        "scored_rows": 118,
        "band_launches": 4,
        "reduce_launches": 4,
        "escape_geometry": {"single": 4},
        "spectrum_launches": 0,
        "refusals": {},
        "mixed_cells": False,
        "mixed_attenuation": False,
        "compound_launches": 0,
        "p0_launches": 0,
    }
    dispatch = {f"F_{name}": info.copy() for name in family.study.BANDS}
    family.check_reductions(dispatch, "F", 118)
    with pytest.raises(ValueError, match="reduction"):
        family.check_reductions(dispatch, "F", 119)
    dispatch["F_tail"][field] = 1
    with pytest.raises(ValueError, match="reduction"):
        family.check_reductions(dispatch, "F", 118)


def test_changed_last_primary_requires_matched_stricter_mask(tmp_path):
    import json

    data, row = _prefix()
    active = list(family.study.BANDS).index("L")
    row["offset"] = 31
    row["A"]["inputs"] = "same"
    row["F"]["dispatch"] = {"scored_rows": 65546}
    # Mimic a change in a single nonzero parent in a partially filled tile.
    data["A"][0, active] += 1e-10
    with pytest.raises(ValueError, match="paired mask audit"):
        family.check_scores(data, row, "L")
    original = np.zeros((2, 3814), dtype=np.uint8)
    trimmed = original.copy()
    trimmed[-1, 1] = 1
    path = tmp_path / "31.npz"
    np.savez(
        path,
        restricted=data["monitor"][:3],
        retained=data["A"][:, active],
        fp64_full=data["monitor"],
        full_mask=original,
        retained_mask=trimmed,
        restricted_mask=original,
    )
    common = dict(inputs=["a"] * 7, widths=[65536, 10])
    ok = dict(**common, scores="raw")
    witness = dict(full=ok, restricted=ok, retained=dict(**common, scores="changed"))
    meta = {
        "offset": 31,
        "n": 3,
        "rows": 65546,
        "window": "L",
        "identity": "same",
        "sha256": family.file_sha256(path),
        "witness": witness,
    }
    proof = path.with_suffix(".json")
    proof.write_text(json.dumps(meta))
    files = {p.relative_to(tmp_path): family.file_sha256(p) for p in (path, proof)}
    dispatch = dict(row_tile=65536, band_launches=2, p0_attenuation_nodes=1)
    masks = (tmp_path, files, dispatch)
    report = family.check_scores(data, row, "L", masks=masks)
    assert not report["A"]["active_rescore"]["bitwise"]
    assert report["A"]["active_rescore"]["changed_indices"] == [0]
    assert report["A"]["active_rescore"]["mask_changes"] == 1
    # Never replace the measured family covariance with the stopped scalar.
    assert report["A"]["mean"][active] > 2
    dispatch["p0_attenuation_nodes"] += 1
    with pytest.raises(ValueError, match="shallow-node"):
        family.check_scores(data, row, "L", masks=masks)
    dispatch["p0_attenuation_nodes"] -= 1
    witness["retained"]["inputs"] = ["other"] * 7
    proof.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="score digests"):
        family.check_scores(data, row, "L", masks=masks)


@pytest.mark.parametrize("wrong", ["earlier", "deeper", "unrecovered", "nonbinary"])
def test_mask_audit_accepts_only_restoring_the_shortened_tile(wrong):
    full = np.zeros((2, 3814), dtype=np.uint8)
    kept, restored = full.copy(), full.copy()
    kept[-1, 2] = 1
    if wrong == "earlier":
        kept[0, 1] = 1
    if wrong == "deeper":
        full[-1, 0] = restored[-1, 0] = 1
    if wrong == "unrecovered":
        restored[-1, 2] = 1
    if wrong == "nonbinary":
        kept[-1, 1] = 2
    with pytest.raises(ValueError, match="shallow-node"):
        family.mask_changes(
            dict(full_mask=full, retained_mask=kept, restricted_mask=restored),
            2,
            np.count_nonzero(kept),
        )
