"""Band row cap is context-local and leaves the default unchanged (#1567)."""

import itertools
import runpy
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_band_batch import (
    DEFAULT_BAND_ROWS,
    band_batch_override,
    band_batch_rows,
    record_band_launch,
    record_band_preparation,
)

_HARNESS = Path(__file__).parents[3] / "checks" / "score_qualification_1567_1568.py"


def _counts(stats):
    return {key: stats[key] for key in ("preparations", "rows", "max_rows", "launches")}


def test_default_and_nested_scope():
    assert band_batch_rows() == 65536
    with band_batch_override(32768) as outer:
        assert band_batch_rows() == 32768
        record_band_preparation(200, None)
        record_band_launch(None)
        with band_batch_override(131072) as inner:
            assert band_batch_rows() == 131072
            record_band_preparation(60000, object())
            record_band_launch(object())
        assert band_batch_rows() == 32768
        record_band_preparation(32768, object())
        record_band_preparation(17, object())
        record_band_launch(object())
    assert band_batch_rows() == 65536
    assert _counts(outer) == {"preparations": 2, "rows": 32785, "max_rows": 32768, "launches": 1}
    assert _counts(inner) == {"preparations": 1, "rows": 60000, "max_rows": 60000, "launches": 1}
    assert outer["entry_pool_bytes"] is outer["peak_pool_bytes"] is None


def test_pool_peak_is_sampled_at_band_launches_only():
    samples = iter([100, 700, 400])
    with band_batch_override(32768, pool_bytes=lambda: next(samples)) as stats:
        record_band_launch(None)  # not a band launch: no sample
        record_band_launch(object())
        record_band_launch(object())
    assert stats["entry_pool_bytes"] == 100
    assert stats["peak_pool_bytes"] == 700
    assert stats["launches"] == 2


@pytest.mark.parametrize("rows", [0, -1, True, 1.5])
def test_invalid_rows(rows):
    with pytest.raises(ValueError, match="positive integer"), band_batch_override(rows):
        pass


def test_stopping_equivalence_flags_changed_decisions():
    harness = runpy.run_path(str(_HARNESS))
    values = np.random.default_rng(3).exponential(size=400)
    (policy,) = harness["stopping_policies"](
        '{"min_histories": 40, "target_rse": 0.08}', values.size
    )
    same = harness["stopping_equivalence"](values, values * (1 + 1e-15), policy)
    assert same["identical_decisions"]
    assert same["reference"]["stop_reason"] == "converged"
    assert same["reference"]["realized_electrons"] < values.size
    assert same["max_statistic_relative_difference"] < 1e-12
    noisy = values.copy()
    noisy[::2] *= 25.0  # inflate the variance: the rule must run longer
    changed = harness["stopping_equivalence"](values, noisy, policy)
    assert not changed["identical_decisions"]


def _fixture(values, budget):
    """A fake device: a band launch above ``budget`` live bytes raises an OOM."""
    from pyrite.montecarlo.spectrum._brem_band_batch import band_batch_rows

    state = {"used": 1000, "limit": None}

    def score():
        rows = band_batch_rows()
        record_band_preparation(rows, object())
        state["used"] += rows
        try:
            if state["limit"] is not None and state["used"] > state["limit"]:
                raise MemoryError("fake device OOM")
            record_band_launch(object())
        finally:
            state["used"] -= rows
        return values.copy()

    @contextmanager
    def pool_limit(limit):
        state["limit"] = limit
        try:
            yield
        finally:
            state["limit"] = None

    return {
        "score": score,
        "metadata": {"fake": True, "budget": budget},
        "pool_bytes": lambda: state["used"],
        "pool_limit": pool_limit,
    }


def test_sweep_records_stopping_and_bounded_oom(tmp_path, monkeypatch):
    import json

    from pyrite.montecarlo import runner

    harness = runpy.run_path(str(_HARNESS))
    monkeypatch.setitem(harness["run_sweep"].__globals__, "ROW_LIMITS", (32768, 131072))
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, MemoryError))
    values = np.random.default_rng(5).exponential(size=300)
    output = tmp_path / "band.json"
    harness["run_sweep"](
        "band",
        _fixture(values, 0),
        output,
        reps=2,
        stopping='[{"min_histories": 30}, {"min_histories": 30, "target_rse": 0.01}]',
        oom_rows=131072,
    )
    report = json.loads(output.read_text())
    assert {arm["name"] for arm in report["arms"]} == {
        f"{rows}-{kind}" for rows, kind in itertools.product((32768, 131072), ("array", "fused"))
    }
    assert [rule["target_rse"] for rule in report["stopping_policies"]] == [0.1, 0.01]
    assert all(rule["identical_decisions"] for arm in report["arms"] for rule in arm["stopping"])
    peaks = {
        arm["name"]: arm["candidate"]["audit"]["batch"]["peak_pool_bytes"] for arm in report["arms"]
    }
    assert peaks["131072-array"] - peaks["32768-array"] == 131072 - 32768
    probe = report["oom_probe"]
    assert probe["candidate_peak_bytes"] - probe["default_peak_bytes"] == 131072 - DEFAULT_BAND_ROWS
    caps = {(cap["rows"], cap["fraction_of_candidate_peak"]): cap for cap in probe["caps"]}
    assert all(cap["override_unwound"] for cap in caps.values())
    # 0.96 of the candidate peak still fits the default arm but not the candidate.
    failed = caps[(131072, 0.96)]
    assert not failed["completed"] and failed["retry_route_recognizes"]
    fitted = caps[(DEFAULT_BAND_ROWS, 0.96)]
    assert fitted["completed"] and fitted["errors"]["max_abs"] == 0.0
    assert fitted["ooms_recovered_inside"] == 0
    assert not caps[(DEFAULT_BAND_ROWS, 0.1)]["completed"]
    assert band_batch_rows() == DEFAULT_BAND_ROWS
