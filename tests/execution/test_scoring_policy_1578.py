"""Staged workers refuse a continuum-scoring policy other than the submitter's (#1578).

A worker scores under its own ``PYRITE_BREM_FP64_FUSED`` /
``PYRITE_BREM_ZERO_SHARE``. Every staged plan records the submitter's request
and every worker entry checks it before reading inputs, so a run never
silently scores some cases under a different policy than it reports.
"""

import json

import pytest

from pyrite.execution import dask, dask_shards, slurm_worker
from pyrite.execution._scoring_policy import (
    PLAN_KEY,
    requested_scoring_policy,
    require_scoring_policy,
)


@pytest.fixture(autouse=True)
def _unset(monkeypatch):
    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED", raising=False)
    monkeypatch.delenv("PYRITE_BREM_ZERO_SHARE", raising=False)


def test_requested_policy_follows_the_process_environment(monkeypatch):
    assert requested_scoring_policy() == {"brem_fp64_fused": "auto", "brem_zero_share": True}
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", " Portable ")
    monkeypatch.setenv("PYRITE_BREM_ZERO_SHARE", "0")
    assert requested_scoring_policy() == {"brem_fp64_fused": "portable", "brem_zero_share": False}


@pytest.mark.parametrize("plan", [{}, {PLAN_KEY: None}], ids=["absent", "null"])
def test_a_plan_without_a_recorded_policy_is_refused(plan):
    with pytest.raises(RuntimeError, match="differs from the submitter's None"):
        require_scoring_policy(plan)


def _submitted_plan(monkeypatch, tmp_path, fmt, **extra):
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "portable")
    plan = {"format": fmt, PLAN_KEY: requested_scoring_policy(), **extra}
    monkeypatch.delenv("PYRITE_BREM_FP64_FUSED")  # the worker's own environment
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")


ENTRIES = {
    "dask": (
        "pyrite.dask.v1",
        {"tasks": 1},
        lambda root: dask._worker_run_unit(str(root), 0),
    ),
    "dask-shards": (
        dask_shards._PLAN_FORMAT,
        {"cases": [{}]},
        lambda root: dask_shards._staged(str(root), 0),
    ),
    "slurm": (
        "pyrite.slurm-array.v1",
        {"tasks": 1},
        lambda root: slurm_worker.execute_unit(root, 0),
    ),
}


@pytest.mark.parametrize("entry", ENTRIES)
def test_every_worker_entry_refuses_a_different_policy_before_reading_inputs(
    entry, monkeypatch, tmp_path
):
    fmt, extra, run = ENTRIES[entry]
    _submitted_plan(monkeypatch, tmp_path, fmt, **extra)
    # No inputs are staged: reaching them would raise a different error.
    with pytest.raises(RuntimeError, match=r"submitter's \{'brem_fp64_fused': 'portable'"):
        run(tmp_path)


def test_scattered_selection_worker_refuses_a_different_policy():
    policy = {**requested_scoring_policy(), "brem_zero_share": False}
    with pytest.raises(RuntimeError, match="differs from the submitter"):
        dask_shards._selection_part(None, None, None, None, None, policy)
