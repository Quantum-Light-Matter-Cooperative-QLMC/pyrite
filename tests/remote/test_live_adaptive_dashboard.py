"""Live dashboard telemetry and exact checkpoint pull regressions."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from pyrite._adaptive_progress import adaptive_snapshot
from pyrite.console.dashboard import format_job_status, parse_progress_records
from pyrite.remote import lifecycle, scripts, viewer


def _record(**extra):
    return {
        "material": "hopg",
        "state": "running",
        "activity": "computing",
        "total_cases": 4,
        "cached_cases": 0,
        "completed_new_cases": 1,
        **extra,
    }


def test_adaptive_dashboard_detail_and_invalid_fields():
    record = _record(
        adaptive_progress={
            "populations": {
                "cxr": {
                    "n_electrons": 1000,
                    "relative_se": 0.02,
                    "target_rse": 0.01,
                    "variance_of_variance": 0.3,
                    "effective_sample_size": 120,
                    "passes": {"relative_se": False, "variance_sampling": False},
                    "tail_slope": float("nan"),
                    "shift_over_se": "\x1b[31mBAD",
                }
            },
            "block_histories": 512,
        }
    )
    sections = {"PROGRESS": json.dumps(record)}
    assert "ADAPTIVE STOPPING" not in format_job_status(sections, 0)
    verbose = format_job_status(sections, 1)
    assert "RSE" in verbose and "2.000%" in verbose and "1.000%" in verbose
    assert "VOV" in verbose and "30.000%" in verbose and "ESS" in verbose and "120" in verbose
    assert "Last block" not in verbose
    detailed = format_job_status(sections, 2)
    assert "Last block" in detailed and "512" in detailed and "BAD" not in detailed
    assert "ADAPTIVE STOPPING" not in format_job_status({"PROGRESS": json.dumps(_record())}, 2)
    narrow = format_job_status(sections, 2, width=72)
    assert "METRIC" in narrow and "CXR" in narrow and "2.000%" in narrow
    assert all(len(line) <= 72 for line in narrow.splitlines())


def test_actual_monitor_snapshot_uses_population_specific_policy():
    def scalar(target):
        return SimpleNamespace(
            settings=SimpleNamespace(
                target_rse=target,
                min_histories=100,
                max_histories=1000,
                max_variance_of_variance=0.1,
                max_history_share=0.05,
                min_effective_histories=20,
            ),
            checks=2,
            projected=800,
            next_point=lambda: 500,
            stop_reason=None,
        )

    cxr, brem = scalar(0.01), scalar(0.05)
    monitor = SimpleNamespace(
        cxr=cxr,
        brem=brem,
        settings=SimpleNamespace(decision_growth=0.1, stability_checks=3, stability_fraction=1),
        record=lambda: {"statistics": {"cxr": {"n_electrons": 300}, "brem": {"n_electrons": 200}}},
    )
    plan = SimpleNamespace(floor=128, budget_bytes=2**30, rows_per_electron=4)
    snapshot = adaptive_snapshot(monitor, plan, 256)
    assert snapshot["populations"]["cxr"]["target_rse"] == 0.01
    assert snapshot["populations"]["brem"]["target_rse"] == 0.05
    assert snapshot["block_histories"] == 256


def test_pull_prefers_actual_stems_over_reservation(monkeypatch):
    actual = "hopg@cleo_sub-123456789abc"
    record = _record(checkpoint_stems=[actual, "hbn@cleo_sub-123456789abc", "../bad"])
    assert parse_progress_records(json.dumps(record))["hopg"]["checkpoint_stems"] == [actual]
    monkeypatch.setattr(lifecycle, "resolve_reported_stems", lambda stems: (stems, []))

    def unexpected(*_args):
        raise AssertionError("must not use predicted reservation")

    monkeypatch.setattr(lifecycle, "resolve_job_stems", unexpected)
    calls = []
    monkeypatch.setattr(lifecycle, "pull", lambda stems, **kw: calls.append((stems, kw)))
    viewer._pull_attached_progress("job-1", {"PROGRESS": json.dumps(record)})
    assert calls == [([actual], {"no_sync": True, "_expand_surveys": False})]


def test_written_probe_requires_index(monkeypatch, tmp_path):
    monkeypatch.setattr(scripts.config, "remote_output_path", lambda *_args: str(tmp_path))
    (tmp_path / "hopg").mkdir()
    (tmp_path / "hbn").mkdir()
    (tmp_path / "hbn" / "line.h5").touch()
    command = scripts._written_stems_command(["hopg", "hbn"])
    assert subprocess.check_output(["sh", "-c", command], text=True).splitlines() == [
        "unwritten hopg",
        "written hbn",
    ]


def test_transport_pass_label_reaches_the_dashboard(tmp_path):
    from pyrite._progress import _electron_progress_fields, _write_progress_record

    activity = {
        "transport_electrons_done": 745_136,
        "transport_electrons_total": 914_620,
        "transport_pass": "scoring",
        "transport_pass_index": 3,
    }
    fields = _electron_progress_fields(activity)
    assert fields == activity
    # A pass name never travels without electron counts.
    assert _electron_progress_fields({"transport_pass": "grid", "transport_pass_index": 2}) == {}
    path = tmp_path / "progress.json"
    stopped = {"populations": {"cxr": {"n_electrons": 914_620, "stop_reason": "converged"}}}
    _write_progress_record(
        path,
        material="mos2",
        total_cases=15,
        cached_cases=0,
        completed_new_cases=1,
        state="running",
        activity="computing",
        adaptive_progress=stopped,
        **fields,
    )
    records = parse_progress_records(path.read_text())
    output = format_job_status({"PROGRESS": path.read_text()}, 1)
    assert records["mos2"]["transport_pass"] == "scoring"
    assert "pass 3 · scoring · histories 745,136/914,620 (81%)" in output
    assert "stopped (later passes rerun the realized population)" in output


def test_stopping_pass_counts_against_the_maximum():
    record = _record(
        transport_electrons_done=745_136,
        transport_electrons_total=100_000_000,
        transport_pass="stopping",
        transport_pass_index=1,
    )
    output = format_job_status({"PROGRESS": json.dumps(record)}, 0)
    assert "pass 1 · stopping · histories 745,136 (max 100,000,000)" in output


@pytest.mark.parametrize(
    "fields",
    [
        {"transport_pass": "\x1b[31mBAD", "transport_pass_index": 1},
        {"transport_pass": "scoring", "transport_pass_index": 0},
        {"transport_pass": "scoring", "transport_pass_index": True},
        {"transport_pass": "scoring"},
    ],
)
def test_invalid_transport_pass_fields_are_dropped(fields):
    record = _record(transport_electrons_done=1, transport_electrons_total=10, **fields)
    parsed = parse_progress_records(json.dumps(record))["hopg"]
    assert "transport_pass" not in parsed and "transport_pass_index" not in parsed
    assert parsed["transport_electrons_done"] == 1
    assert "histories 1/10 (10%)" in format_job_status({"PROGRESS": json.dumps(record)}, 0)


def test_transport_pass_needs_valid_counts():
    record = _record(
        transport_electrons_done=11,
        transport_electrons_total=10,
        transport_pass="grid",
        transport_pass_index=2,
    )
    parsed = parse_progress_records(json.dumps(record))["hopg"]
    assert not any(key.startswith("transport_") for key in parsed)


def test_snapshot_skips_monitored_only_characteristic_diagnostic():
    """An independent monitor has no ``.characteristic`` scalar to read policy from."""
    scalar = SimpleNamespace(
        settings=SimpleNamespace(
            target_rse=0.05,
            min_histories=100,
            max_histories=1000,
            max_variance_of_variance=0.1,
            max_history_share=0.05,
            min_effective_histories=20,
        ),
        checks=2,
        projected=800,
        next_point=lambda: 500,
        stop_reason=None,
    )
    monitor = SimpleNamespace(
        cxr=scalar,
        brem=scalar,
        settings=SimpleNamespace(decision_growth=0.1, stability_checks=3, stability_fraction=1),
        record=lambda: {
            "statistics": {
                "cxr": {"n_electrons": 300},
                "brem": {"n_electrons": 200},
                "characteristic": {"n_electrons": 200},
            }
        },
    )
    plan = SimpleNamespace(floor=128, budget_bytes=2**30, rows_per_electron=4)
    snapshot = adaptive_snapshot(monitor, plan, 256)
    assert set(snapshot["populations"]) == {"cxr", "brem"}


def test_variance_audit_telemetry_preserves_unknowns_and_filters_remote_values():
    report = _record(
        adaptive_progress={
            "populations": {
                "brem": {
                    "requested_variance_guard_pass": None,
                    "current_stop_rule_pass": True,
                    "variance_guard": {
                        "state": "bypassed",
                        "threshold": 0.01,
                        "guarded_value": float("inf"),
                        "pass_streak": True,
                        "near_constant_exception": "false",
                    },
                }
            },
        },
    )
    row = parse_progress_records(json.dumps(report))["hopg"]["adaptive_progress"]["populations"]
    assert row["brem"] == {
        "requested_variance_guard_pass": None,
        "current_stop_rule_pass": True,
        "variance_guard": {"state": "bypassed", "threshold": 0.01},
    }
