import json
import os

import pytest

from pyrite.console.dashboard import format_job_status, mode_summary
from pyrite.runs import scan
from pyrite.runs._material_progress import MaterialProgress
from pyrite.runs.scan import _build_sections


class MockArgs:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_dask_coordinator_activity_survives_snapshot_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "_local_probe", lambda: "")
    path = tmp_path / "progress.json"
    args = MockArgs(_job_records={}, progress_file=path, execution="site-cpu")
    meter = MaterialProgress(args, "hopg", 100)
    meter.record_progress(10, 100, 3)

    def frame(event):
        meter.record_activity(event)
        sections = _build_sections(args, ["hopg"], args._job_records, 0)
        assert (
            json.loads(path.read_text())["activity_stage"]
            == args._job_records["hopg"]["activity_stage"]
        )
        return format_job_status(sections, 0)

    view = frame(
        dict(
            phase="dask_progress",
            completed_work_units=2,
            total_work_units=18,
            in_flight_case_count=87,
            attempt=1,
        )
    )
    assert "site-cpu" in view and "Dask" in view and "2/18 work units" in view
    assert "13/100" in view and "transport / scoring" not in view and "87 workers" not in view
    retry = frame(dict(phase="dask_retry", pending_work_units=[2, 9, 12], attempt=2))
    assert "attempt 2" in retry and "retrying 3 work units" in retry
    assert "[2, 9, 12]" not in retry and "2/18" not in retry
    shards = frame(
        dict(
            phase="dask_progress",
            completed_cases=0,
            total_sharded_cases=87,
            completed_shard_tasks=8,
            last_shard_stage="score",
        )
    )
    assert "Dask" in shards and "8 tasks" in shards and "score" in shards and "13/100" in shards
    meter.record_activity({"phase": "handoff"})
    assert "activity_stage" not in json.loads(path.read_text())
    assert "activity_stage" not in args._job_records["hopg"]


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("buffered", [False, True])
def test_dask_eta_times_deliveries_instead_of_individual_receipts(
    tmp_path, monkeypatch, sharded, buffered
):
    path = tmp_path / "progress.json"
    args = MockArgs(progress_file=path)
    if not buffered:
        args._job_records = {}
    monkeypatch.setattr(scan.sys.stderr, "isatty", lambda: False)
    meter = MaterialProgress(args, "hopg", 7)
    assert meter.log_progress == buffered
    now = 0.0
    meter.timer = scan._ProgressTimer(None, time_fn=lambda: now)
    meter.timer.start()
    meter.record_cost(2, 17)
    meter.record_progress(0, 7, 1)

    def delivered(n):
        if sharded:
            event = dict(completed_shard_tasks=n, last_shard_stage="join" if n else None)
        else:
            event = dict(completed_work_units=n, total_work_units=3, attempt=1)
        meter.record_activity(dict(phase="dask_progress", **event))

    def receipt(count, cost):
        meter.record_cost(cost, 17)
        meter.record_progress(count, 7, 1)
        if not buffered:
            assert args._job_records["hopg"]["measured_new_cases"] == count
            assert json.loads(path.read_text())["completed_new_cases"] == count

    delivered(0)
    now = 20.0
    receipt(1, 4)
    now = 20.01
    receipt(2, 7)
    delivered(1)
    if not buffered:
        frame = format_job_status({"PROGRESS": path.read_text()}, 0, width=80)
        assert "3/7" in frame and "ETA" not in frame
        assert args._job_records["hopg"]["sample_new_cases"] == 0

    now = 29.9
    receipt(3, 10)
    now = 30.01
    receipt(4, 12)
    delivered(2)
    if not buffered:
        frame = format_job_status({"PROGRESS": path.read_text()}, 0, width=80)
        assert "5/7" in frame and "ETA ~10s" in frame
    now = 50.0  # Flushing a log later must not change the measured interval.
    meter.record_activity({"phase": "idle"})
    meter.finish("paused")
    record = json.loads(path.read_text())
    assert record["sample_new_cases"] == 2
    assert record["sample_new_cost"] == 5
    assert record["sample_compute_seconds"] == pytest.approx(10)
    assert record["active_compute_seconds"] == 50
    assert record["measured_new_cases"] == 4


def test_emitter_produces_valid_sections():
    args = MockArgs(
        quick=True,
        catalog_profile="standard",
        workers=4,
        max_minutes=30.0,
    )
    materials = ["hopg"]
    job_records = {
        "hopg": {
            "material": "hopg",
            "state": "running",
            "total_cases": 10,
            "cached_cases": 2,
            "completed_new_cases": 1,
            "current": {
                "energy_keV": 30.0,
                "tilt_deg": 10.0,
                "azimuth_deg": 0.0,
                "thickness_um": 10.0,
            },
        }
    }

    sections = _build_sections(args, materials, job_records, 2)
    assert "META" in sections
    assert "kind: quick" in sections["META"]
    assert mode_summary(sections["META"]) == "quick"
    assert "profile: standard" in sections["META"]
    assert "workers: 4" in sections["META"]

    assert "STATE" in sections
    assert sections["STATE"] == "running"

    assert "PROGRESS" in sections
    assert "hopg" in sections["PROGRESS"]
    assert "completed_new_cases" in sections["PROGRESS"]

    assert "RESOURCES" in sections


def test_live_local_clock_and_eta_without_a_progress_file(monkeypatch):
    now = 10
    monkeypatch.setattr(scan.time, "monotonic", lambda: now)
    monkeypatch.setattr(scan, "_local_probe", lambda: pytest.fail("unexpected resource probe"))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    args = MockArgs(_job_records={})
    meter = MaterialProgress(args, "hopg", 10)
    assert meter.timer is not None
    meter.timer.start()
    meter.record_progress(0, 10, 2)
    now = 17
    meter.record_progress(1, 10, 2)
    now = 22
    meter.record_progress(2, 10, 2)
    now = 25
    sections = _build_sections(args, ["hopg"], args._job_records, 0)
    view = format_job_status(sections, 0, width=80)
    assert "15s" in view and "ETA ~30s" in view
    assert "4/10" in view and view.count("4/10") == 1
    assert "RESOURCES" not in sections
    # An unfinished interval advances elapsed time but never changes the rate.
    assert args._job_records["hopg"]["active_compute_seconds"] == 12
    assert args._job_records["hopg"]["sample_compute_seconds"] == 5


def test_partial_section_rendering_no_slurm_no_gpu(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)

    # Mock shutil.which to pretend no nvidia-smi
    import shutil

    orig_which = shutil.which

    def mock_which(cmd):
        if cmd == "nvidia-smi":
            return None
        return orig_which(cmd)

    monkeypatch.setattr(shutil, "which", mock_which)

    args = MockArgs(quick=False, catalog_profile="quickstart")
    sections = _build_sections(args, ["hopg"], {}, 0)

    assert "SQUEUE" not in sections
    assert mode_summary(sections["META"]) == "standard"
    frame = format_job_status(sections, 0)
    assert "Waiting for local case progress" in frame
    assert "pyrite remote" not in frame and "profile=" not in frame
    assert "quickstart" in frame
    # CPU percent should still be captured if psutil is installed, but no gpu_percent
    if "RESOURCES" in sections:
        assert "gpu_percent" not in sections["RESOURCES"]


def test_non_tty_skips_the_local_dashboard(monkeypatch):
    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    monkeypatch.setattr(scan.sys.stdout, "isatty", lambda: False)
    monkeypatch.setattr(scan, "_selected", lambda _: ["hopg"])
    monkeypatch.setattr(scan, "_run_material", lambda *_a, **_kw: True)
    args = MockArgs(catalog_profile="quickstart")
    scan.run(args)
    assert not hasattr(args, "_job_records")
    assert "PYRITE_LOCAL_DASHBOARD" not in os.environ


def test_dashboard_loop_cycles_detail_and_wraps(monkeypatch):
    class FakeStop:
        def __init__(self):
            self.iterations = 0

        def is_set(self):
            return self.iterations >= 3

        def wait(self, _seconds):
            self.iterations += 1

    class FakeKeys:
        active = True

        def __init__(self):
            self.stopped = False

        def poll(self):
            return ["v"]

        def stop(self):
            self.stopped = True

    fake_stop = FakeStop()
    fake_keys = FakeKeys()
    rendered = []
    monkeypatch.setattr(scan._dashboard, "KeyListener", lambda: fake_keys)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(
        scan,
        "_build_sections",
        lambda _args, _materials, _records, detail: {
            "JOB": "local",
            "STATE": "running",
            "META": f"profile: level-{detail}\nworkers: 4",
            "LOG": "verbose diagnostic",
        },
    )
    monkeypatch.setattr(
        scan._dashboard, "render_frame", lambda detail, *, tty: rendered.append((detail, tty))
    )

    scan._dashboard_loop(MockArgs(), ["hopg"], {}, detail=0, stop=fake_stop)

    assert len(rendered) == 3
    for (frame, tty), level in zip(rendered, (1, 2, 0), strict=True):
        assert tty and "v detail · f freeze/copy" in frame and "Ctrl+C interrupts" in frame
        assert f"level-{level}" in frame
        assert ("ALLOCATION" in frame) == (level >= 1)
        assert ("verbose diagnostic" in frame) == (level == 2)
    assert fake_keys.stopped is True


@pytest.mark.parametrize("state", ["paused", "failed", "cancelled"])
def test_last_local_frame_retires_only_the_running_material(monkeypatch, state):
    monkeypatch.setattr(scan, "_local_probe", lambda: "")
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    counts = {"total_cases": 1, "cached_cases": 0, "completed_new_cases": 0}
    records = {
        "hopg": {**counts, "material": "hopg", "state": "done", "completed_new_cases": 1},
        "hbn": {**counts, "material": "hbn", "state": "running", "activity": "handoff"},
    }
    sections = _build_sections(MockArgs(), ["hopg", "hbn"], records, 0)
    final = format_job_status({**sections, "STATE": state}, 0)
    assert "1/2 complete" in final and "done" in final
    assert "running" not in final and "handoff" not in final
    assert final.count(state) == 2
    assert "running" in format_job_status(sections, 0)


@pytest.mark.parametrize("state", ["done", "paused", "failed", "cancelled"])
def test_dashboard_reports_real_exit_and_preserves_color_policy(monkeypatch, state):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("PYRITE_LOCAL_DASHBOARD", "caller")
    monkeypatch.setattr(scan.sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(scan, "_local_probe", lambda: "")
    monkeypatch.setattr(scan, "_selected", lambda _: ["hopg"])
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    frames, colors = [], []

    def run_material(*_args, **_kwargs):
        if state == "failed":
            raise ValueError("bad configuration")
        if state == "cancelled":
            raise KeyboardInterrupt
        return state == "done"

    monkeypatch.setattr(scan, "_run_material", run_material)
    monkeypatch.setattr(
        scan, "_dashboard_loop", lambda *_: colors.append(scan._dashboard.color_enabled())
    )
    monkeypatch.setattr(scan._dashboard, "render_frame", lambda frame, *, tty: frames.append(frame))
    args = MockArgs(catalog_profile="quickstart")
    token = scan._cli_core._COLOR_MODE.set("never")
    try:
        if state == "done":
            scan.run(args)
        else:
            failure = {"failed": ValueError, "cancelled": KeyboardInterrupt, "paused": SystemExit}
            with pytest.raises(failure[state]) as caught:
                scan.run(args)
            if state == "paused":
                assert caught.value.code == 75
    finally:
        scan._cli_core._COLOR_MODE.reset(token)
    assert colors == [False]
    assert state in frames[-1].lower()
    assert "Waiting for local" not in frames[-1] and "pyrite remote" not in frames[-1]
    assert os.environ["PYRITE_LOCAL_DASHBOARD"] == "caller"
