"""``pyrite run --max-minutes`` budget: exit 75 on incomplete work, paused progress state."""

import json

from click.testing import CliRunner

from pyrite.cli.commands import scan as scan_cli
from pyrite.runs import scan


def _invoke(material=None, max_minutes=None, progress_file=None, *extra):
    argv = ["standard"]
    if material is not None:
        argv += ["-m", material]
    if max_minutes is not None:
        argv += ["--max-minutes", str(max_minutes)]
    if progress_file is not None:
        argv += ["--progress-file", str(progress_file)]
    argv += list(extra)
    return CliRunner().invoke(scan_cli.command, argv, catch_exceptions=False)


def _fake_cases():
    return [
        {
            "name": "cfg0",
            "E0_keV": 30,
            "crystal": "hopg",
            "thickness_ang": 1e4,
            "tilt_deg": 0.0,
            "beam_uvw": (0, 0, 1),
            "hkl_list": [(0, 0, 2)],
        }
    ]


def _stub_cases(monkeypatch):
    # Focus these tests on the budget wiring, not the penetration watchdog
    # (which needs real transport-shaped case dicts): make it a passthrough.
    monkeypatch.setattr(scan, "build_cases", lambda *a, **kw: _fake_cases())
    monkeypatch.setattr(scan, "gate_cases_by_penetration", lambda cases, **kw: (cases, []))


def test_scan_budget_incomplete_exits_75(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "run_sweep", lambda *a, **kw: False)
    _stub_cases(monkeypatch)
    result = _invoke("hopg", 5.0, None, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 75
    assert list(tmp_path.rglob("cxr.lock.json")) == []


def test_scan_budget_complete_exits_normally(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "run_sweep", lambda *a, **kw: True)
    _stub_cases(monkeypatch)
    result = _invoke("hopg", 5.0, None, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0
    locks = list(tmp_path.rglob("cxr.lock.json"))
    assert len(locks) == 1
    assert json.loads(locks[0].read_text())["profile"] == "standard"


def test_execution_plan_is_never_overwritten_by_a_dashboard(monkeypatch, tmp_path):
    _stub_cases(monkeypatch)
    monkeypatch.setattr(scan._dashboard, "interactive", lambda: True)
    monkeypatch.setattr(scan, "_dashboard_loop", lambda *_args: None)
    output = tmp_path / "checkpoints"
    result = _invoke(
        "hopg",
        None,
        None,
        "--checkpoint-dir",
        str(output),
        "--execution",
        "dask-local",
        "--execution-plan",
    )
    assert result.exit_code == 0
    assert "pyrite.execution.plan.v1" in result.stdout and "JOB local" not in result.stdout
    assert "\033[2J" not in result.stdout and not list(output.glob("*"))


def test_checkpoint_path_is_printed_after_the_final_repaint(monkeypatch, tmp_path):
    _stub_cases(monkeypatch)
    monkeypatch.setattr(scan._dashboard, "interactive", lambda: True)
    monkeypatch.setattr(scan, "_dashboard_loop", lambda *_args: None)
    monkeypatch.setattr(scan, "run_sweep", lambda *a, **kw: False)
    result = _invoke("hopg", 5.0, None, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 75
    assert result.stdout.count("paused (budget) ->") == 1
    final = result.stdout.split("\033[2J")[-1]
    assert "JOB local" in final and str(tmp_path) in final


def test_sweep_messages_stay_inside_the_local_dashboard(monkeypatch, tmp_path):
    from tests.helpers import stub_run_cases
    from tests.scan.test_run import _fake_case

    case = _fake_case("cfg0", 30.0)
    case["hkl_list"] = [(0, 0, i) for i in range(1, 9)]
    monkeypatch.setattr(scan, "build_cases", lambda *_: [case])
    monkeypatch.setattr(scan, "gate_cases_by_penetration", lambda cases: (cases, []))
    monkeypatch.setattr(
        scan, "format_penetration_watchdog_summary", lambda *_a, **_k: "drop notice"
    )
    monkeypatch.setattr("pyrite.runs.run.run_cases", stub_run_cases)
    monkeypatch.setattr(scan._dashboard, "interactive", lambda: True)
    monkeypatch.setattr(scan, "_dashboard_loop", lambda *_args: None)
    monkeypatch.setattr(scan, "_local_probe", lambda: "")
    args = ("hopg", None, None, "--checkpoint-dir", str(tmp_path))
    first = _invoke(*args, "-vv")
    assert first.exit_code == 0
    before, final = first.stdout.split("\033[2J")
    assert before == "\033[H"
    assert "RECENT LOG" in final and "crystal orientation" in final
    assert "1 of 1 cases to run" in final and "checkpoint: saving" in final
    assert final.count("drop notice") == 1 and "(1 record)" in final

    cached = _invoke(*args)
    assert cached.exit_code == 0 and cached.stdout.startswith("\033[H\033[2J")
    assert "crystal orientation" not in cached.stdout and "checkpoint: loading" not in cached.stdout
    assert "(1 record)" in cached.stdout

    monkeypatch.setattr(scan._dashboard, "interactive", lambda: False)
    plain = _invoke(*args)
    assert plain.exit_code == 0 and "JOB local" not in plain.stdout
    assert "crystal orientation" in plain.stdout and "checkpoint: loading" in plain.stdout
    assert "0 of 1 cases to run" in plain.stdout


def test_quiet_metadata_only_completion_reports_the_proven_case_count(monkeypatch, tmp_path):
    def cached(_cases, results, **kwargs):
        assert kwargs["metadata_only_complete"] and kwargs["on_progress"] is None
        assert not results  # a complete manifest leaves the record store unloaded
        return True

    _stub_cases(monkeypatch)
    monkeypatch.setattr(scan, "run_sweep", cached)
    result = _invoke("hopg", None, None, "--checkpoint-dir", str(tmp_path), "--no-progress")
    assert result.exit_code == 0 and "(1 record)" in result.stdout
    assert "JOB local" not in result.stdout and not result.stderr


def test_scan_budget_writes_paused_progress_state(monkeypatch, tmp_path):
    monkeypatch.setattr(scan, "run_sweep", lambda *a, **kw: False)
    _stub_cases(monkeypatch)
    progress = tmp_path / "hopg.json"
    result = _invoke(
        "hopg",
        5.0,
        progress,
        "--checkpoint-dir",
        str(tmp_path),
    )
    assert result.exit_code == 75
    record = json.loads(progress.read_text())
    assert record["state"] == "paused"


def test_scan_progress_records_compute_cost_when_progress_file_given(monkeypatch, tmp_path):
    """item 6: _run_material wires sweep.case_cost through run_sweep's on_cost
        callback into the remote progress JSON's done_cost/total_cost fields, so
    `pyrite remote status --attach` can render a compute-weighted bar (presentation.py's
        _overall_progress_line(..., use_cost=True))."""

    def _fake_run_sweep(*args, **kwargs):
        assert kwargs["case_cost_fn"] is not None
        kwargs["on_cost"](2.5, 5.0)
        return True

    monkeypatch.setattr(scan, "run_sweep", _fake_run_sweep)
    _stub_cases(monkeypatch)
    progress = tmp_path / "hopg.json"
    result = _invoke("hopg", None, progress, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0
    record = json.loads(progress.read_text())
    assert record["done_cost"] == 2.5
    assert record["total_cost"] == 5.0


def test_scan_progress_omits_cost_fields_without_progress_file(monkeypatch, tmp_path):
    def _fake_run_sweep(*args, **kwargs):
        assert kwargs["case_cost_fn"] is None
        assert kwargs["on_cost"] is None
        return True

    monkeypatch.setattr(scan, "run_sweep", _fake_run_sweep)
    _stub_cases(monkeypatch)
    result = _invoke("hopg", None, None, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0


def test_scan_progress_tracks_electron_batches_and_clears_on_transition(monkeypatch, tmp_path):
    from pyrite.montecarlo import runner

    monkeypatch.setattr(runner, "case_runtime_plan", lambda _case: {})
    progress = tmp_path / "hopg.json"
    snapshots = []
    job_records = {}
    real_run_material = scan._run_material

    def dashboard_run(args, material, **kwargs):
        args._job_records = job_records
        return real_run_material(args, material, **kwargs)

    monkeypatch.setattr(scan, "_run_material", dashboard_run)

    def fake_run_sweep(cases, _results, **kwargs):
        case = {**cases[0], "tilt_azim_deg": 0.0}
        for done in (2, 4, 6):
            kwargs["on_activity"](
                {
                    "phase": "serial_case",
                    "case": case,
                    "transport_electrons_done": done,
                    "transport_electrons_total": 6,
                }
            )
            snapshots.append(json.loads(progress.read_text()))
            for key in ("transport_electrons_done", "transport_electrons_total"):
                assert job_records["hopg"][key] == snapshots[-1][key]
        kwargs["on_activity"]({"phase": "spectrum", "case": case, "activity_stage": "brem"})
        spectrum = json.loads(progress.read_text())
        assert spectrum["activity"] == job_records["hopg"]["activity"] == "spectrum"
        assert spectrum["current"]
        assert "transport_electrons_done" not in spectrum
        from pyrite.console.dashboard import parse_progress_records
        from pyrite.console.dashboard.render import _format_case_progress

        status = _format_case_progress(parse_progress_records(progress.read_text()), ["hopg"])
        assert "spectrum · brem" in status and "elapsed" in status and "histories" not in status
        kwargs["on_activity"]({"phase": "saving", "case": None})
        snapshots.append(json.loads(progress.read_text()))
        assert "transport_electrons_done" not in job_records["hopg"]
        return True

    monkeypatch.setattr(scan, "run_sweep", fake_run_sweep)
    _stub_cases(monkeypatch)
    result = _invoke("hopg", None, progress, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0
    assert [r["transport_electrons_done"] for r in snapshots[:-1]] == [2, 4, 6]
    assert all(r["transport_electrons_total"] == 6 for r in snapshots[:-1])
    assert all(r["activity"] == "computing" and r["current"] for r in snapshots[:-1])
    assert "transport_electrons_done" not in snapshots[-1]
    assert "transport_electrons_total" not in snapshots[-1]
    assert "transport_electrons_done" not in json.loads(progress.read_text())


def test_write_progress_record_omits_cost_fields_when_either_is_none(tmp_path):
    path = tmp_path / "hopg.json"
    scan._write_progress_record(
        path,
        material="hopg",
        total_cases=2,
        cached_cases=0,
        completed_new_cases=1,
        state="running",
        done_cost=3.0,
        total_cost=None,
    )
    record = json.loads(path.read_text())
    assert "done_cost" not in record
    assert "total_cost" not in record


def test_scan_keeps_progress_helper_compatibility_aliases():
    from pyrite import _progress

    assert scan._ProgressTimer is _progress._ProgressTimer
    assert scan._write_progress_record is _progress._write_progress_record


def test_write_progress_record_persists_remote_phase_identity(tmp_path):
    path = tmp_path / "hopg.cpu.json"
    scan._write_progress_record(
        path,
        material="hopg",
        phase="cpu",
        total_cases=2,
        cached_cases=0,
        completed_new_cases=1,
        state="running",
    )

    assert json.loads(path.read_text())["phase"] == "cpu"


def test_progress_timer_accumulates_active_time_and_work_across_chunk_resume(tmp_path):
    path = tmp_path / "hopg.json"
    clock = iter([100.0, 112.0])
    first = scan._ProgressTimer(path, time_fn=lambda: next(clock))
    first.start()
    scan._write_progress_record(
        path,
        material="hopg",
        total_cases=10,
        cached_cases=0,
        completed_new_cases=2,
        state="paused",
        **first.snapshot(completed_new_cases=2, computed_cost=5.0),
    )

    resumed_clock = iter([200.0, 208.0])
    resumed = scan._ProgressTimer(path, time_fn=lambda: next(resumed_clock))
    resumed.start()
    timing = resumed.snapshot(completed_new_cases=1, computed_cost=2.0)

    assert timing == {
        "active_compute_seconds": 20.0,
        "measured_new_cases": 3,
        "measured_new_cost": 7.0,
        "sample_compute_seconds": 0.0,
        "sample_new_cases": 0,
        "sample_new_cost": 0.0,
    }


def test_progress_timer_ignores_legacy_or_invalid_prior_timing(tmp_path):
    path = tmp_path / "hopg.json"
    path.write_text(
        '{"material":"hopg","active_compute_seconds":"old",'
        '"measured_new_cases":-1,"measured_new_cost":NaN}'
    )
    clock = iter([10.0, 11.0])
    timer = scan._ProgressTimer(path, time_fn=lambda: next(clock))
    timer.start()

    assert timer.snapshot(completed_new_cases=1) == {
        "active_compute_seconds": 1.0,
        "measured_new_cases": 1,
        "sample_compute_seconds": 0.0,
        "sample_new_cases": 0,
    }


def test_scan_no_max_minutes_passes_none_max_seconds(monkeypatch, tmp_path):
    captured = {}

    def _fake_run_sweep(*args, **kwargs):
        captured["max_seconds"] = kwargs.get("max_seconds")
        return True

    monkeypatch.setattr(scan, "run_sweep", _fake_run_sweep)
    _stub_cases(monkeypatch)
    result = _invoke("hopg", None, None, "--checkpoint-dir", str(tmp_path))
    assert result.exit_code == 0
    assert captured["max_seconds"] is None


def test_run_profile_threads_one_deadline_across_materials(monkeypatch, tmp_path):
    """One profile run shares one deadline across its material membership.

    A 5-minute budget with a fake clock that burns 200 s per material must hand
    the second material less time than the first, and still CALL the third with
    max_seconds=0.0 (so its fully-cached cases can resolve) instead of skipping.
    """
    clock = {"t": 0.0}
    seen = []

    def _fake_run_sweep(*args, **kwargs):
        seen.append(kwargs["max_seconds"])
        clock["t"] += 200.0
        return True

    monkeypatch.setattr(scan.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(scan, "run_sweep", _fake_run_sweep)
    monkeypatch.setattr(
        scan,
        "resolve_profile_materials",
        lambda _profile, material=None: [material] if material else ["hopg", "hbn", "mose2"],
    )
    _stub_cases(monkeypatch)

    result = _invoke(
        None,
        5.0,
        None,
        "--checkpoint-dir",
        str(tmp_path),
    )
    assert result.exit_code == 0

    assert seen == [300.0, 100.0, 0.0]


def test_resume_loading_preserves_previous_progress_counts(monkeypatch, tmp_path):
    progress = tmp_path / "hopg.json"
    progress.write_text(
        '{"material":"hopg","total_cases":1,"cached_cases":0,'
        '"completed_new_cases":1,"state":"paused"}\n'
    )
    snapshots = []

    def fake_run_sweep(*_args, **kwargs):
        kwargs["on_activity"]({"phase": "loading", "case": None, "in_flight_case_count": 0})
        snapshots.append(json.loads(progress.read_text()))
        return False

    monkeypatch.setattr(scan, "run_sweep", fake_run_sweep)
    _stub_cases(monkeypatch)

    result = _invoke("hopg", 1.0, progress, "--checkpoint-dir", str(tmp_path))

    assert result.exit_code == 75
    assert snapshots[0]["activity"] == "loading"
    assert snapshots[0]["cached_cases"] + snapshots[0]["completed_new_cases"] == 1


def test_progress_summary_survives_a_case_the_device_budget_cannot_admit(monkeypatch, tmp_path):
    from pyrite._backend import BackendResourceError
    from pyrite.montecarlo import runner as montecarlo_runner

    def refuse(_case):
        raise BackendResourceError("device budget 11.14 GiB cannot admit minimum chunk")

    monkeypatch.setattr(montecarlo_runner, "case_runtime_plan", refuse)
    progress = tmp_path / "hopg.json"
    snapshots = []

    def fake_run_sweep(*_args, **kwargs):
        case = {**_fake_cases()[0], "tilt_azim_deg": 0.0}
        kwargs["on_activity"]({"phase": "computing", "case": case, "in_flight_case_count": 1})
        snapshots.append(json.loads(progress.read_text()))
        return False

    monkeypatch.setattr(scan, "run_sweep", fake_run_sweep)
    _stub_cases(monkeypatch)

    result = _invoke("hopg", 1.0, progress, "--checkpoint-dir", str(tmp_path))

    assert result.exit_code == 75
    assert "cannot admit" in snapshots[0]["current"]["runtime_plan_error"]


def test_progress_timer_samples_complete_intervals_and_excludes_restart_overhead(tmp_path):
    path = tmp_path / "hopg.json"
    now = [0.0]
    timer = scan._ProgressTimer(path, time_fn=lambda: now[0])
    timer.start()
    now[0] = 1000.0
    timer.snapshot(completed_new_cases=0, computed_cost=0)
    now[0] = 1010.0
    first = timer.snapshot(completed_new_cases=1, computed_cost=5)
    assert first["sample_new_cases"] == 0
    now[0] = 1020.0
    second = timer.snapshot(completed_new_cases=2, computed_cost=10)
    assert second["sample_compute_seconds"] == 10.0
    assert second["sample_new_cases"] == 1
    assert second["sample_new_cost"] == 5.0
    now[0] = 1029.0
    assert timer.snapshot(completed_new_cases=2, computed_cost=10)["sample_compute_seconds"] == 10
    path.write_text(json.dumps(second))
    resumed = scan._ProgressTimer(path, time_fn=lambda: now[0])
    resumed.start()
    now[0] = 2039.0
    resumed.snapshot(completed_new_cases=1, computed_cost=5)
    now[0] = 2049.0
    sample = resumed.snapshot(completed_new_cases=2, computed_cost=10)
    assert sample["sample_compute_seconds"] == 20.0
    assert sample["sample_new_cases"] == 2
    assert sample["sample_new_cost"] == 10.0


def test_chunk_resume_keeps_recompute_cache_reads_disabled(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(scan, "run_sweep", lambda *a, **kw: seen.append(kw) or False)
    _stub_cases(monkeypatch)
    result = _invoke(
        "hopg",
        5.0,
        None,
        "--checkpoint-dir",
        str(tmp_path),
        "--recompute",
        "--resume-checkpoint",
    )
    assert result.exit_code == 75
    assert seen[0]["resume"] is True
    assert seen[0]["cache_read"] is False
    assert seen[0]["cache_write"] is True


def test_phase_progress_rate_limit_eta_and_final():
    from pyrite._progress import PhaseProgress

    output = []
    now = 0.0
    progress = PhaseProgress("replay", output.append, total=20, unit="histories", clock=lambda: now)
    progress.update(0)
    now = 1.0
    progress.update(2)
    assert len(output) == 1
    now = 11.0
    progress.update(12)
    assert "12/20 histories" in output[-1] and "ETA 8.0s" in output[-1]
    now = 12.0
    progress.update(20, final=True)
    assert "20/20 histories · complete" in output[-1]
    assert len(output) == 3

    opaque = PhaseProgress("checkpoint", output.append, clock=lambda: now)
    opaque.update()
    now = 30.0
    opaque.update(final=True)
    assert output[-2:] == [
        "checkpoint · 0.0s elapsed",
        "checkpoint · 18.0s elapsed · complete",
    ]


def test_plain_progress_heartbeat_publishes_current_stage(monkeypatch, tmp_path, capsys):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from pyrite.runs import _material_progress

    ticks = []

    @contextmanager
    def heartbeat(report, interval):
        ticks.append(report)
        yield

    monkeypatch.setattr(_material_progress, "progress_heartbeat", heartbeat)
    path = tmp_path / "progress.json"
    args = SimpleNamespace(progress_file=path, no_progress=False)
    progress = _material_progress.MaterialProgress(args, "hopg", 1)
    with progress.log_activity():
        progress.record_activity({"phase": "spectrum", "activity_stage": "lines"})
        progress.record_activity({"phase": "saving"})
        progress.record_activity({"phase": "spectrum", "activity_stage": "brem"})
        progress.record_progress(1, 1, 0)
        before_poll = json.loads(path.read_text())
        assert before_poll["activity_stage"] == "lines"
        assert before_poll["completed_new_cases"] == 0
        ticks[0]()
        after_poll = json.loads(path.read_text())
        assert after_poll["activity_stage"] == "brem"
        assert after_poll["completed_new_cases"] == 1
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "spectrum · brem" in stderr and "elapsed" in stderr
    assert "ETA" not in stderr

    args.no_progress = True
    quiet = _material_progress.MaterialProgress(args, "hopg", 1)
    with quiet.log_activity():
        quiet.record_activity({"phase": "spectrum", "activity_stage": "brem"})
        assert len(ticks) == 1
    assert capsys.readouterr().err == ""


def test_profile_summary_uses_timed_result_counts(capsys):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.timing import _TimingAgg
    from pyrite.runs._material_progress import MaterialProgress

    progress = MaterialProgress(SimpleNamespace(performance_profile="standard"), "hopg", 2)
    timing = _TimingAgg()
    for _ in range(2):
        result = dict(_t_transport=2.0, _t_spectrum=1.0, n_segments=20)
        progress.record_timing(timing.collect(result, wait_seconds=1.0))
        assert result == {"n_segments": 20}
    progress.record_timing({"checkpoint_seconds": 0.5})
    progress.finish("done")
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "transport 4.00s · 2 cases" in stderr
    assert "scoring and reduction 2.00s · 40 segment rows · 20.0 segment rows/s" in stderr
    assert "checkpoint I/O 0.50s · 1 writes" in stderr
    assert "transport wait 50.0%" in stderr
    assert "peak" not in stderr


def test_default_phase_summary_uses_measured_work_and_quiet_is_silent(capsys):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.timing import _TimingAgg
    from pyrite.runs._material_progress import MaterialProgress

    progress = MaterialProgress(SimpleNamespace(), "hopg", 1)
    callbacks = progress.sweep_callbacks(logged=False, case_cost_fn=None)
    result = dict(
        _t_transport=4.0,
        _transport_histories=200,
        _t_spectrum=2.0,
        _t_spectrum_setup=0.5,
        _t_reduction=0.25,
        n_segments=20,
    )
    callbacks["on_timing"](_TimingAgg().collect(result))
    assert result == {"n_segments": 20}
    progress.finish("done")
    output = capsys.readouterr()
    assert output.out == ""
    assert "transport 4.00s · 200 histories · 50.0 histories/s" in output.err
    assert "scoring 1.25s · 20 segment rows · 16.0 segment rows/s" in output.err
    assert "scoring setup 0.50s" in output.err
    assert "reduction 0.25s" in output.err
    assert "peak" not in output.err

    quiet = MaterialProgress(SimpleNamespace(no_progress=True), "hopg", 1)
    assert quiet.sweep_callbacks(logged=False, case_cost_fn=None)["on_timing"] is None
    quiet.timing_info.update(progress.timing_info)
    quiet.finish("done")
    assert capsys.readouterr().err == ""


def test_summary_includes_interleaved_scoring_spills_and_worker_reports(capsys):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner.timing import _TimingAgg
    from pyrite.runs._material_progress import MaterialProgress

    progress = MaterialProgress(SimpleNamespace(), "hopg", 2)
    timing = _TimingAgg()
    update = progress.sweep_callbacks(logged=False, case_cost_fn=None)["on_timing"]
    for elapsed, rows, peak_mib in ((2.0, 100, 2), (3.0, 150, 1)):
        grid = {"spilled": True, "spill_peak_bytes": peak_mib << 20}
        result = dict(_t_streamed=elapsed, n_segments=rows, _streamed_line_grid_pass=grid)
        update(timing.collect(result))
        assert result == {"n_segments": rows, "_streamed_line_grid_pass": grid}
    update({"slurm_worker_seconds": 4.0})
    update({"slurm_worker_seconds": None})
    progress.finish("done")
    stderr = capsys.readouterr().err
    assert "streamed transport and scoring 5.00s · 250 segment rows" in stderr
    assert "grid spill in 2 cases · largest peak 2.0 MiB" in stderr
    assert "Slurm task wall time 4.00s · 1 reported attempts" in stderr
