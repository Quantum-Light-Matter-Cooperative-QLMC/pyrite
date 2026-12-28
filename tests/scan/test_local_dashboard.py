import os

import pytest

from pyrite.console.dashboard import format_job_status, mode_summary
from pyrite.runs import scan
from pyrite.runs.scan import _build_sections


class MockArgs:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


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
    monkeypatch.setattr(scan, "_build_sections", lambda *_args: {})
    monkeypatch.setattr(scan._dashboard, "format_job_status", lambda _sections, detail: detail)
    monkeypatch.setattr(scan._dashboard, "style_states", lambda detail: detail)
    monkeypatch.setattr(
        scan._dashboard, "render_frame", lambda detail, *, tty: rendered.append((detail, tty))
    )

    scan._dashboard_loop(MockArgs(), ["hopg"], {}, detail=0, stop=fake_stop)

    assert rendered == [(f"v detail · f freeze/copy\n\n{detail}", True) for detail in (1, 2, 0)]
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
