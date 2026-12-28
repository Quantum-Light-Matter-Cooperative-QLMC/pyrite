"""Exercise the shared dashboard at actual terminal widths, including colored output."""

import json
import re

import pytest
from wcwidth import width as cell_width

from pyrite.console.dashboard import format_job_status, format_table, render


def _case(material="hopg", **changes):
    return json.dumps(
        {
            "material": material,
            "state": "running",
            "activity": "computing",
            "total_cases": 120,
            "cached_cases": 4,
            "completed_new_cases": 23,
            "done_cost": 11,
            "total_cost": 100,
            "current": {
                "energy_keV": 30,
                "tilt_deg": 25,
                "azimuth_deg": 110,
                "thickness_um": 0.5,
                "line_grid_bins": 21456,
            },
            "transport_pass": "scoring",
            "transport_pass_index": 3,
            "transport_electrons_done": 745136,
            "transport_electrons_total": 914620,
            "transport_eta_seconds": 45,
            **changes,
        }
    )


@pytest.mark.parametrize("width", [36, 48, 60, 72, 80, 100, 120, 160])
def test_one_material_uses_full_width_for_activity_without_repeating_counts(width):
    sections = {
        "JOB": "local",
        "STATE": "running",
        "META": "job: local\nmaterials: hopg\nprofile: quickstart\nquick: False",
        "PROGRESS": _case(),
    }
    frame = format_job_status(sections, 2, width=width)
    assert all(cell_width(line) <= width for line in frame.splitlines())
    assert "quickstart" in frame and "standard" in frame
    assert "11%" in frame and "22%" in frame and "Compute" in frame
    assert frame.count("27/120") == 1
    assert "745,136/914,620" in frame and "45s" in frame and "30 keV" in frame
    assert "handoff" not in frame and "elapsed —" not in frame and "ETA —" not in frame
    assert "ALLOCATION" not in frame and "RECENT LOG" not in frame
    assert "COMPUTE USAGE" not in frame and "21,456" in frame
    assert "Brem bins" not in frame
    assert "hopg" not in frame
    if width == 80:
        assert len(frame.splitlines()) <= 17
        assert "pass 3 · scoring" in frame and "tilt 25°" in frame and "azim 110°" in frame


def test_single_material_ssh_snapshot_labels_running_nodes_and_host_usage():
    sections = {
        "JOB": "trajectory_demo",
        "STATE": "running",
        "META": (
            "job: trajectory_demo\nmaterials: hopg\ncatalog_profile: trajectory_demo\n"
            "quick: False\nchunk_minutes: 0\nparallel_materials: 1\nworkers: 1"
        ),
        "SQUEUE": "job_id=42|state=RUNNING|partition=cpu|nodes=1|reason=compute-02",
        "RESOURCES": "cpu_percent=5|gpu_percent=0",
    }
    for width in (None, 59):
        report = format_job_status(sections, 2, width=width)
        assert "standard · monolithic" in report and "materials at once" not in report
        assert report.count("trajectory_demo") == 1
        assert "1 (compute-02)" in report and "Reason" not in report
        assert "COMPUTE USAGE · SSH host" in report
    assert "See `pyrite remote job logs`." in report
    assert all(cell_width(line) <= 59 for line in report.splitlines())

    sections["SQUEUE"] = "job_id=42|state=PENDING|reason=(Priority)"
    sections["META"] = "materials: hopg hbn\nquick: False\nparallel_materials: 2"
    pending = format_job_status(sections, 1, width=80)
    assert "Reason (Priority)" in pending and "2 materials at once" in pending


@pytest.mark.parametrize("width", [32, 48, 72, 100])
def test_all_status_sections_fit_display_cells_and_keep_tail(width, monkeypatch):
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(render.sys.stdout, "isatty", lambda: True)
    sections = {
        "JOB": "job-" + "測試" * 18,
        "STATE": "running",
        "META": "materials: hopg hbn\nprofile: long-profile-name\nquick: True",
        "RESOURCES": "vram_percent=50|vram_used_mib=12288|vram_total_mib=24576",
        "LOG": "some diagnostic\n" + "測試" * 40 + " tail-marker",
        "PROGRESS": _case(
            adaptive_progress={
                "populations": {"cxr": {"n_electrons": 9000, "relative_se": 0.03}},
                "block_histories": 128,
            }
        ),
    }
    frame = format_job_status(sections, 2, width=width)
    assert "\033[" in frame
    assert "\033" not in re.sub(r"\x1b\[[0-9;]*m", "", frame)
    assert all(cell_width(line) <= width for line in frame.splitlines())
    assert frame.count("測") == 58 and frame.count("試") == 58 and "tail-marker" in frame
    assert "12288/24576 MiB" in frame and "3.000%" in frame
    assert "hbn" in frame
    assert "VOV" not in frame and "Diagnostics" not in frame


def test_legacy_and_waiting_rows_wrap_without_terminal_controls():
    for job in ("local", "remote"):
        frame = format_job_status({"JOB": job, "STATE": "running"}, 0, width=36)
        assert all(cell_width(line) <= 36 for line in frame.splitlines())
    sections = {
        "JOB": "legacy",
        "LOG": "bad\x1b[2J cases:  40%|████      | 2/5 [00:03<00:04, 1.4s/case\x1b[H]",
    }
    legacy = format_job_status(sections, 2, width=36)
    assert "2/5" in legacy and "1.4s/case" in legacy and "\033" not in legacy
    assert all(cell_width(line) <= 36 for line in legacy.splitlines())


def test_color_and_wide_characters_do_not_shift_following_columns():
    report = format_table(
        ("WORK", "COUNT"), [("金箔", "25"), ("\033[31mCafé\033[0m", "75")], width=40
    )
    first, second = report.splitlines()[-2:]
    assert cell_width(first.split("25")[0]) == cell_width(second.split("75")[0])


def test_full_report_keeps_completed_cases_but_puts_active_and_failed_rows_first():
    sections = {
        "JOB": "local",
        "STATE": "running",
        "META": "materials: hbn hopg problem next\nquick: False",
        "PROGRESS": "\n".join(
            [
                _case("hbn", state="done", activity="handoff", completed_new_cases=116),
                _case(),
                _case("problem", state="failed"),
            ]
        ),
    }
    frame = format_job_status(sections, 1, width=80)
    assert frame.index("HOPG") < frame.index("h-BN")
    assert frame.index("problem") < frame.index("h-BN")
    assert "handoff" not in frame and "4 cached" in frame and "next" in frame
    assert "1/4 complete" in frame and "120/120" in frame
    assert frame.index("problem") < frame.index("COMPLETED MATERIALS")


def test_many_finished_materials_keep_the_cache_split_in_one_row_each():
    finished = [_case(f"mat{i}", state="done", completed_new_cases=116) for i in range(33)]
    sections = {"PROGRESS": "\n".join([*finished, _case()])}
    frame = format_job_status(sections, 2, width=48)
    assert frame.index("CASE NUMERICS") < frame.index("COMPLETED MATERIALS")
    assert frame.count("120/120 · 4 cached · 116 new") == 33
    assert frame.split("COMPLETED MATERIALS\n")[1].count("\n") == 32
    finished_only = format_job_status({"PROGRESS": "\n".join(finished)}, 2, width=48)
    assert "CASE PROGRESS" not in finished_only and "No case progress" not in finished_only
    assert "mat32" in finished_only


def test_skip_empty_diagnostics_and_distinguish_estimates_from_reported_totals():
    sections = {
        "META": "materials: hopg hbn",
        "RESOURCES": "cpu_percent=NaN",
        "LOG": "hopg cases:  40%|████      | 2/5 [00:03<00:04, 1.4s/case]",
        "PROGRESS": "\n".join([_case("hbn", state=[]), _case(transport_pass={})]),
    }
    frame = format_job_status(sections, 2, width=80)
    assert "27/~240" in frame and "27/120" in frame
    assert "RECENT LOG" not in frame and "COMPUTE USAGE" not in frame
    assert "AWAITING PROGRESS" in frame and "hbn" in frame


def test_later_pass_does_not_wait_on_the_last_stopping_check():
    population = {"n_electrons": 914620, "passes": {"relative_se": False}}
    record = _case(adaptive_progress={"populations": {"cxr": population}})
    frame = format_job_status({"PROGRESS": record}, 2, width=80)
    assert "stopped" in frame and "unmet: RSE" in frame
    assert "waiting:" not in frame and "next decision" not in frame


def test_one_case_cannot_have_distinct_weighted_progress():
    record = _case(total_cases=1, completed_new_cases=0, cached_cases=0, done_cost=0)
    frame = format_job_status({"PROGRESS": record}, 2, width=80)
    assert "0/1" in frame and "Compute" not in frame and frame.count("●") == 1
