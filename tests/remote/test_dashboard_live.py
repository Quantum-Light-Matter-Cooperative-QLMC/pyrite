"""Both viewers must fit the current terminal without sacrificing diagnostics."""

import json
import os
import shutil

import pytest
from wcwidth import width as cells

from pyrite.console import dashboard
from pyrite.remote import viewer


def _many():
    def case(material, state):
        return json.dumps(
            dict(
                material=material,
                state=state,
                cached_cases=2,
                total_cases=10,
                completed_new_cases=8 if state == "done" else 1,
                activity="computing",
                activity_stage="Dask · 7/36 work units · attempt 2",
            )
        )

    done = [case(f"mat{i:02}", "done") for i in range(33)]
    return {
        "JOB": "123",
        "STATE": "running",
        "META": "quick: False\nprofile: example\nexecution: site-dask",
        "PROGRESS": "\n".join([*done, case("hopg", "running")]),
        "RESOURCES": "gpu_percent=45",
        "LOG": "RuntimeWarning: " + "測試" * 48 + " tail-marker",
    }


@pytest.mark.parametrize("width, height", [(36, 10), (48, 14), (80, 24), (120, 30), (160, 50)])
def test_reachable_activity_and_diagnostics_with_bounded_pages(monkeypatch, width, height):
    monkeypatch.setattr(shutil, "get_terminal_size", lambda _: os.terminal_size((width, height)))
    monkeypatch.setenv("NO_COLOR", "1")
    view = dashboard.LiveView()

    def frame():
        return view.frame(_many(), 2, "v detail · f freeze/copy", keys_active=True)

    first = frame()
    assert "HOPG" in first and "b/n page 1/" in first
    pages = [first]
    for _ in range(view.pages - 1):
        view.key("n")
        pages.append(frame())
    for i, page in enumerate(pages):
        assert f"b/n page {i + 1}/{len(pages)}" in page
        assert "JOB 123 · running" in page and "f freeze" in page
        assert len(page.splitlines()) < height
        assert all(cells(line) <= width for line in page.splitlines())
        assert "\x1b" not in page
    report = "\n".join(pages)
    assert all(report.count(f"mat{i:02}") == 1 for i in range(33))
    assert report.count("測") == 48 and report.count("試") == 48
    assert "COORDINATOR USAGE" in report and "7/36 work units" in report
    assert "tail-marker" in pages[-1]
    view.key("n")
    assert frame() == first
    view.key("b")
    assert frame() == pages[-1]
    view.key("v")
    assert frame() == first


def test_resize_clamps_old_page_and_drops_unavailable_hints(monkeypatch):
    size = os.terminal_size((48, 13))
    monkeypatch.setattr(shutil, "get_terminal_size", lambda _: size)
    view = dashboard.LiveView()
    view.frame(_many(), 2, "Ctrl+C interrupts", keys_active=True)
    view.key("b")
    size = os.terminal_size((160, 80))
    large = view.frame(_many(), 2, "Ctrl+C interrupts", keys_active=True)
    assert "HOPG" in large and "tail-marker" in large and "b/n" not in large
    size = os.terminal_size((36, 10))
    small = view.frame(_many(), 2, "Ctrl+C interrupts", keys_active=False)
    assert "HOPG" in small and "b/n" not in small and "enlarge" in small
    assert len(small.splitlines()) < size.lines


def test_remote_paging_preserves_confirmation_and_freeze(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(shutil, "get_terminal_size", lambda _: os.terminal_size((48, 14)))
    monkeypatch.setattr(viewer.config, "remote_host", lambda: "lab\033[3J")
    frames = []
    monkeypatch.setattr(viewer, "render_frame", lambda s, *, tty: frames.append(s))
    controls = viewer._AttachControls(2)

    def snapshot(*keys):
        assert not controls.poll(keys)
        viewer._render_attach_snapshot("123", _many(), 1, controls, keys_active=True, tty=True)
        frame = frames[-1]
        assert len(frame.splitlines()) < 14 and all(cells(s) <= 48 for s in frame.splitlines())
        assert "\033" not in frame and "JOB 123" in frame
        return frame

    assert "HOPG" in snapshot()
    assert "page 2/" in snapshot("n")
    assert "CANCEL ARMED" in snapshot("x")
    assert "page 2/" in snapshot("n", "y")  # n aborts, y cannot confirm
    assert not controls.cancelled
    assert "PULL ARMED" in snapshot("p")
    assert "DISPLAY FROZEN" in snapshot("f")
    assert "DISPLAY FROZEN" in snapshot("n", "x", "y")
    assert not controls.cancelled and not controls.pull_requested
    assert "page 2/" in snapshot("f")
    assert "page 1/" in snapshot("b")
    assert controls.poll(["v"]) and controls.detail == 0


def test_repaint_preserves_scrollback_and_respects_redirection(monkeypatch, capsys):
    dashboard.render_frame("first", tty=True)
    output = capsys.readouterr().out
    assert "\033[H" in output and "\033[2J" in output and "\033[3J" not in output
    monkeypatch.setattr(dashboard, "color_enabled", lambda: True)
    monkeypatch.setattr(viewer.sys.stdout, "isatty", lambda: False)
    watch = viewer._LiveStatus("123", 2)
    assert not watch.tty
    viewer._render_attach_snapshot("123", _many(), 1, watch.controls, keys_active=False, tty=False)
    output = capsys.readouterr().out
    assert "mat32" in output and "tail-marker" in output
    assert "b/n" not in output and "\033[H" not in output


def test_detach_hint_fits_and_targets_one_job(monkeypatch, capsys):
    monkeypatch.setattr(dashboard, "interactive", lambda: True)
    monkeypatch.setattr(shutil, "get_terminal_size", lambda _: os.terminal_size((59, 16)))
    viewer._disconnect_hint("trajectory_demo")
    text = capsys.readouterr().out
    assert "VIEWER DISCONNECTED" in text and "keeps running" in text
    assert "pyrite remote job attach trajectory_demo" in text
    assert "pyrite remote job stop trajectory_demo" in text
    assert "--profile" not in text and " -y" not in text
    assert all(cells(line) <= 59 for line in text.splitlines())


def test_monochrome_tty_can_page_and_dumb_terminals_never_repaint(monkeypatch):
    monkeypatch.setattr(viewer.sys.stdout, "isatty", lambda: True)
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("TERM", "xterm")
    assert viewer._LiveStatus("123", 0).tty
    monkeypatch.setenv("TERM", "dumb")
    assert not viewer._LiveStatus("123", 0).tty


def test_metric_labels_follow_both_populations_across_pages(monkeypatch):
    monkeypatch.setattr(shutil, "get_terminal_size", lambda _: os.terminal_size((72, 12)))
    sections = _many()
    record = json.loads(sections["PROGRESS"].splitlines()[-1])
    record["adaptive_progress"] = {
        "populations": {
            "cxr": {"n_electrons": 3500, "relative_se": 0.02, "min_electrons": 120},
            "brem": {"n_electrons": 4700, "relative_se": 0.01, "min_electrons": 160},
        },
    }
    sections["PROGRESS"] = json.dumps(record)
    view = dashboard.LiveView()
    frames = [view.frame(sections, 2, "v detail", keys_active=True)]
    for _ in range(view.pages - 1):
        view.key("n")
        frames.append(view.frame(sections, 2, "v detail", keys_active=True))
    lines = "\n".join(frames).splitlines()
    assert any("CXR" in line and "RSE 2.000%" in line for line in lines)
    assert any("BREM" in line and "RSE 1.000%" in line for line in lines)
    assert any("CXR" in line and "Min histories 120" in line for line in lines)
    assert any("BREM" in line and "Min histories 160" in line for line in lines)


@pytest.mark.parametrize("arm", ["x", "p"])
def test_confirmation_cannot_share_the_poll_that_arms_a_remote_action(arm):
    controls = viewer._AttachControls(0)
    controls.poll([arm, "y"])
    assert controls.armed_action is None
    assert not controls.cancelled and not controls.pull_requested


@pytest.mark.skipif(os.name != "posix", reason="POSIX terminal input")
def test_key_listener_preserves_a_burst_and_restores_the_terminal(monkeypatch):
    import termios
    import time

    master, slave = os.openpty()
    try:
        with os.fdopen(slave, "r") as terminal:
            monkeypatch.setattr(viewer.sys, "stdin", terminal)
            monkeypatch.setattr(viewer.sys.stdout, "isatty", lambda: True)
            monkeypatch.setenv("TERM", "xterm")
            previous = termios.tcgetattr(slave)
            keys = dashboard.KeyListener()
            try:
                assert keys.active
                os.write(master, b"nbv")
                received = []
                end = time.monotonic() + 2
                while time.monotonic() < end and len(received) < 3:
                    received.extend(keys.poll())
                    time.sleep(0.005)
                assert received == ["n", "b", "v"]
            finally:
                keys.stop()
            assert termios.tcgetattr(slave) == previous
    finally:
        os.close(master)
