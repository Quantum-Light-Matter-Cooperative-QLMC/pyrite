"""Regression coverage for remote transfer and viewer ownership boundaries."""

import pytest

from pyrite.remote import config, transport, viewer
from tests.remote._remote_test_helpers import _FakeKeyListener, _status_output, lifecycle_pull


def test_pull_reports_failure_and_continues_to_next_checkpoint(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(lifecycle_pull, "output_dir", lambda _kind: tmp_path)
    monkeypatch.setattr(lifecycle_pull, "_resolve_selectors", lambda stems, *_: stems)
    monkeypatch.setattr(lifecycle_pull, "_pull_selection", lambda stems, *_: stems)
    monkeypatch.setattr(config, "prepare_host_environment", lambda: None)
    monkeypatch.setattr(lifecycle_pull, "_pull_identity", lambda stem, _dest: stem)

    def download(stem, _dest, **_kwargs):
        events.append(("download", stem))
        if stem == "bad":
            raise SystemExit("transfer failed")
        return {"stem": stem}

    def install(stem, _dest, incoming, identity, **_kwargs):
        assert identity == incoming["stem"] == stem
        events.append(("install", stem))

    monkeypatch.setattr(lifecycle_pull, "_download_pull", download)
    monkeypatch.setattr(lifecycle_pull, "_install_pull", install)
    summary = {}
    with pytest.raises(SystemExit, match="remote pull failed for 1 of 3"):
        lifecycle_pull.pull(["first", "bad", "last"], no_sync=True, summary=summary)

    assert events == [
        ("download", "first"),
        ("install", "first"),
        ("download", "bad"),
        ("download", "last"),
        ("install", "last"),
    ]
    assert summary == {
        "completed": ["first", "last"],
        "failed": ["bad"],
        "errors": {"bad": "transfer failed"},
    }


def test_sync_single_file_catalog_and_checkout_have_sorted_arcnames(tmp_path, monkeypatch):
    from pyrite import _catalog_layout

    catalog = tmp_path / "catalog.toml"
    catalog.write_text("schema_version = 1\n")
    (tmp_path / "z.txt").write_text("z")
    (tmp_path / "a.txt").write_text("a")
    monkeypatch.setattr(config, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(config, "SYNC_PATHS", ["z.txt", "missing", "a.txt"])
    monkeypatch.setattr(config, "external_catalog_selected", lambda: True)
    monkeypatch.setattr(_catalog_layout, "selected_catalog", lambda: catalog)

    assert transport._sync_entries() == [
        ("a.txt", tmp_path / "a.txt"),
        ("external-catalog.toml", catalog),
        ("z.txt", tmp_path / "z.txt"),
    ]


def test_live_status_closes_restarted_and_disconnected_streams(monkeypatch, capsys):
    closed = []
    commands = []
    running = _status_output("running", squeue_state="RUNNING")

    def stream(command):
        commands.append(command)
        index = len(commands)
        try:
            yield running if index == 1 else "remote stream unavailable\n"
            pytest.fail("stream must stop after restart or disconnect")
        finally:
            closed.append(index)

    keys = _FakeKeyListener([["v"]])
    monkeypatch.setattr(viewer, "KeyListener", lambda: keys)
    monkeypatch.setattr(viewer, "_status_stream", stream)
    monkeypatch.setattr(viewer, "render_frame", lambda *_args, **_kwargs: None)

    assert viewer._live_status("20260101-000000", 1) is False
    assert len(commands) == 2 and commands[0] != commands[1]
    assert closed == [1, 2] and keys.stopped
    assert "remote stream unavailable" in capsys.readouterr().out
