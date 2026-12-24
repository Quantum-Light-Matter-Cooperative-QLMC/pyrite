"""Exercise staged Ferrite publication without PyPI credentials or network calls."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / ".github/qualification/ferrite_release.py"


@pytest.fixture
def release(monkeypatch):
    monkeypatch.delenv("FERRITE_CHANNEL", raising=False)
    return runpy.run_path(str(SCRIPT))


def _published(name):
    return {"yanked": False, "digests": {"sha256": hashlib.sha256(name.encode()).hexdigest()}}


def _stage(directory, names):
    for name in names:
        (directory / name).write_bytes(name.encode())


def test_targets(release, monkeypatch, capsys):
    for channel, expected in (
        ("primary", ["ubuntu-latest", "windows-latest"]),
        ("macos", ["macos-15"]),
    ):
        monkeypatch.setenv("FERRITE_CHANNEL", channel)
        release["targets"]()
        outputs = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
        builds = json.loads(outputs["builds"])
        assert json.loads(outputs["runners"]) == [build["os"] for build in builds] == expected
        assert [build["platform"] for build in builds] == list(release["selected_platforms"]())


def test_staged_upload(release, monkeypatch, tmp_path, capsys):
    linux, windows, mac = map(release["wheel_name"], release["PLATFORMS"])
    files = {}
    prepare = release["prepare_upload"]
    monkeypatch.setitem(prepare.__globals__, "_release_files", lambda: files)
    check = release["check_published"]
    _stage(tmp_path, [linux])
    with pytest.raises(SystemExit, match="Incorrect staged"):
        prepare(tmp_path)
    _stage(tmp_path, [windows])
    prepare(tmp_path)
    assert "upload=true" in capsys.readouterr().out
    files[linux] = _published(linux)
    with pytest.raises(SystemExit, match="missing"):
        check()
    prepare(tmp_path)
    assert list(tmp_path.iterdir()) == [tmp_path / windows]
    monkeypatch.setenv("FERRITE_CHANNEL", "macos")
    directory = tmp_path / "mac"
    directory.mkdir()
    _stage(directory, [mac])
    with pytest.raises(SystemExit, match="missing"):
        prepare(directory)
    files[windows] = _published(windows)
    check()
    prepare(directory)
    assert (directory / mac).exists()
    files[mac] = _published(mac)
    check()
    capsys.readouterr()
    prepare(directory)
    assert "upload=false" in capsys.readouterr().out
    monkeypatch.setenv("FERRITE_CHANNEL", "primary")
    _stage(tmp_path, [linux, windows])
    files[windows] = _published("conflict")
    with pytest.raises(SystemExit, match="differs"):
        prepare(tmp_path)
    assert (tmp_path / linux).exists()
    files[mac]["yanked"] = True
    with pytest.raises(SystemExit, match="yanked"):
        check()
    files.pop(mac)
    files["unexpected.tar.gz"] = _published("sdist")
    with pytest.raises(SystemExit, match=r"unexpected\.tar\.gz"):
        prepare(tmp_path)
