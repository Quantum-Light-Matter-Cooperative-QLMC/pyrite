"""Exercise pinned deployments through a local stand-in for SSH and SCP."""

import os
import shlex
import shutil
import subprocess
import tarfile
from contextlib import nullcontext

import pytest

from pyrite.remote import _deployments, config, transport

REVISION = "a" * 40


@pytest.fixture
def remote(tmp_path, monkeypatch):
    base = tmp_path / "remote with spaces"
    base.mkdir()
    uploads = []

    def capture(command, **_kwargs):
        result = subprocess.run(
            ["bash", "-c", command], capture_output=True, text=True, check=False
        )
        if result.returncode:
            raise SystemExit(result.stderr.strip())
        return result.stdout

    def upload(command, **_kwargs):
        source, address = command[-2:]
        destination = shlex.split(address.split(":", 1)[1])[0]
        if source.endswith(".tgz"):
            with tarfile.open(source) as archive:
                uploads.append(archive.getnames())
        else:
            uploads.append([source])
        shutil.copyfile(source, destination)

    monkeypatch.setattr(transport, "_ssh_capture", capture)
    monkeypatch.setattr(transport, "_run", upload)
    monkeypatch.setattr(transport, "_remote_sync_lock", nullcontext)
    monkeypatch.setattr(transport, "_local_revision", lambda: (REVISION, False))
    monkeypatch.setattr(config, "scp_argv", lambda *args: args)
    with config.use_target(config.RemoteTarget(host="test-host", remote_dir=str(base))):
        yield base, uploads


def test_pin_stages_verified_payload_once_and_leaves_base_alone(tmp_path, remote):
    base, uploads = remote
    code = tmp_path / "code.py"
    code.write_text("print(1)\n", encoding="utf-8")
    dataset = tmp_path / "epdl"
    dataset.write_bytes(b"epdl\r\n")
    table = tmp_path / "table"
    table.write_bytes(b"table")
    sdbase = tmp_path / "sdbase"
    sdbase.write_bytes(b"sdbase")
    data = {
        "datasets/epdl/library": dataset,
        "xsgen/tables/example.npz": table,
        "xsgen/reference-data/sbethe/sdbase/example": sdbase,
    }
    seeded = base / "datasets/epdl/library"
    seeded.parent.mkdir(parents=True)
    shutil.copyfile(dataset, seeded)

    directory = tmp_path / "scratch"
    directory.mkdir()
    path = _deployments._deploy(directory, REVISION, {"src/code.py": code}, data)
    assert path == str(base / "deployments" / REVISION[:12])
    assert "datasets/epdl/library" not in uploads[-1]
    assert "xsgen/tables/example.npz" in uploads[-1]
    assert seeded.read_bytes() == dataset.read_bytes()
    assert _deployments._deploy(directory, REVISION, {"src/code.py": code}, data) == path
    assert len(uploads) == 2

    env = {**os.environ, "CODE_SHA": REVISION}
    subprocess.run([f"{path}/preflight"], env=env, check=True)
    for name, source in data.items():
        os.unlink(f"{path}/{name}")
        failure = subprocess.run(
            [f"{path}/preflight"], env=env, capture_output=True, text=True, check=False
        )
        assert failure.returncode and f"missing {name}" in failure.stderr
        shutil.copyfile(source, f"{path}/{name}")

    # A changed manifest is refused even if a job was submitted directly
    # with sbatch and has neither PyRITE job metadata nor a reservation.
    code.write_text("print(2)\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="already exists with a different manifest"):
        _deployments._deploy(directory, REVISION, {"src/code.py": code}, data)
    assert len(uploads) == 2
    with pytest.raises(SystemExit, match="mutable sync into a pinned deployment"):
        with _deployments.use_pinned(REVISION[:12]):
            transport.sync_code(force=True)


def test_pin_refuses_dirty_tree_before_inspecting_data(monkeypatch):
    monkeypatch.setattr(transport, "_local_revision", lambda: (REVISION, True))
    with pytest.raises(SystemExit, match="requires a clean Git checkout"):
        _deployments.sync_pinned()


def test_pin_refuses_corrupt_upload(tmp_path, remote, monkeypatch):
    base, _ = remote
    code = tmp_path / "code.py"
    code.write_text("print(1)\n", encoding="utf-8")
    table = tmp_path / "table"
    table.write_bytes(b"valid")
    stage_archive = _deployments._stage_archive

    def corrupt_before_staging(*args):
        table.write_bytes(b"unexpected")
        return stage_archive(*args)

    monkeypatch.setattr(_deployments, "_stage_archive", corrupt_before_staging)
    with pytest.raises(SystemExit, match=r"checksum mismatch for xsgen/tables/example.npz"):
        _deployments._deploy(
            tmp_path,
            REVISION,
            {"src/code.py": code},
            {"xsgen/tables/example.npz": table},
        )
    assert not list((base / "deployments").iterdir())
