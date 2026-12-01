"""Exercise pinned deployments through a local stand-in for SSH and SCP."""

import os
import shlex
import shutil
import subprocess
import tarfile
import threading
from concurrent.futures import ThreadPoolExecutor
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


def test_store_reuses_objects_across_revisions_and_collects_only_orphans(
    tmp_path, remote, monkeypatch, capsys
):
    base, uploads = remote
    code = tmp_path / "code.py"
    code.write_text("print(1)\n", encoding="utf-8")
    old_table = tmp_path / "old"
    old_table.write_bytes(b"old table")
    new_table = tmp_path / "new"
    new_table.write_bytes(b"new table")
    dataset = tmp_path / "epdl"
    dataset.write_bytes(b"same EPDL dataset")
    dataset_name = "datasets/epdl/library"
    table_name = "xsgen/tables/table.npz"

    def deploy(revision, source):
        monkeypatch.setattr(transport, "_local_revision", lambda: (revision, False))
        return _deployments._deploy(
            tmp_path, revision, {"src/code.py": code}, {dataset_name: dataset, table_name: source}
        )

    first = deploy(REVISION, old_table)
    unchanged = deploy("b" * 40, old_table)
    changed = deploy("c" * 40, new_table)
    assert dataset_name in uploads[1] and table_name in uploads[1]
    assert dataset_name not in uploads[3] and table_name not in uploads[3]
    assert dataset_name not in uploads[5] and table_name in uploads[5]
    assert os.path.samefile(f"{first}/{dataset_name}", f"{changed}/{dataset_name}")
    assert os.path.samefile(f"{first}/{table_name}", f"{unchanged}/{table_name}")
    assert not os.path.samefile(f"{first}/{table_name}", f"{changed}/{table_name}")
    assert os.stat(f"{first}/{dataset_name}").st_mode & 0o222 == 0

    old_digest = transport.file_sha256(old_table)
    objects = base / "deployments" / ".objects"
    assert len(list(objects.iterdir())) == 3
    shutil.rmtree(first)
    _deployments.gc_data(yes=True)
    assert (objects / old_digest).exists()
    # Renaming a deployment does not release its scientific payloads.
    moved = base / "moved"
    os.rename(unchanged, moved)
    _deployments.gc_data(yes=True)
    assert (objects / old_digest).exists()
    shutil.rmtree(moved)
    _deployments.gc_data(yes=False)
    assert "Preview only" in capsys.readouterr().out
    assert (objects / old_digest).exists()
    _deployments.gc_data(yes=True)
    assert not (objects / old_digest).exists()
    assert len(list(objects.iterdir())) == 2
    subprocess.run([f"{changed}/preflight"], check=True)


def test_corrupt_store_object_is_rejected_without_overwriting_it(tmp_path, remote, monkeypatch):
    base, uploads = remote
    table = tmp_path / "table"
    table.write_bytes(b"good")
    data = {"xsgen/tables/example.npz": table}
    _deployments._deploy(tmp_path, REVISION, {}, data)
    blob = base / "deployments" / ".objects" / transport.file_sha256(table)
    blob.chmod(0o644)
    blob.write_bytes(b"bad")
    revision = "b" * 40
    monkeypatch.setattr(transport, "_local_revision", lambda: (revision, False))
    with pytest.raises(SystemExit, match=r"checksum mismatch for xsgen/tables/example\.npz"):
        _deployments._deploy(tmp_path, revision, {}, data)
    assert "xsgen/tables/example.npz" not in uploads[-1]
    assert blob.read_bytes() == b"bad"
    assert not (base / "deployments" / revision[:12]).exists()


def test_concurrent_pins_share_one_upload(tmp_path, remote, monkeypatch):
    base, uploads = remote
    dataset = tmp_path / "dataset"
    dataset.write_bytes(b"scientific payload")
    name = "datasets/epdl/library"
    target = config._selected_target()
    lock = threading.Lock()
    barrier = threading.Barrier(2)
    local = threading.local()
    monkeypatch.setattr(transport, "_remote_sync_lock", lambda: lock)
    monkeypatch.setattr(transport, "_local_revision", lambda: (local.revision, False))

    def deploy(revision):
        local.revision = revision
        scratch = tmp_path / revision
        scratch.mkdir()
        with config.use_target(target):
            barrier.wait(timeout=5)
            return _deployments._deploy(scratch, revision, {}, {name: dataset})

    with ThreadPoolExecutor(2) as workers:
        first, second = workers.map(deploy, (REVISION, "b" * 40))
    assert sum(name in members for members in uploads) == 1
    assert os.path.samefile(f"{first}/{name}", f"{second}/{name}")
    assert len(list((base / "deployments" / ".objects").iterdir())) == 1
