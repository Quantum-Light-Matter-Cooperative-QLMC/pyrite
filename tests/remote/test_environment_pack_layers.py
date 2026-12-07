"""Exercise the rendered offline pack bootstrap without a cluster or real pack."""

import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from pyrite.remote import _environment_pack as pack
from pyrite.remote import config


def _wheel_archive(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wheel = path.parent / "pyrite_mc-0.0.0-py3-none-any.whl"
    metadata = "pyrite_mc-0.0.0.dist-info"
    entries = {
        "pyrite/__init__.py": f"VALUE = {value!r}\ndef main(): print(VALUE)\n",
        f"{metadata}/METADATA": "Metadata-Version: 2.1\nName: pyrite-mc\nVersion: 0.0.0\n",
        f"{metadata}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{metadata}/entry_points.txt": "[console_scripts]\npyrite-layer-test = pyrite:main\n",
    }
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
        record = "\n".join(f"{name},," for name in (*entries, f"{metadata}/RECORD"))
        archive.writestr(f"{metadata}/RECORD", record + "\n")
    with tarfile.open(path, "w") as archive:
        archive.add(wheel, arcname=wheel.name)
    wheel.unlink()


@pytest.mark.skipif(
    sys.platform != "linux"
    or any(shutil.which(tool) is None for tool in ("bash", "flock", "sha256sum")),
    reason="pack bootstrap integration requires Linux shell tools",
)
def test_code_only_change_reuses_dependency_prefix(monkeypatch, tmp_path):
    root = tmp_path / "remote checkout"
    root.mkdir()
    lock = root / "pixi.lock"
    lock.write_bytes(b"locked dependencies")
    identity = pack.PackIdentity(
        hashlib.sha256(lock.read_bytes()).hexdigest(), "default", "linux-64", "a" * 64
    )
    changed = replace(identity, code_digest="b" * 64)
    cache = root / "cache" / "environment-packs"
    dep_archive = cache / identity.key / "dependencies.tar"
    dep_archive.parent.mkdir(parents=True)
    with tarfile.open(dep_archive, "w"):
        pass
    for current, value in ((identity, "first"), (changed, "second")):
        _wheel_archive(cache / current.wheel_key / "project-wheel.tar", value)

    # Stand in for pixi-unpack only; venv, wheel installation, locks and activation
    # execute for real. A non-venv interpreter avoids nesting virtualenvs.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    counter = tmp_path / "unpack-count"
    fake = bin_dir / "pixi-unpack"
    base_python = (
        Path(sys.base_prefix) / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    )
    fake.write_text(
        '#!/bin/bash\nset -eu\n[ "$3" = --output-directory ]\nprefix=$4\n'
        'mkdir -p "$prefix/env/bin"\n'
        f'ln -s {shlex.quote(str(base_python))} "$prefix/env/bin/python"\n'
        'printf \'export CONDA_PREFIX="%s/env"\\n\' "$prefix" > "$prefix/activate.sh"\n'
        f"echo unpack >> {shlex.quote(str(counter))}\n"
    )
    fake.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "PIP_TARGET": str(tmp_path / "unwanted-pip-target"),
        "PIP_INDEX_URL": "https://invalid.invalid/simple",
    }
    target = config.RemoteTarget(host="box", remote_dir=str(root), env_transfer="pack")

    def run(current, value, name):
        monkeypatch.setattr(pack, "pack_identity", lambda: current)
        (root / config.SYNC_STAMP_NAME).write_text(f"code_digest: {current.code_digest}\n")
        job = tmp_path / name
        job.mkdir()
        with config.use_target(target):
            block = pack.unpack_block()
        command = f"set -eu\nJOBDIR={shlex.quote(str(job))}\n" + block + "\npyrite-layer-test\n"
        result = subprocess.run(
            ["bash", "-c", command], env=env, capture_output=True, text=True, check=False
        )
        log = (job / "log").read_text() if (job / "log").exists() else ""
        assert result.returncode == 0, result.stderr + log
        assert result.stdout.strip() == value
        return log

    legacy = cache / identity.wheel_key / "prefix"
    legacy.mkdir()
    (legacy / "sentinel").touch()
    first = run(identity, "first", "first")
    second = run(changed, "second", "second")
    warm = run(changed, "second", "warm")
    assert counter.read_text().splitlines() == ["unpack"]
    assert "reusing unpacked dependency prefix" not in first
    assert "reusing unpacked dependency prefix" in second
    assert "reusing project virtual environment" not in second
    assert "reusing project virtual environment" in warm
    assert (cache / identity.project_prefix_key / ".ready").is_file()
    assert (cache / changed.project_prefix_key / ".ready").is_file()
    assert (cache / identity.dependency_prefix_key / ".ready").is_file()
    assert (legacy / "sentinel").is_file()
    assert not (tmp_path / "unwanted-pip-target").exists()


def test_packed_job_reports_bundle_selection_and_forwards_opt_out(monkeypatch, tmp_path):
    identity = pack.PackIdentity("a" * 64, "runtime-nvidia", "linux-64-cuda", "b" * 64)
    monkeypatch.setattr(pack, "pack_identity", lambda: identity)
    target = config.RemoteTarget(host="box", remote_dir=str(tmp_path), env_transfer="pack")
    with config.use_target(target):
        monkeypatch.setenv("PYRITE_GPU_KERNEL_BUNDLE", "/local/custom/bundle")
        block = pack.unpack_block(verify_gpu=True)
        assert 'export PYRITE_GPU_KERNEL_BUNDLE_REPORT="$JOBDIR/gpu-kernel-bundle"' in block
        assert "/local/custom/bundle" not in block
        monkeypatch.setenv("PYRITE_GPU_KERNEL_BUNDLE", "off")
        assert "export PYRITE_GPU_KERNEL_BUNDLE=off" in pack.unpack_block(verify_gpu=True)
        assert "PYRITE_GPU_KERNEL_BUNDLE" not in pack.unpack_block()
