"""Offline pack identity, target policy, staging and shell rendering."""

import hashlib
import shutil
import subprocess
import tarfile
from dataclasses import replace
from pathlib import Path

import pytest

from pyrite.energy_grid import convergence_job
from pyrite.remote import _environment_pack as pack
from pyrite.remote import config, queue, scripts, targets, transport

LOCK = b"""environments:
  default:
    packages:
      linux-64:
      - pypi: ./
      - pypi: https://example.org/example-1-py3-none-any.whl
  nvidia:
    packages:
      linux-64-cuda:
      - pypi: ./
packages:
- pypi: ./
  name: pyrite-mc
- pypi: https://example.org/example-1-py3-none-any.whl
  name: example
"""


def test_pack_selection_and_keys():
    digest, platform = pack.lock_selection(LOCK, "default")
    assert digest == hashlib.sha256(LOCK).hexdigest()
    assert platform == "linux-64"
    assert pack.lock_selection(LOCK, "nvidia")[1] == "linux-64-cuda"
    assert pack.lock_selection(LOCK + b"\n", "default")[0] != digest
    identity = pack.PackIdentity(digest, "default", platform, "a" * 64)
    changed = replace(identity, code_digest="b" * 64)
    assert identity.key == changed.key
    assert identity.wheel_key != changed.wheel_key
    assert identity.key != replace(identity, lock_hash="c" * 64).key
    rebuilt = replace(identity, build_digest="d" * 64)
    assert rebuilt.key != identity.key
    assert len(rebuilt.key) == len(identity.key)
    assert identity.dependency_prefix_key == changed.dependency_prefix_key
    assert identity.project_prefix_key != changed.project_prefix_key
    for other in (
        replace(identity, lock_hash="c" * 64),
        replace(identity, environment="nvidia"),
        replace(identity, platform="linux-64-cuda"),
    ):
        assert identity.dependency_prefix_key != other.dependency_prefix_key
        assert identity.project_prefix_key != other.project_prefix_key


def test_ferrite_wheel_identity_tracks_bytes_and_preserves_dependency_key(monkeypatch, tmp_path):
    (tmp_path / "pixi.lock").write_bytes(LOCK)
    monkeypatch.setattr(config, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(config, "remote_environment", lambda: "default")
    monkeypatch.setattr(transport, "_sync_entries", lambda **kwargs: [])
    monkeypatch.delenv("PYRITE_FERRITE_WHEEL", raising=False)
    standard = pack.pack_identity()

    wheel = tmp_path / "pyrite_ferrite-0.1.0-cp313-abi3-linux_x86_64.whl"
    monkeypatch.setenv("PYRITE_FERRITE_WHEEL", str(wheel))
    with pytest.raises(SystemExit, match="must point to a built pyrite-ferrite wheel"):
        pack.pack_identity()
    wheel.write_bytes(b"first build")
    first = pack.pack_identity()
    wheel.write_bytes(b"second build")
    second = pack.pack_identity()

    assert first.ferrite_wheel_digest == hashlib.sha256(b"first build").hexdigest()
    assert (
        standard.dependency_prefix_key
        == first.dependency_prefix_key
        == second.dependency_prefix_key
    )
    assert (
        len({standard.project_prefix_key, first.project_prefix_key, second.project_prefix_key}) == 3
    )


def test_nonwheel_dependency_is_not_silently_dropped():
    with pytest.raises(SystemExit, match="non-wheel dependencies: example"):
        pack.lock_selection(LOCK.replace(b"-py3-none-any.whl", b".tar.gz"), "default")


def test_target_mode():
    assert config.RemoteTarget(host="box").env_transfer == "install"
    assert targets.stored_target({"host": "box", "env_transfer": "pack"}).env_transfer == "pack"
    assert "env_transfer" in targets._FIELDS
    with pytest.raises(ValueError, match="env_transfer"):
        config.RemoteTarget(host="box", env_transfer="bad")


def test_pack_rejects_py_spy_before_submission():
    target = config.RemoteTarget(host="box", env_transfer="pack")
    with config.use_target(target):
        with pytest.raises(SystemExit, match="requires env_transfer=install"):
            queue._ProfilingModes(py_spy=True)._validate_py_spy(chunked=False)
        with pytest.raises(ValueError, match="requires env_transfer=install"):
            scripts._queue_script("job", ["hopg"], True, 1, performance_profile="p", py_spy=True)


def test_job_blocks(monkeypatch):
    target = config.RemoteTarget(host="box", remote_dir="/shared/pyrite", pixi="pixi")
    identity = pack.PackIdentity("a" * 64, "nvidia", "linux-64-cuda", "b" * 64)
    monkeypatch.setattr(pack, "pack_identity", lambda: identity)
    with config.use_target(target):
        install = scripts._pixi_install_block(once=True)
        assert "install --locked -e nvidia" in install
        assert config.shell_job_run() == config.shell_remote_run()
    with config.use_target(replace(target, env_transfer="pack")):
        unpack = scripts._pixi_install_block(once=True)
        assert "pixi-unpack --shell bash" in unpack
        assert identity.dependency_prefix_key in unpack
        assert identity.project_prefix_key in unpack
        assert "-I -m venv --system-site-packages" in unpack
        assert "-m pip --isolated install --no-index --no-deps" in unpack
        assert "PIP_CONFIG_FILE=/dev/null" in unpack
        assert "tar -xf" in unpack
        assert "timing: pack dependencies" in unpack
        assert "timing: pack project" in unpack
        assert "install --locked" not in unpack
        assert "linux-64-cuda" in unpack
        assert identity.lock_hash in unpack
        assert "synced code mismatch" in unpack
        assert "$HOME/.pixi/bin" in unpack
        assert config.shell_job_run() == "env"
        assert config.shell_job_python() == '"$PYRITE_PACK_PREFIX/env/bin/python"'
        assert config.shell_remote_run() != "env"
    if shutil.which("bash"):
        subprocess.run(["bash", "-n"], input=unpack, text=True, check=True)


def test_remote_cache_hit_does_not_build_or_upload(monkeypatch, tmp_path):
    target = config.RemoteTarget(host="login", transfer_host="dtn", remote_dir="/shared/pyrite")
    calls = []

    def capture(command, *, host=None):
        calls.append((command, host))
        return "present\n"

    def unexpected(*args, **kwargs):
        pytest.fail("cache hit must not build or transfer")

    monkeypatch.setattr(pack.transport, "_ssh_capture", capture)
    monkeypatch.setattr(pack.transport, "_run", unexpected)
    with config.use_target(target):
        pack._stage_artifact(tmp_path / "pack.tar", "/shared/pack.tar", unexpected)
    assert calls == [('if test -s "/shared/pack.tar"; then echo present; fi', "dtn")]


@pytest.mark.parametrize(
    "command", ["start", "start-windows", "start-precision", "start-bandwidth"]
)
def test_convergence_jobs_run_in_the_unpacked_environment(command, monkeypatch, capsys):
    target = config.RemoteTarget(
        host="box", remote_dir="/shared/pyrite", pixi="pixi", env_transfer="pack"
    )
    identity = pack.PackIdentity("a" * 64, "nvidia", "linux-64-cuda", "b" * 64)
    monkeypatch.setattr(pack, "pack_identity", lambda: identity)
    with config.use_target(target):
        convergence_job.main([command, "--dry-run", "--json-out", "report.json"])
    script = capsys.readouterr().out
    assert "PYRITE_PACK_PREFIX=" in script
    assert "env python -m pyrite.energy_grid." in script
    assert "run --as-is" not in script
    assert "install --locked" not in script


def test_missing_pixi_pack_is_a_clear_error(monkeypatch, tmp_path):
    identity = pack.PackIdentity("a" * 64, "default", "linux-64", "b" * 64)
    monkeypatch.setattr(pack.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit, match="pixi global install pixi-pack"):
        pack._build_dependencies(identity, tmp_path / "dependencies.tar")


def test_missing_build_package_is_a_clear_error(monkeypatch, tmp_path):
    def missing(name):
        raise pack.PackageNotFoundError(name)

    identity = pack.PackIdentity("a" * 64, "default", "linux-64", "b" * 64)
    monkeypatch.setattr(pack, "distribution", missing)
    with pytest.raises(SystemExit, match="Pixi default env"):
        pack._build_wheel(identity, tmp_path / "project-wheel.tar")


@pytest.mark.parametrize(
    ("mode", "tool", "unwanted"),
    [("install", '"pixi"', "pixi-unpack"), ("pack", "pixi-unpack", '"pixi"')],
)
def test_sync_requires_only_the_tool_the_job_runs(mode, tool, unwanted, monkeypatch):
    commands = []

    def capture(command, *, host=None):
        commands.append(command)
        return transport._PIXI_MISSING_MARK + "\n"

    monkeypatch.setattr(transport, "_ssh_capture", capture)
    target = config.RemoteTarget(host="box", pixi="pixi", remote_dir="/r", env_transfer=mode)
    with config.use_target(target):
        with pytest.raises(SystemExit, match=rf"{tool.strip(chr(34))} not found on box"):
            transport._remote_inventories(artifacts=False, tables=True)
    probe = commands[0].split(transport._PIXI_MISSING_MARK)[0]
    assert f"command -v {tool} " in probe
    assert unwanted not in probe


def test_local_cache_reuses_completed_archive(tmp_path):
    archive = tmp_path / "cache" / "dependencies.tar"
    calls = []

    def build(output: Path):
        calls.append(output)
        output.write_bytes(b"pack")

    pack._cache_file(archive, build)
    pack._cache_file(archive, build)
    assert archive.read_bytes() == b"pack"
    assert len(calls) == 1


def test_rocm_pack_selects_matching_locked_sdk():
    lock = (config.LOCAL_ROOT / "pixi.lock").read_bytes()
    selection = pack.lock_selection(lock, "runtime-amd-gfx1151")
    assert selection[1] == "linux-64"
    with pytest.raises(SystemExit, match="matching single-target"):
        pack.lock_selection(
            lock.replace(b"runtime-amd-gfx1151:", b"runtime-amd-gfx1201:"),
            "runtime-amd-gfx1201",
        )
    with pytest.raises(SystemExit, match="non-wheel dependencies: cupy"):
        pack.lock_selection(lock, "runtime-amd")


def test_pack_amd_uses_the_sdk_and_profiler_without_host_setup(monkeypatch):
    identity = pack.PackIdentity("a" * 64, "runtime-amd-gfx1151", "linux-64", "b" * 64, "c" * 64)
    target = config.RemoteTarget(
        host="box",
        remote_dir="/shared/pyrite",
        gpu_vendor="amd",
        environment=identity.environment,
        env_transfer="pack",
    )
    monkeypatch.setattr(pack, "pack_identity", lambda: identity)
    with config.use_target(target):
        assert scripts._amd_prelude() == "export PYRITE_MC_BACKEND=rocm"
        unpack = scripts._pixi_install_block(once=True)
        helper = pack.unpack_block()
    assert identity.profiler.dependency_prefix_key in unpack
    assert identity.dependency_prefix_key in unpack
    assert "_pyrite_rocm_activate_wheels" in unpack
    assert "PYRITE_ROCM_EXPECTED_ARCH=gfx1151" in unpack
    assert "rocm_provision.sh" not in unpack
    assert "_pyrite_rocm_smoke" not in helper
    subprocess.run(["bash", "-n"], input=unpack, text=True, check=True)

    with config.use_target(replace(target, env_transfer="install")):
        with pytest.raises(SystemExit, match="requires env_transfer=pack"):
            config.shell_remote_install()


@pytest.mark.parametrize("stale_wheel", [False, True])
def test_amd_dependency_pack_injects_both_verified_wheels(monkeypatch, tmp_path, stale_wheel):
    lock = (config.LOCAL_ROOT / "pixi.lock").read_bytes()
    digest, platform = pack.lock_selection(lock, "runtime-amd-gfx1151")
    identity = pack.PackIdentity(digest, "runtime-amd-gfx1151", platform, "a" * 64)
    monkeypatch.setattr(pack, "_local_cache", lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(pack.shutil, "which", lambda name: name)
    build_args = []
    wheels = [tmp_path / name for name in ("cupy-hip.whl", "rocm-helper.whl")]
    for wheel in wheels:
        wheel.write_bytes(b"verified wheel")
    old = tmp_path / "old.whl"
    old.write_bytes(b"other architecture")
    output = tmp_path / "dependencies.tar"

    def rocm_wheels(arch):
        assert arch == "gfx1151"
        return [str(wheel) for wheel in wheels]

    def pixi_pack(args, **_):
        build_args.extend(args)
        with tarfile.open(output, "w") as archive:
            archive.add(old if stale_wheel else wheels[0], arcname=f"pypi/{wheels[0].name}")
            archive.add(wheels[1], arcname=f"pypi/{wheels[1].name}")

    monkeypatch.setattr(pack, "_rocm_wheels", rocm_wheels)
    monkeypatch.setattr(pack.subprocess, "run", pixi_pack)
    if stale_wheel:
        with pytest.raises(SystemExit, match="embedded a different wheel for cupy"):
            pack._build_dependencies(identity, output)
    else:
        pack._build_dependencies(identity, output)
    assert build_args[-3:] == ["--inject", *map(str, wheels)]
