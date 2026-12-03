"""CPU-only remote targets (``gpu_vendor = "none"``, #1654); no network."""

import json
import subprocess

import click
import pytest

from pyrite.cli.commands import remote_targets
from pyrite.console import config as store
from pyrite.remote import config, gpu_capture, scripts, targets
from pyrite.remote import queue as lifecycle_queue
from tests.helpers.cli import assert_clean_result, invoke
from tests.remote.test_queue_modes import _MONOLITHIC, _PERF


def _cpu_target(**fields):
    return config.RemoteTarget(
        host="cluster",
        remote_dir="/srv/pyrite",
        pixi="pixi",
        gpu_vendor="none",
        partition="cpu",
        **fields,
    )


@pytest.fixture
def configured(monkeypatch, tmp_path):
    monkeypatch.setattr(store, "CONFIG_PATH", tmp_path / "config.toml")
    monkeypatch.delenv("PYRITE_REMOTE_TARGET", raising=False)
    monkeypatch.setattr(config, "_remote_home", lambda host: "/home/remote")
    # tests/conftest.py pins the flat override to gpu:1; use the real precedence chain.
    monkeypatch.setattr(config, "SLURM_GRES", None)


def test_cpu_target_batch_script_requests_no_gpu_and_runs_runtime_cpu():
    with config.use_target(_cpu_target()):
        script = scripts._slurm_batch_script("j", "echo payload", job_name="pyrite-j")
        block = scripts._pixi_install_block()
        run = config.shell_remote_run()

    assert "--gres" not in script
    assert "#SBATCH --partition=cpu\n" in script
    assert "export PYRITE_MC_BACKEND=cpu" in script
    assert 'echo "gpu_vendor: none"' in script and 'echo "gpus: 0"' in script
    for probe in ("nvidia-smi", "rocm-smi", "rocminfo", "module "):
        assert probe not in script
    assert '"pixi" install --locked -e runtime-cpu >>' in block
    assert run == '"pixi" run --as-is -e runtime-cpu'
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)


def test_explicit_environment_overrides_the_cpu_default():
    with config.use_target(_cpu_target(environment="svml")):
        assert config.remote_environment() == "svml"


@pytest.mark.parametrize("vendor", ["none", " None "])
def test_vendor_spelling(vendor):
    assert config.validate_slurm_setting("remote.gpu_vendor", vendor) == "none"


def test_invalid_vendor_names_the_none_choice():
    with pytest.raises(ValueError, match="nvidia, amd, intel, or none"):
        config.validate_slurm_setting("remote.gpu_vendor", "cpu")


@pytest.mark.parametrize(
    "gres", ["gpu:1", "gpu", "gpu:a100:2", "lscratch:1,gpu:1", "shard:1", "mps:50"]
)
def test_cpu_target_refuses_a_gpu_gres(gres):
    with pytest.raises(ValueError, match="requests a GPU but gpu_vendor is none"):
        _cpu_target(gres=gres)


@pytest.mark.parametrize(
    ("gres", "kept"),
    [("", ""), ("gpu:0", ""), ("gpu:a100:0", ""), ("lscratch:10,gpu:0", "lscratch:10")],
)
def test_cpu_target_gres_keeps_only_non_gpu_items(gres, kept):
    target = _cpu_target(gres=gres)
    assert target.gres == kept
    with config.use_target(target):
        script = scripts._slurm_batch_script("j", "true", job_name="pyrite-j")
    assert ("--gres=" + kept in script) if kept else ("--gres" not in script)


def test_gpu_targets_keep_their_default_gres_and_environment():
    target = config.RemoteTarget(host="cluster", remote_dir="/srv/pyrite", pixi="pixi")
    assert (target.gpu_vendor, target.gres) == ("nvidia", "gpu:1")
    with config.use_target(target):
        script = scripts._slurm_batch_script("j", "true", job_name="pyrite-j")
        assert config.remote_environment() == "nvidia"
    assert "#SBATCH --gres=gpu:1\n#SBATCH --time=" in script
    assert "export PYRITE_MC_BACKEND" not in script


def test_flat_config_cpu_vendor_drops_the_default_gres(monkeypatch, configured):
    monkeypatch.setattr(config, "REMOTE_GPU_VENDOR", "none")
    assert config.slurm_gres() == ""
    assert config.remote_environment() == "runtime-cpu"
    script = scripts._slurm_batch_script("j", "true", job_name="pyrite-j")
    assert "--gres" not in script and "PYRITE_MC_BACKEND=cpu" in script
    monkeypatch.setattr(config, "SLURM_GRES", "gpu:1")
    with pytest.raises(SystemExit, match="requests a GPU but gpu_vendor is none"):
        config.slurm_gres()


def test_stored_cpu_target_roundtrip(configured):
    targets.save_target("cpu", {"host": "box", "gpu_vendor": "none", "partition": "cpu"})
    loaded = targets.resolve_target("cpu")
    assert (loaded.gpu_vendor, loaded.gres) == ("none", "")
    with pytest.raises(ValueError, match="requests a GPU"):
        targets.save_target("bad", {"host": "box", "gpu_vendor": "none", "gres": "gpu:1"})
    assert "bad" not in targets.named_targets()


def test_editing_the_vendor_toggles_the_default_gres(configured):
    targets.save_target("t", {"host": "box"})
    assert targets.resolve_target("t").gres == "gpu:1"
    assert targets.save_target("t", {"gpu_vendor": "none"}, edit=True).gres == ""
    assert targets.resolve_target("t").gres == ""
    assert targets.save_target("t", {"gpu_vendor": "amd"}, edit=True).gres == "gpu:1"


def test_editing_an_explicit_gpu_gres_to_none_is_refused(configured):
    targets.save_target("t", {"host": "box", "gres": "gpu:2"})
    with pytest.raises(ValueError, match="requests a GPU"):
        targets.save_target("t", {"gpu_vendor": "none"}, edit=True)


def test_target_cli_displays_none(configured):
    assert_clean_result(
        invoke(remote_targets.command, ["add", "cpu", "--host", "box", "--gpu-vendor", "none"])
    )
    shown = invoke(remote_targets.command, ["show", "cpu", "--output", "json"])
    assert_clean_result(shown)
    assert json.loads(shown.stdout)["gpu_vendor"] == "none"
    assert json.loads(shown.stdout)["gres"] == ""
    listed = invoke(remote_targets.command, ["list"])
    assert_clean_result(listed)
    assert "none" in listed.stdout
    refused = invoke(
        remote_targets.command,
        ["add", "bad", "--host", "box", "--gpu-vendor", "none", "--gres", "gpu:1"],
    )
    assert refused.exit_code != 0


def test_gpu_only_commands_fail_with_a_usage_error_on_a_cpu_target(monkeypatch):
    with config.use_target(_cpu_target()):
        with pytest.raises(click.UsageError, match="nsys needs a GPU") as nsys:
            lifecycle_queue.start_queue(["hopg"], nsys=True, **_PERF, **_MONOLITHIC)
        with pytest.raises(click.UsageError, match="gpu capture needs a GPU") as capture:
            gpu_capture.start_gpu_capture("probe", [], dry_run=True)
    assert nsys.value.exit_code == capture.value.exit_code == 2


def test_named_cpu_target_ignores_a_flat_store_gres(configured, monkeypatch):
    """A flat ``[remote] gres`` is the GPU default; it must not break a CPU-only target."""
    store.set_stored("remote.gres", "gpu:1")
    targets.save_target("cpu", {"host": "box", "gpu_vendor": "none", "partition": "cpu"})
    assert targets.resolve_target("cpu").gres == ""
    assert_clean_result(invoke(remote_targets.command, ["show", "cpu"]), stdout=None)
    assert targets.save_target("t", {"host": "box"}).gres == "gpu:1"
    # An explicit per-call (environment) gres is still checked.
    monkeypatch.setenv("PYRITE_REMOTE_GRES", "gpu:1")
    with pytest.raises(ValueError, match="requests a GPU"):
        targets.save_target("cpu2", {"host": "box", "gpu_vendor": "none"})


def test_flat_cpu_vendor_with_a_flat_store_gres_is_a_conflict(configured, monkeypatch):
    monkeypatch.setattr(config, "REMOTE_GPU_VENDOR", "none")
    store.set_stored("remote.gres", "gpu:1")
    with pytest.raises(SystemExit, match="requests a GPU but gpu_vendor is none"):
        config.slurm_gres()


def test_stored_non_string_vendor_is_a_config_error(configured):
    document = store._load_document()
    document.setdefault("remote", {}).setdefault("targets", {})["bad"] = {
        "host": "box",
        "gpu_vendor": 1,
    }
    store._write_document(document)
    with pytest.raises(store.ConfigError, match=r"invalid remote\.targets\.bad"):
        targets.named_targets()
