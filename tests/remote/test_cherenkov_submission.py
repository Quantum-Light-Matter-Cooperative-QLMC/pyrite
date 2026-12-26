"""Optical jobs carry the local request, table pins and reserved checkpoint."""

import json
import subprocess

import numpy as np
import pytest
from click.testing import CliRunner

from pyrite.cli.commands.scan import command
from pyrite.config import Cherenkov
from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.remote import config, jobs, lifecycle, state, transport, viewer


@pytest.fixture
def disk(tmp_path):
    detector = CalibratedPulseEnergyDetector(
        np.array([1.5, 3.0]),
        np.array([0.5, 0.5]),
        1e8,
        "μm ' \nPYRITE_OPTICAL_INPUT\n$(echo unsafe) `echo unsafe` $USER",
    )
    path = tmp_path / "local input.json"
    path.write_text(
        json.dumps(
            dict(
                beam_energy_keV=[230],
                histories=1,
                seed=11,
                bunch_charge_pc=1,
                cherenkov=Cherenkov.silica(detector=detector, distance_um=1).to_record(),
            )
        ),
        encoding="utf-8",
    )
    return path


def _run(path, *flags, vendor="nvidia"):
    target = config.RemoteTarget(
        host="worker",
        remote_dir="/cluster/project",
        pixi="/opt/bin/pixi",
        gpu_vendor=vendor,
        environment="runtime-nvidia" if vendor == "nvidia" else "",
    )
    with config.use_target(target):
        return CliRunner().invoke(command, ["--cherenkov", path, "--remote", *flags])


def test_pinned_preview_forwards_cuda_and_validated_inputs(disk, monkeypatch):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_PRECISION", "fp64")
    result = _run(
        disk, "--deployment", "123456abcdef", "--dry-run", "--recompute", "--trajectories"
    )
    assert result.exit_code == 0, (result.output, result.exception)
    script = result.stdout
    assert str(disk) not in script
    assert "CODE_SHA=123456abcdef" in script
    assert "/deployments/123456abcdef/" in script
    assert "export PYRITE_MC_TRANSPORT_PRECISION=fp64" in script
    assert "export PYRITE_MC_BACKEND=cuda" in script
    assert "pyrite._device_launch cuda" in script
    assert "install --locked -e runtime-nvidia" in script
    assert "pyrite run --cherenkov" in script
    assert '--progress-file "$JOBDIR/progress/sio2.json"' in script
    assert (
        "trajectories: /cluster/project/deployments/123456abcdef/pyrite-output/trajectories"
        in script
    )
    assert "/pyrite-output/trajectories" in script and "--recompute" in script
    assert "pyrite._entry.scan" not in script
    assert "sio2@cherenkov-" in script
    assert config.PINNED_REVISION.get() is None


def test_payload_roundtrip_through_bash(tmp_path, disk, monkeypatch):
    """Even a newline and the delimiter in the calibration stay inert."""
    from pyrite.remote import cherenkov

    jobdir = tmp_path / "job"
    jobdir.mkdir()
    monkeypatch.setattr(config, "shell_remote_dir", lambda: config.shell_word(str(tmp_path)))
    monkeypatch.setattr(config, "shell_job_run", lambda: "fake_run")
    monkeypatch.setattr(cherenkov.scripts, "_pixi_install_block", lambda **_: "")
    monkeypatch.setattr(cherenkov, "_tables_preflight_block", lambda: "")
    data = json.loads(disk.read_text(encoding="utf-8"))
    payload = cherenkov._payload(
        data,
        recompute=False,
        no_cache=False,
        trajectories=None,
        overwrite_trajectories=False,
        trajectory_storage=None,
    )
    prefix = f"JOBDIR={config.shell_word(str(jobdir))}\nfake_run() {{ return 0; }}\n"
    subprocess.run(["bash"], input=prefix + payload, check=True, text=True)
    assert json.loads((jobdir / "cherenkov.json").read_text()) == data
    assert (jobdir / "state").read_text().startswith("done [1/1]")
    assert "completed: sio2" in (jobdir / "log").read_text().splitlines()
    failed = subprocess.run(
        ["bash"], input=prefix.replace("return 0", "return 17") + payload, text=True, check=False
    )
    assert failed.returncode == 17
    assert not (jobdir / "state").read_text().startswith("done")


@pytest.mark.parametrize("detach", [True, False])
def test_stage_reserve_and_pull_same_stem(monkeypatch, disk, detach):
    called = []
    monkeypatch.setattr(transport, "sync_code", lambda: called.append("sync"))

    def stage(jobid, stems, upload, script, **kwargs):
        assert kwargs["supports_pack"]
        [stem] = stems
        assert stem in upload and stem in script
        assert "PYRITE_MC_BACKEND=cpu" in script
        assert "runtime-cpu" in script
        subprocess.run(["bash", "-n"], input=script, text=True, check=True)
        record = json.loads(next(row for row in script.splitlines() if row.startswith('{"')))
        assert record.pop("parameter_sha256")[:12] == stem.split("-")[-1]
        assert record == json.loads(disk.read_text())
        called.append(("stage", jobid, stem))

    monkeypatch.setattr(jobs, "_stage_job_script", stage)
    monkeypatch.setattr(
        jobs,
        "_submit_staged_job",
        lambda jobid, stems: called.append(("submit", jobid, stems[0])) or "71",
    )
    monkeypatch.setattr(viewer, "attach", lambda _: True)
    monkeypatch.setattr(state, "_job_succeeded", lambda _: True)
    monkeypatch.setattr(lifecycle, "pull", lambda stems, **kw: called.append(("pull", stems, kw)))
    result = _run(disk, "--detach" if detach else "--wait", vendor="none")
    assert result.exit_code == 0, (result.output, result.exception)
    _, jobid, stem = called[1]
    expected = ["sync", ("stage", jobid, stem), ("submit", jobid, stem)]
    if not detach:
        expected.append(("pull", [stem], dict(grid=False, no_sync=True, _expand_surveys=False)))
    assert called == expected


def test_no_pull_when_remote_job_fails(monkeypatch, disk):
    monkeypatch.setattr(jobs, "_stage_job_script", lambda *args, **kw: None)
    monkeypatch.setattr(jobs, "_submit_staged_job", lambda *args, **kw: "71")
    monkeypatch.setattr(viewer, "attach", lambda _: True)
    monkeypatch.setattr(state, "_job_succeeded", lambda _: False)
    monkeypatch.setattr(lifecycle, "pull", lambda *args, **kw: pytest.fail("unexpected pull"))
    result = _run(disk, "--wait", "--no-sync")
    assert result.exit_code == 1, (result.output, result.exception)
    assert "skipping checkpoint pull" in result.stderr
