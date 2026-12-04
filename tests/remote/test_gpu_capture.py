"""Remote GPU capture job rendering, submission preview and artifact pull (#1624)."""

import subprocess
import tarfile

import pytest

from pyrite.remote import config, gpu_capture, lifecycle, transport

ARGS = ["--ncu", "--kernel", "^brems_", "--env", "PYRITE_X=a b; rm -rf /", "--", "-m", "m"]


def test_capture_payload_forwards_quoted_args_scratch_tmpdir_and_bundle():
    script = gpu_capture.capture_payload("j", "probe", ARGS)

    assert f"{config.shell_job_run()} python -u -m pyrite._dev performance capture probe" in script
    assert '--output-dir "$OUTDIR/run"' in script
    assert config.shell_word("PYRITE_X=a b; rm -rf /") in script
    assert 'scratch_root="/scratch/${USER:-$(id -un)}"' in script
    assert 'export TMPDIR="$JOBDIR/tmp"' in script
    assert "probe.gpu-capture.tar.gz" in script and "probe.gpu-report.json" in script
    assert "sha256sum > SHA256SUMS" in script
    assert "FAILED (capture exit $capture_rc)" in script
    syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr


def test_capture_bundle_includes_both_passes_and_checksums(tmp_path, monkeypatch):
    jobdir = tmp_path / "job"
    jobdir.mkdir()
    outdir = tmp_path / "output"
    monkeypatch.setattr(config, "remote_path", lambda *_: str(jobdir))
    monkeypatch.setattr(config, "remote_output_path", lambda *_: str(outdir))
    monkeypatch.setattr(config, "shell_remote_dir", lambda: config.shell_word(str(tmp_path)))
    monkeypatch.setattr(gpu_capture.scripts, "_pixi_install_block", lambda **_: "")
    monkeypatch.setattr(gpu_capture, "_tables_preflight_block", lambda: "")
    monkeypatch.setattr(config, "shell_job_run", lambda: "fake_capture")
    monkeypatch.setenv("USER", f"pyrite-test-{tmp_path.name}")
    fake_capture = """\
fake_capture() {
  for pass in nsys ncu; do
    dir="$OUTDIR/run/workload/$pass"
    mkdir -p "$dir"
    echo "$pass" > "$dir/SHA256SUMS"
  done
}
"""
    payload = fake_capture + gpu_capture.capture_payload("job", "probe", ARGS)
    subprocess.run(["bash"], input=payload, text=True, check=True)

    run = outdir / "run"
    subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=run, check=True)
    with tarfile.open(outdir / "probe.gpu-capture.tar.gz") as bundle:
        with bundle.extractfile("run/SHA256SUMS") as checksums:
            manifest = checksums.read().decode()
        for pass_name in ("nsys", "ncu"):
            name = f"workload/{pass_name}/SHA256SUMS"
            assert f"./{name}" in manifest
            with bundle.extractfile(f"run/{name}") as output:
                assert output.read().decode().strip() == pass_name


def test_capture_payload_quotes_hostile_remote_dir(monkeypatch):
    monkeypatch.setattr(config, "REMOTE_DIR", '/safe"; SENTINEL_REMOTE_DIR; #')

    script = gpu_capture.capture_payload("j", "probe", ARGS)

    assert f"JOBDIR={config.shell_word(config.remote_path(config.JOBS_SUBDIR, 'j'))}" in script
    syntax = subprocess.run(["bash", "-n"], input=script, capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr


def test_capture_payload_rejects_unsafe_name():
    with pytest.raises(SystemExit):
        gpu_capture.capture_payload("j", "probe; rm", ARGS)


def test_capture_metadata_reserves_no_checkpoints():
    meta = gpu_capture.capture_metadata("j", "probe", ARGS)

    assert "materials: \n" in meta
    assert "gpu_capture: probe" in meta


def test_dry_run_prints_job_without_ssh_or_sync(monkeypatch, capsys):
    monkeypatch.setattr(transport, "sync_code", lambda: pytest.fail("dry-run must not sync"))
    monkeypatch.setattr(
        transport.subprocess, "run", lambda *a, **kw: pytest.fail("dry-run must not ssh")
    )

    jobid = gpu_capture.start_gpu_capture("probe", ARGS, time_limit_minutes=30, dry_run=True)

    out = capsys.readouterr().out
    assert jobid in out
    assert "#SBATCH --time=30" in out
    assert "#SBATCH --job-name=pyrite-gpucap-probe" in out


def test_submission_stages_and_submits_without_reservations(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(transport, "sync_code", lambda: calls.append("sync"))
    monkeypatch.setattr(
        gpu_capture,
        "_stage_job_script",
        lambda jobid, stems, upload, script, **kw: calls.append(("stage", stems)),
    )
    monkeypatch.setattr(
        gpu_capture,
        "_submit_staged_job",
        lambda jobid, stems: calls.append(("submit", stems)) or "77",
    )

    gpu_capture.start_gpu_capture("probe", ARGS)

    assert calls == ["sync", ("stage", []), ("submit", [])]
    out = capsys.readouterr().out
    assert "pyrite remote performance pull probe" in out


def test_non_nvidia_target_is_refused(monkeypatch):
    monkeypatch.setattr(config, "remote_gpu_vendor", lambda: "amd")

    with pytest.raises(SystemExit, match="NVIDIA target"):
        gpu_capture.start_gpu_capture("probe", ARGS, dry_run=True)


def test_amd_capture_dry_run_forwards_vendor_and_compute_flags(monkeypatch, capsys):
    monkeypatch.setattr(config, "remote_gpu_vendor", lambda: "amd")
    args = ["--vendor", "amd", "--rocprof-compute", "--kernel", "^fp64_band$", "--", "probe.py"]
    gpu_capture.start_gpu_capture("probe", args, dry_run=True, vendor="amd")
    assert " ".join(config.shell_word(arg) for arg in args) in capsys.readouterr().out


def test_performance_pull_fetches_capture_bundle_and_report(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(
        transport,
        "_ssh_capture",
        lambda _command: (
            "base\tjob-9\tprobe.gpu-capture.tar.gz\nbase\tjob-9\tprobe.gpu-report.json\n"
        ),
    )
    monkeypatch.setattr(
        transport, "_ssh_download", lambda _c, destination, **_k: destination.write_bytes(b"x")
    )

    pulled = lifecycle.pull_performance_profile("probe")

    root = tmp_path / "pyrite-output" / "performance" / "probe" / "job-9"
    assert pulled == [root / "probe.gpu-capture.tar.gz", root / "probe.gpu-report.json"]
