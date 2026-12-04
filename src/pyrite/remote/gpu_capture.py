"""Remote GPU profiler captures (``pyrite-dev performance capture --remote``).

One SLURM job runs the same ``pyrite-dev performance capture`` command on the
worker, in the synced (or pinned) deployment, with the job's pixi
environment and a job-local ``TMPDIR`` (node scratch when available; Nsight
keeps session files there, and a shared ``/tmp/nvidia`` may belong to another
user, #1396). The capture directory is checksummed and bundled as
``<NAME>.gpu-capture.tar.gz`` next to a copy of its ``report.json``
(``<NAME>.gpu-report.json``) under the job's performance directory, where
``pyrite remote performance pull NAME`` finds both, in the base checkout or any
pinned deployment (#1630). A capture writes no
checkpoints and reserves none.
"""

from __future__ import annotations

from ..console import dashboard as presentation
from . import config, scripts, transport
from ._table_preflight import _tables_preflight_block
from .jobs import _stage_job_script, _submit_staged_job
from .reporting import report

BUNDLE_SUFFIX = ".gpu-capture.tar.gz"
REPORT_SUFFIX = ".gpu-report.json"
DEFAULT_TIME_LIMIT_MINUTES = 60


def capture_payload(jobid: str, name: str, capture_args: list[str]) -> str:
    """Job body running one capture and bundling its directory."""
    transport._check_shell_tokens([jobid, name])
    jobdir = config.remote_path(config.JOBS_SUBDIR, jobid)
    outdir = config.remote_output_path("performance", jobid, name)
    words = " ".join(config.shell_word(arg) for arg in capture_args)
    return f"""JOBDIR={config.shell_word(jobdir)}
OUTDIR={config.shell_word(outdir)}
cd {config.shell_remote_dir()} || exit 1
echo "started: $(date -Is)" >> "$JOBDIR/meta"
{scripts._pixi_install_block(once=True)}
{_tables_preflight_block()}
scratch_root="/scratch/${{USER:-$(id -un)}}"
if [ -d "$scratch_root" ] && [ -w "$scratch_root" ]; then
  export TMPDIR="$scratch_root/jobs/${{SLURM_JOB_ID:-$JOBID}}"
else
  export TMPDIR="$JOBDIR/tmp"
fi
mkdir -p "$TMPDIR" "$OUTDIR"
echo "running gpu capture {name} since $(date -Is)" > "$JOBDIR/state"
capture_rc=0
# Activated environment (CUDA_PATH etc.): a profiling build compiles kernels
# cold into its own cache, so NVRTC needs the toolkit headers activation exposes.
{config.shell_job_run()} python -u -m pyrite._dev performance capture {name} \\
  --output-dir "$OUTDIR/run" {words} >> "$JOBDIR/log" 2>&1 || capture_rc=$?
if [ -d "$OUTDIR/run" ]; then
  (cd "$OUTDIR/run" && find . -type f ! -path ./SHA256SUMS -print0 | sort -z \\
    | xargs -0 sha256sum > SHA256SUMS)
  [ -f "$OUTDIR/run/report.json" ] && cp "$OUTDIR/run/report.json" "$OUTDIR/{name}{REPORT_SUFFIX}"
  tar -czf "$OUTDIR/{name}{BUNDLE_SUFFIX}" -C "$OUTDIR" run >> "$JOBDIR/log" 2>&1 \\
    || echo "WARNING: bundle failed; $OUTDIR/run remains" >> "$JOBDIR/log"
fi
rm -rf "$TMPDIR"
if [ "$capture_rc" -ne 0 ]; then
  echo "FAILED (capture exit $capture_rc) $(date -Is)" > "$JOBDIR/state"
  exit 1
fi
echo "done $(date -Is)" > "$JOBDIR/state"
"""


def capture_metadata(jobid: str, name: str, capture_args: list[str]) -> str:
    """Static job metadata; a capture owns no checkpoint stems."""
    return "\n".join(
        [
            f"job: {jobid}",
            "materials: ",
            "quick: False",
            f"performance_profile: {name}",
            f"gpu_capture: {name}",
            f"gpu_capture_args: {' '.join(config.shell_word(a) for a in capture_args)}",
            "",
        ]
    )


def start_gpu_capture(
    name: str,
    capture_args: list[str],
    *,
    time_limit_minutes: int = DEFAULT_TIME_LIMIT_MINUTES,
    no_sync: bool = False,
    dry_run: bool = False,
    vendor: str = "nvidia",
) -> str:
    """Submit one capture job; return its job id (preview only with ``dry_run``)."""
    config.require_gpu_target("gpu capture")
    if config.remote_gpu_vendor() != vendor:
        label = "an NVIDIA" if vendor == "nvidia" else "an AMD"
        raise SystemExit(f"gpu capture requires {label} target (remote.gpu_vendor={vendor})")
    if time_limit_minutes < 1:
        raise SystemExit("time limit must be at least 1 minute")
    jobid = scripts._new_jobid()
    jobdir = config.remote_path(config.JOBS_SUBDIR, jobid)
    payload = capture_payload(jobid, name, capture_args)
    script = scripts._slurm_batch_script(
        jobid,
        payload,
        job_name=f"pyrite-gpucap-{name}",
        time_limit=str(time_limit_minutes),
    )
    upload = scripts._write_job_script_command(jobdir, capture_metadata(jobid, name, capture_args))
    if dry_run:
        report(f"# gpu capture job {jobid}: {name}")
        report(f"# --- ssh {config.remote_host()}: {upload} <<\n")
        report(script)
        report(f"# --- ssh {config.remote_host()}: {scripts._submit_slurm_command(jobid, [])}")
        return jobid
    if not no_sync:
        transport.sync_code()
    _stage_job_script(jobid, [], upload, script, supports_pack=True)
    scheduler_id = _submit_staged_job(jobid, [])
    report(
        f"\nJOB {jobid} · SUBMITTED\n"
        + presentation.format_fields(
            [
                ("SLURM", scheduler_id),
                ("Host", config.remote_host()),
                ("Workload", f"GPU capture {name}"),
                ("Monitor", f"pyrite remote job attach {jobid}"),
                ("Logs", f"pyrite remote job logs {jobid}"),
                ("Pull", f"pyrite remote performance pull {name}  (after completion)"),
                (
                    "Bundle",
                    config.remote_output_path("performance", jobid, name, f"{name}{BUNDLE_SUFFIX}"),
                ),
                ("Report", f"pyrite-dev performance report PATH/{name}{REPORT_SUFFIX}"),
            ]
        )
    )
    return jobid
