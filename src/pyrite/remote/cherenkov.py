"""One reserved optical campaign per SLURM allocation, without a catalog profile."""

from .._util.hashing import canonical_json_bytes
from . import config, jobs, lifecycle, scripts, state, transport, viewer
from ._queue_scripts import _forwarded_env_exports, _trajectory_flags
from ._table_preflight import _tables_preflight_block
from .reporting import report
from .trajectories import capture_root


def _payload(
    request, *, recompute, no_cache, trajectories, overwrite_trajectories, trajectory_storage
):
    # Canonical JSON occupies one ASCII line beginning with '{'. A quoted
    # delimiter leaves quotes, dollar signs and backticks in provenance inert.
    record = canonical_json_bytes(request).decode("ascii")
    root = None if trajectories is None else capture_root(trajectories)
    flags = _trajectory_flags(root, overwrite_trajectories, trajectory_storage)
    flags += " --recompute" if recompute else " --no-cache" if no_cache else ""
    return f"""cd {config.shell_remote_dir()} || exit 1
echo "started: $(date -Is)" >> "$JOBDIR/meta"
{_forwarded_env_exports()}
export PYRITE_TRAJECTORY_SIZE_REPORT=1
{scripts._pixi_install_block(once=True, validate_explicit_gpu=True)}
{_tables_preflight_block()}
cat > "$JOBDIR/cherenkov.json" <<'PYRITE_OPTICAL_INPUT' || exit 1
{record}
PYRITE_OPTICAL_INPUT
echo "running sio2 since $(date -Is)" > "$JOBDIR/state"
{config.shell_job_run()} pyrite run --cherenkov "$JOBDIR/cherenkov.json" --output json --progress-file "$JOBDIR/progress/sio2.json"{flags} \\
  >> "$JOBDIR/log" 2>&1 || exit $?
echo "completed: sio2" >> "$JOBDIR/log"
echo "done [1/1] $(date -Is)" > "$JOBDIR/state"
"""


def submit_cherenkov(
    request,
    identity,
    *,
    no_sync,
    dry_run,
    detach,
    recompute,
    no_cache,
    trajectories,
    overwrite_trajectories,
    trajectory_storage,
):
    """Stage a pinned request, then optionally pull its exact unfiltered checkpoint."""
    from ..campaign.profiles import variant_stem

    vendor = config.remote_gpu_vendor()
    if vendor != config.NO_GPU and not (
        vendor == "nvidia" and config.single_gpu_gres(config.slurm_gres())
    ):
        raise ValueError("cherenkov requires a CPU target or one NVIDIA GPU")
    jobid = scripts._new_jobid()
    stem = variant_stem(identity)
    digest = identity["parameter_sha256"]
    payload = _payload(
        {**request, "parameter_sha256": digest},
        recompute=recompute,
        no_cache=no_cache,
        trajectories=trajectories,
        overwrite_trajectories=overwrite_trajectories,
        trajectory_storage=trajectory_storage,
    )
    script = scripts._slurm_batch_script(
        jobid,
        payload,
        job_name=f"pyrite-cherenkov-{jobid}",
        reservation_stems=[stem],
        time_limit="60",
        cpus_per_task=2,
        mem_per_cpu="4G",
    )
    jobdir = config.remote_path(config.JOBS_SUBDIR, jobid)
    metadata = (
        f"job: {jobid}\nkind: run\nmaterials: sio2\nquick: False\n"
        f"checkpoint_stem: {stem}\nparameter_sha256: {digest}\n"
    )
    if trajectories is not None:
        metadata += f"trajectories: {capture_root(trajectories)}\n"
    upload = scripts._write_job_script_command(jobdir, metadata)
    if dry_run:
        report(f"# Code upload: {not no_sync} · wait and pull: {not detach}")
        report(f"# --- ssh {config.remote_host()}: {upload} <<")
        report(script)
        report(f"# --- ssh {config.remote_host()}: {scripts._submit_slurm_command(jobid, [stem])}")
        return
    if not no_sync:
        transport.sync_code()
    jobs._stage_job_script(jobid, [stem], upload, script, supports_pack=True)
    scheduler_id = jobs._submit_staged_job(jobid, [stem])
    report(f"JOB {jobid} · SUBMITTED · SLURM {scheduler_id} · {stem}")
    report(f"pyrite remote job logs {jobid}")
    if detach:
        return
    if not viewer.attach(jobid) or not state._job_succeeded(jobid):
        raise RuntimeError(f"unable to confirm completion of {jobid}, skipping checkpoint pull")
    lifecycle.pull([stem], grid=False, no_sync=True, _expand_surveys=False)
    report(f"Read the local checkpoint with pyrite checkpoint cherenkov {stem}")
