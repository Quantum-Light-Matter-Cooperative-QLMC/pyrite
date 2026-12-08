"""Runtime setup in generated remote queue payloads."""

from . import config


def _pixi_install_block(once: bool = False, *, validate_explicit_gpu: bool = False) -> str:
    """Bash that records environment-install wall time without changing exit semantics.

    ``pixi install --locked`` installs the target's pixi environment exactly as
    ``pixi.lock`` records it and refuses a stale lock. once=True guards the
    install behind a ``$JOBDIR/.synced`` sentinel so a self-resubmitting chunked
    chain installs on its FIRST slice only -- every later slice runs in the same
    checked-out tree with the same lockfile, so reinstalling is pure per-slice
    startup overhead. The sentinel is written only after a successful install,
    so a failed install still exits 1 and the next slice retries. Delete
    ``$JOBDIR/.synced`` to force a reinstall (e.g. after a mid-chain dependency
    bump).

    ``config.shell_remote_install`` owns the per-vendor install command."""
    vendor = config.remote_gpu_vendor()
    automatic = vendor == config.AUTO_GPU_VENDOR
    validation = _runtime_validation(vendor, validate_explicit_gpu)
    if config.remote_env_transfer() == "pack":
        from ._environment_pack import unpack_block

        return unpack_block(verify_gpu=True) + validation
    install = _auto_gpu_install() if automatic else config.shell_remote_install()
    sync = f"""pixi_install_start_ns=$(date +%s%N)
pixi_install_rc=0
{install} >> "$JOBDIR/log" 2>&1 || pixi_install_rc=$?
pixi_install_elapsed_ms=$((($(date +%s%N) - pixi_install_start_ns) / 1000000))
printf 'timing: pixi install %d.%03d s\\n' \
  "$((pixi_install_elapsed_ms / 1000))" "$((pixi_install_elapsed_ms % 1000))" >> "$JOBDIR/log"
if [ "$pixi_install_rc" -ne 0 ]; then
  echo "FAILED (pixi install) $(date -Is)" > "$JOBDIR/state"
  exit 1
fi"""
    if once:
        sentinel = '.synced-"$PYRITE_JOB_ENVIRONMENT"' if automatic else ".synced"
        sync = f"""if [ -f "$JOBDIR"/{sentinel} ]; then
  printf 'timing: pixi install skipped (already installed this chain)\\n' >> "$JOBDIR/log"
else
{sync}
  : > "$JOBDIR"/{sentinel}
fi"""
    return sync + validation


def _runtime_validation(vendor: str, validate_explicit_gpu: bool) -> str:
    if vendor == config.AUTO_GPU_VENDOR:
        pin = ""
        expected = '"$PYRITE_MC_BACKEND"'
    elif validate_explicit_gpu and config.single_gpu_gres(config.slurm_gres()):
        expected = {"nvidia": "cuda", "amd": "rocm"}.get(vendor, "")
        if not expected:
            return ""
        pin = f"export PYRITE_MC_BACKEND={expected}\n"
    else:
        return ""
    return f"""
{pin}if ! {config.shell_job_run()} python -m pyrite._device_launch {expected} >> "$JOBDIR/log" 2>&1; then
  echo "FAILED (GPU runtime validation) $(date -Is)" > "$JOBDIR/state"
  exit 1
fi"""


def _auto_gpu_install() -> str:
    cuda = config._shell_install_environment("runtime-nvidia", "nvidia")
    rocm = config._shell_install_environment("runtime-amd", "amd")
    return f"""case "$PYRITE_MC_BACKEND" in
  cuda) {cuda} ;;
  rocm) {rocm} ;;
esac"""
