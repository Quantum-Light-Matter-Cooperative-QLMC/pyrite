#!/usr/bin/env bash
#SBATCH --job-name=pyrite-1693
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:45:00
# Use --transport-only --arm ARM --repeats 1 and a short --time for a pilot:
#   sbatch transport_attribution.sbatch DEPLOY RUNTIME BACKEND NAME [probe args...]
# BACKEND=cpu with PERF=1 counts only warm transport for one --arm ARM.
# PERF_BIN can override queen's group-restricted /usr/local/bin/perf-pmu.
# RUN_ROOT (default ~/runs/1693) holds one directory per job.
set -euo pipefail
deploy=$1
runtime=$2
backend=$3
name=$4
shift 4
out="${RUN_ROOT:-$HOME/runs/1693}/$SLURM_JOB_ID"
mkdir -p "$out"
cd "$deploy"
./preflight > "$out/preflight.txt" 2>&1 || exit 1
cp .pyrite-deployment.json "$out/deployment.json"
sha256sum pixi.lock > "$out/lock.sha256"
cp "$0" "$out/launcher.sbatch"
printf '%q ' "$@" > "$out/probe-args.txt"
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_DATA_DIR="$deploy" PYRITE_HOME="$deploy" PYRITE_CACHE_DIR="$deploy/cache"
export PYRITE_CATALOG="$deploy/src/pyrite/data/catalog" PYRITE_USER_CATALOG="$deploy/user-catalog"
export PYRITE_MATH=reproducible
export PYRITE_MC_BACKEND="$backend" NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 PYRITE_FFT_THREADS=1
export NUMBA_CACHE_DIR="$out/numba" CUPY_CACHE_DIR="$out/cupy"
{
    hostname
    lscpu
    scontrol show job "$SLURM_JOB_ID"
    command -v perf ncu nsys rocprofv3 rocprof
    nvidia-smi
    rocm-smi
} > "$out/platform.txt" 2>&1 || true
seal() {
    if [[ -n "${control:-}" ]]; then
        rm -f -- "$control" "$ack"
    fi
    (cd "$out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS)
}
trap seal EXIT
pixi install --locked -e "$runtime" > "$out/install.log" 2>&1
probe=(pixi run --as-is -e "$runtime" python checks/native_cpu_audit/transport_attribution.py
    --progress)
wrap=()
perf_file="$out/$name.perf.txt"
if [[ "${PERF:-0}" == 1 ]]; then
    if [[ "$backend" != cpu ]]; then
        printf 'PERF=1 requires the CPU backend\n' >&2
        exit 2
    fi
    perf_bin=${PERF_BIN:-/usr/local/bin/perf-pmu}
    perf_events=cycles:u,instructions:u,branches:u,branch-misses:u,cache-misses:u
    "$perf_bin" stat -e "$perf_events" -- true > "$out/perf-capability.txt" 2>&1
    control="$out/perf-control.fifo"
    ack="$out/perf-ack.fifo"
    mkfifo -m 600 "$control" "$ack"
    wrap=(env LC_ALL=C "$perf_bin" stat --delay=-1 --control="fifo:$control,$ack"
        -x, -o "$perf_file" -e "$perf_events" --)
    probe+=(--transport-only --warm-only --perf-control "$control" "$ack")
fi
rc=0
"${wrap[@]}" "${probe[@]}" "$@" --out "$out/$name.json" 2>&1 |
    tee "$out/$name.log" || rc=$?
if [[ "${PERF:-0}" == 1 && "$rc" == 0 ]] &&
    ! awk -F, '$1 ~ /^[0-9]+$/ && $3 ~ /:u$/ { events[$3] = 1 }
               END { exit(length(events) != 5) }' "$perf_file"; then
    printf 'perf did not report all five warm transport counters\n' | tee -a "$out/$name.log" >&2
    rc=1
fi
printf '%s\t%s\n' "$name" "$rc" >> "$out/probe-status.tsv"
exit "$rc"
