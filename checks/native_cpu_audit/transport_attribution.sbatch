#!/usr/bin/env bash
#SBATCH --job-name=pyrite-1693
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:45:00
# Use --transport-only --arm ARM --repeats 1 and a short --time for a pilot:
#   sbatch transport_attribution.sbatch DEPLOY RUNTIME BACKEND NAME [probe args...]
# BACKEND=cpu with PERF=1 also wraps the probe in `perf stat` when permitted.
# PERF_BIN selects an alternate perf executable (for example a CAP_PERFMON copy).
set -euo pipefail
deploy=$1
runtime=$2
backend=$3
name=$4
shift 4
out="$HOME/runs/1693/$SLURM_JOB_ID"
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
    (cd "$out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS)
}
trap seal EXIT
pixi install --locked -e "$runtime" > "$out/install.log" 2>&1
probe=(pixi run --as-is -e "$runtime" python checks/native_cpu_audit/transport_attribution.py
    --progress)
wrap=()
perf_bin=${PERF_BIN:-perf}
perf_events=cycles:u,instructions:u,branches:u,branch-misses:u,cache-misses:u
if [[ "$backend" == cpu && "${PERF:-0}" == 1 ]] &&
    "$perf_bin" stat -e "$perf_events" -- true \
        > "$out/perf-capability.txt" 2>&1; then
    wrap=("$perf_bin" stat -o "$out/$name.perf.txt" -e "$perf_events" --)
fi
rc=0
"${wrap[@]}" "${probe[@]}" "$@" --out "$out/$name.json" 2>&1 |
    tee "$out/$name.log" || rc=$?
printf '%s\t%s\n' "$name" "$rc" >> "$out/probe-status.tsv"
exit "$rc"
