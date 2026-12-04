#!/usr/bin/env bash
#SBATCH --job-name=pyrite-1693
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:45:00
set -euo pipefail
deploy=$1
runtime=$2
backend=$3
scope=${4:-full}
out="$HOME/runs/1693/$SLURM_JOB_ID"
mkdir -p "$out"
cd "$deploy"
./preflight > "$out/preflight.txt" 2>&1 || exit 1
cp .pyrite-deployment.json "$out/deployment.json"
sha256sum pixi.lock > "$out/lock.sha256"
cp "$0" "$out/launcher.sbatch"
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
if [[ "$backend" != cpu ]]; then
    pixi run --as-is -e "$runtime" python -c 'import cupy as cp; cp.show_config(); print(cp.cuda.runtime.getDeviceProperties(0))' \
        > "$out/runtime.txt" 2>&1
fi
probe=checks/native_cpu_audit/transport_attribution.py
run_probe() {
    local name=$1
    shift
    local rc=0
    pixi run --as-is -e "$runtime" python "$probe" "$@" --out "$out/$name.json" \
        > "$out/$name.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$name" "$rc" >> "$out/probe-status.tsv"
}
if [[ "$scope" == controls ]]; then
    fixtures=(layered)
else
    fixtures=(hopg si w layered)
fi
for fixture in "${fixtures[@]}"; do
    if [[ "$fixture" == layered ]]; then
        run_probe "$fixture" --fixture "$fixture" --modes production radiative
    else
        run_probe "$fixture" --fixture "$fixture"
    fi
done
run_probe si-ablations --fixture si --histories 256 --modes \
    elastic-deflection continuous shell radiative secondary mixed-elastic
if [[ "$backend" == cpu && "$scope" == full ]]; then
    if perf stat -e cycles,instructions,branches,branch-misses,cache-misses -- true \
        > "$out/perf-capability.txt" 2>&1; then
        perf stat -o "$out/perf-si.txt" \
            -e cycles,instructions,branches,branch-misses,cache-misses -- \
            pixi run --as-is -e "$runtime" python "$probe" --fixture si --warm-only \
            --out "$out/perf-si.json" > "$out/perf-si.log" 2>&1 || true
    fi
fi
