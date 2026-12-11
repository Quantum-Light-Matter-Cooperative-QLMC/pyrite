#!/usr/bin/env bash
#SBATCH --job-name=pyrite-1961
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=16
#SBATCH --mem=20000M
#SBATCH --time=03:00:00
# Serial vs process vs thread single-case history shards (#1961).
#   sbatch shard_routes_1961.sbatch DEPLOY RUNTIME [HISTORIES] [REPEATS]
# One fresh process per arm; arms alternate routes at each worker count.
# RUN_ROOT (default ~/runs/1961) holds one directory per job.
set -euo pipefail
deploy=$1
runtime=$2
histories=${3:-16384}
repeats=${4:-3}
out="${RUN_ROOT:-$HOME/runs/1961}/$SLURM_JOB_ID"
mkdir -p "$out"
cd "$deploy"
./preflight > "$out/preflight.txt" 2>&1 || exit 1
cp .pyrite-deployment.json "$out/deployment.json"
sha256sum pixi.lock > "$out/lock.sha256"
cp "$0" "$out/launcher.sbatch"
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_DATA_DIR="$deploy" PYRITE_HOME="$deploy" PYRITE_CACHE_DIR="$out/cache"
export PYRITE_CATALOG="$deploy/src/pyrite/data/catalog" PYRITE_USER_CATALOG="$deploy/user-catalog"
export PYRITE_MATH=reproducible PYRITE_MC_BACKEND=cpu
# Join scoring uses the physical cores; transport workers pin themselves to one lane.
# Physical cores inside this job's CPU affinity (Queen: 16 logical = 8 cores).
physical=$(python3 -c 'import os, subprocess
cpus = os.sched_getaffinity(0)
rows = [r.split(",") for r in subprocess.check_output(["lscpu", "-p=CPU,CORE"], text=True).splitlines()
        if not r.startswith("#")]
print(len({core for cpu, core in rows if int(cpu) in cpus}))')
export NUMBA_NUM_THREADS=$physical OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/numba"
{
    hostname
    lscpu
    lscpu -e
    scontrol show job "$SLURM_JOB_ID"
} > "$out/platform.txt" 2>&1 || true
seal() {
    (cd "$out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 |
        sort -z | xargs -0 sha256sum > SHA256SUMS)
}
trap seal EXIT
pixi install --locked -e "$runtime" > "$out/install.log" 2>&1
probe=(pixi run --as-is -e "$runtime" python checks/native_cpu_audit/shard_routes_1961.py
    --histories "$histories" --repeats "$repeats")
arm() {
    local name="$1-$2-w$3"
    local rc=0
    "${probe[@]}" --scene "$1" --route "$2" --workers "$3" --out "$out/$name.json" \
        > "$out/$name.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$name" "$rc" >> "$out/probe-status.tsv"
}
for scene in hopg-cxr hopg-transport; do
    arm "$scene" serial 1
    for workers in 2 4 "$physical"; do
        arm "$scene" process "$workers"
        arm "$scene" thread "$workers"
    done
done
