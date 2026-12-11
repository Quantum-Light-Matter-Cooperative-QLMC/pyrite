#!/usr/bin/env bash
#SBATCH --job-name=pyrite-1961
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=16
#SBATCH --mem=20000M
#SBATCH --time=03:00:00
# Serial vs process vs thread single-case history shards (#1961).
#   sbatch shard_routes_1961.sbatch DEPLOY RUNTIME [HISTORIES] [REPEATS]
# One fresh process per arm; arms alternate routes at each worker count.
# A 64-history warm-up per deployment fills its Numba cache before any arm.
# MATRIX=routes (default): serial, then process/thread at 2, 4 and all
#   physical cores, in DEPLOY.
# MATRIX=host (#2005): public simulate on spread HOPG with half as many
#   bremsstrahlung histories. Compare one worker, process and auto threads.
# MATRIX=changes: process/thread at all physical cores in each deployment of
#   CHANGE_DEPLOYS (space-separated, oldest first), measuring each commit's
#   increment; arm names carry the deployment's SHA12.
# WORKER_GIB (default 1) is the per-worker budget.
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
arm() {  # DEPLOY TAG SCENE ROUTE WORKERS [HISTORIES REPEATS]
    local name="$2$3-$4-w$5"
    local rc=0
    (cd "$1" && NUMBA_CACHE_DIR="$out/numba/$(basename "$1")" \
        pixi run --as-is -e "$runtime" python checks/native_cpu_audit/shard_routes_1961.py \
        --scene "$3" --route "$4" --workers "$5" --histories "${6:-$histories}" \
        --repeats "${7:-$repeats}" --worker-gib "${WORKER_GIB:-1}" --out "$out/$name.json") \
        > "$out/$name.log" 2>&1 || rc=$?
    printf '%s\t%s\n' "$name" "$rc" >> "$out/probe-status.tsv"
    if [[ "${MATRIX:-routes}" == host ]]; then return "$rc"; fi
}
if [[ "${MATRIX:-routes}" == host ]]; then
    if (( physical < 2 || repeats < 2 || histories < 2 )); then
        echo "MATRIX=host needs at least two cores, repeats and histories" >&2
        exit 1
    fi
    arm "$deploy" warmup- hopg-spread serial 1 64 1
    arm "$deploy" "" hopg-spread serial 1
    arm "$deploy" "" hopg-spread process "$physical"
    arm "$deploy" "" hopg-spread thread "$physical"
    python3 - "$out" "$physical" <<'PY' | tee "$out/host-summary.tsv"
import json, statistics, sys
from pathlib import Path

reference = None
print("route\tworkers\twarm_median_s\twarm_min_s\twarm_max_s\twarm_peak_pss_MiB")
for route in ("serial", "process", "thread"):
    workers = 1 if route == "serial" else int(sys.argv[2])
    path = Path(sys.argv[1]) / f"hopg-spread-{route}-w{workers}.json"
    runs = json.loads(path.read_text())["runs"]
    for row in runs:
        signature = row["identity"], row["digests"]
        if reference is None:
            reference = signature
        if signature != reference:
            raise SystemExit(f"Identity or spectra differ from serial in {path}, repeat {row['repeat']}")
    warm = [row for row in runs if row["phase"] == "warm"]
    wall = [row["wall_s"] for row in warm]
    peak = max(row["peak_pss_bytes"] for row in warm) / 2**20
    print(route, workers, statistics.median(wall), min(wall), max(wall), peak, sep="\t")
PY
    exit 0
fi
if [[ "${MATRIX:-routes}" == changes ]]; then
    read -r -a deploys <<< "${CHANGE_DEPLOYS:?MATRIX=changes needs CHANGE_DEPLOYS}"
    for d in "${deploys[@]}"; do
        (cd "$d" && pixi install --locked -e "$runtime") >> "$out/install.log" 2>&1
        arm "$d" "warmup-$(basename "$d")-" hopg-cxr serial 1 64 1
    done
    for scene in hopg-transport hopg-cxr; do
        for d in "${deploys[@]}"; do
            for route in process thread; do
                arm "$d" "$(basename "$d")-" "$scene" "$route" "$physical"
            done
        done
    done
    exit 0
fi
arm "$deploy" warmup- hopg-cxr serial 1 64 1
for scene in hopg-cxr hopg-transport; do
    arm "$deploy" "" "$scene" serial 1
    for workers in 2 4 "$physical"; do
        arm "$deploy" "" "$scene" process "$workers"
        arm "$deploy" "" "$scene" thread "$workers"
    done
done
