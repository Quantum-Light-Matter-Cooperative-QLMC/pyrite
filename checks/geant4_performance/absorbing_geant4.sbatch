#!/bin/bash
# Submit from a pinned deployment on qlmc-queen with an absolute plan path.
# Usage: sbatch absorbing_geant4.sbatch PLAN SCENE [PILOT_HISTORIES]
# Outputs go to $OUT_ROOT/JOBID (default ~/runs/1601), outside the deployment.
#SBATCH --job-name=g4-absorb-1601
#SBATCH --partition=cpu-dedicated
#SBATCH --nodelist=qlmc-queen
#SBATCH --cpus-per-task=28
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=g4-absorb-1601-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
plan=$1 scene=$2 pilot_histories=${3:-0}
source checks/geant4_performance/env.sh
pixi install --locked -e default
out="${OUT_ROOT:-$HOME/runs/1601}/$SLURM_JOB_ID"
mkdir -p "$out"
cp "$plan" "$out/plan.json"
cp .pyrite-sync "$out/sync.json"
lscpu > "$out/cpu.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
read -r n seeds <<< "$(pixi run --as-is -e default python - "$out/plan.json" "$scene" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    plan = json.load(stream)
assert plan["schema"] == "pyrite.geant4-performance.absorbing-plan.v1"
run = next(run for run in plan["runs"] if run["scene"] == sys.argv[2])
print(run["arms"]["geant4"]["histories"], *plan["held_out_seeds"])
PY
)"
read -ra repeat_seeds <<< "$seeds"
extra=()
if (( pilot_histories > 0 )); then
    n=$pilot_histories
    repeat_seeds=(12)
    extra=(--accuracy-only)
fi
# Each raw record is 88 bytes and the adapter sorts and expands the full sample.
# Keep this allocation within the existing adapter's in-memory envelope.
[[ $n =~ ^[0-9]+$ ]] && (( n > 1 && n <= 25000000 )) || {
    echo "No in-memory run available for $scene at $n histories" >&2
    exit 1
}
for seed in "${repeat_seeds[@]}"; do
    pixi run --as-is -e default python checks/geant4_performance/geant4_bench.py "$scene" \
        --histories "$n" --warmup $(( n / 100 )) --seed "$seed" --threads 28 \
        --executable "$G4BENCH" --tally absorbing "${extra[@]}" \
        --output "$out/$scene-$seed.json"
done
