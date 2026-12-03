#!/bin/bash
# #1601 Geant4 pilot: yields and warm times that size the absorbing-cone plan.
# Submit from a pinned deployment: sbatch absorbing_geant4_pilot.sbatch
# Writes SCENE-g4-absorbing.json for absorbing_plan.py under $OUT_ROOT/JOBID
# (default ~/runs/1601). The plan also needs the PyRITE pilot records.
#SBATCH --job-name=g4-pilot-1601
#SBATCH --partition=cpu-dedicated
#SBATCH --nodelist=qlmc-queen
#SBATCH --cpus-per-task=28
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --output=g4-pilot-1601-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
source checks/geant4_performance/env.sh
pixi install --locked -e default
out="${OUT_ROOT:-$HOME/runs/1601}/$SLURM_JOB_ID"
mkdir -p "$out"
cp .pyrite-sync "$out/sync.json"
lscpu > "$out/cpu.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
sha256sum "$G4BENCH" > "$out/g4bench.sha256"
for scene in w-1MeV-100um si-1MeV-1mm w-300keV-10um si-300keV-100um w-3MeV-100um si-3MeV-1mm; do
    pixi run --as-is -e default python checks/geant4_performance/geant4_bench.py "$scene" \
        --histories 1000000 --warmup 2000 --seed 11 --threads 28 --executable "$G4BENCH" \
        --tally absorbing --accuracy-only --output "$out/$scene-g4-absorbing.json"
done
