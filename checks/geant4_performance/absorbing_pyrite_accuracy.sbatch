#!/bin/bash
# Submit from the pinned deployment on qlmc-king: sbatch SCRIPT SCENE
# Outputs go to $OUT_ROOT/JOBID (default ~/runs/1601), outside the deployment.
#SBATCH --job-name=py-absorb-1601
#SBATCH --partition=gpu-cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=py-absorb-1601-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
scene=$1
export PATH="$HOME/.pixi/bin:$PATH" PYRITE_HOME="$PWD" PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="$PWD/user-catalog" XDG_CONFIG_HOME="$PWD/.xdg-config"
out="${OUT_ROOT:-$HOME/runs/1601}/$SLURM_JOB_ID"
mkdir -p "$out" "$PYRITE_USER_CATALOG" "$XDG_CONFIG_HOME"
cp .pyrite-sync "$out/sync.json"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
nvidia-smi > "$out/gpu.txt"
pixi install --locked -e nvidia
PYRITE_MC_BACKEND=cuda pixi run --as-is -e nvidia python checks/geant4_performance/pyrite_bench.py \
    "$scene" --histories 50000 --warmup-histories -1 --seed 12 \
    --rows-per-round 1024 --device-staging --estimator continuous --tally absorbing \
    --accuracy-only --output "$out/$scene-12.json"
