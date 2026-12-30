#!/bin/bash
# Issue #344: run only on the lab's SLURM CUDA partition after `pyrite remote sync`.
# Submit from the synced checkout on the lab host:
#   sbatch checks/scheduled_cuda_parity.sbatch
# Results go to VALIDATION_344_DIR (default ~/runs/344-validation), outside the
# checkout, so deleting or resyncing the checkout keeps the evidence.
#SBATCH --job-name=validation-344
#SBATCH --partition=gpu-cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=04:00:00
#SBATCH --output=validation-344-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
if [[ -n ${CODE_SHA:-} || -f .pyrite-deployment.json ]]; then
    ./preflight || exit 1
    export PYRITE_DATA_DIR="$PWD" PYRITE_CACHE_DIR="$PWD/cache"
fi
# SLURM batch env lacks ~/.pixi/bin (pixi); the box config pins a stale catalog,
# so mirror pyrite.remote.config.remote_runtime_env() for the synced checkout.
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_HOME="${PWD}"
export PYRITE_CATALOG="${PWD}/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="${PWD}/user-catalog"
: "${SLURM_JOB_ID:?SLURM allocation required}"
output="${VALIDATION_344_DIR:-$HOME/runs/344-validation}/${SLURM_JOB_ID}"
# Sync the selected GPU extra on the *box*, not on a GitHub runner.
pixi install --locked -e nvidia
# Pinned deployments already contain verified scientific data.
if [[ ! -f .pyrite-deployment.json ]]; then
    pixi run --as-is -e nvidia pyrite tables fetch
fi
pixi run --as-is -e nvidia python checks/scheduled_cuda_parity.py --output-dir "$output"
echo "Validation parity evidence: $output/report.json"
