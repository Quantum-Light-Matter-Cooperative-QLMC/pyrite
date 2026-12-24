#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mem=4096M
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight
: "${PYRITE_PILOT_PYTHON:?set the staged absolute interpreter}"
[[ "$PYRITE_PILOT_PYTHON" == /* && -x "$PYRITE_PILOT_PYTHON" ]]
[[ "${PYRITE_PILOT_ENV:?}" == runtime-cpu && "$SLURM_CPUS_PER_TASK" == 1 ]]
[[ "$(sha256sum pixi.lock | cut -d' ' -f1)" == "${PYRITE_PILOT_LOCK_SHA256:?}" ]]
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
scontrol show job "$SLURM_JOB_ID"
srun --exact --ntasks=1 --cpus-per-task=1 --cpu-bind=verbose,threads \
    "$PYRITE_PILOT_PYTHON" checks/equal_precision/egsnrc_campaign.py smoke "$@"
