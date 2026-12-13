#!/bin/bash
# Invoke through benchmark_pilot.py preview, with explicit site flags.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
: "${CODE_SHA:?apply the exports from pyrite remote sync --pin}"
./preflight
: "${PYRITE_PILOT_ENV:?set the approved runtime profile}"
: "${PYRITE_PILOT_PYTHON:?set the absolute interpreter from the staged offline runtime}"
[[ "$PYRITE_PILOT_PYTHON" == /* && -x "$PYRITE_PILOT_PYTHON" ]]
: "${PYRITE_PILOT_LOCK_SHA256:?set the SHA-256 of the lock that staged the runtime}"
if [[ "$(sha256sum pixi.lock | cut -d' ' -f1)" != "$PYRITE_PILOT_LOCK_SHA256" ]]; then
    echo "PYRITE_PILOT_LOCK_SHA256 does not match this deployment's pixi.lock" >&2
    exit 1
fi
if [[ "$PYRITE_PILOT_ENV" == runtime-nvidia ]]; then
    # The staged interpreter runs unactivated. Conda-packaged CuPy finds the
    # runtime's CUDA headers only through CONDA_PREFIX (job 22850).
    export CONDA_PREFIX
    CONDA_PREFIX=$(dirname "$(dirname "$PYRITE_PILOT_PYTHON")")
    if [[ ! -f "$CONDA_PREFIX/targets/$(uname -m)-linux/include/cuda_runtime.h" ]]; then
        echo "No CUDA headers under staged runtime $CONDA_PREFIX" >&2
        exit 1
    fi
fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
plan=$1
geant4=$2
args=()
[[ "$geant4" == "-" ]] || args=(--geant4 "$geant4")
srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=verbose,threads \
    "$PYRITE_PILOT_PYTHON" checks/geant4_performance/benchmark_pilot.py \
    run "$plan" "$SLURM_ARRAY_TASK_ID" "${args[@]}"
