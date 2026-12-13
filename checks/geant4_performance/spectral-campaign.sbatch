#!/bin/bash
# Usage: sbatch SITE_FLAGS spectral-campaign.sbatch OUT ENGINE ADAPTER_ARGS...
# ENGINE is geant4, pyrite-cpu or pyrite-cuda. Set resources at submission.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
./preflight
: "${PYRITE_PILOT_PYTHON:?set the staged absolute interpreter}"
: "${PYRITE_PILOT_ENV:?set the staged runtime profile}"
: "${PYRITE_PILOT_LOCK_SHA256:?set the staged lock digest}"
: "${PYRITE_SPECTRAL_RUNTIME_RECEIPT:?set the staged runtime receipt path}"
[[ "$PYRITE_PILOT_PYTHON" == /* && -x "$PYRITE_PILOT_PYTHON" ]]
[[ "$(sha256sum pixi.lock | cut -d' ' -f1)" == "$PYRITE_PILOT_LOCK_SHA256" ]]

out=$1
engine=$2
shift 2
[[ "$out" == /* ]]
for arg in "$@"; do
    case "$arg" in
        --output|--output=*|--executable|--executable=*|--threads|--threads=*|--transport-core|--transport-core=*|--transport-precision|--transport-precision=*)
            echo "Output, engine and thread settings are owned by the campaign wrapper" >&2
            exit 2
            ;;
    esac
done

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1
check_dir=checks/geant4_performance
g4_inventory=
case "$engine" in
    geant4)
        : "${PYRITE_SPECTRAL_GEANT4:?set the staged Geant4 runtime root}"
        : "${PYRITE_SPECTRAL_GEANT4_SHA256:?set the digest of its SHA256SUMS}"
        [[ "$PYRITE_PILOT_ENV" == runtime-cpu && "$PYRITE_SPECTRAL_GEANT4" == /* ]]
        g4=$PYRITE_SPECTRAL_GEANT4
        g4_inventory=$(sha256sum "$g4/SHA256SUMS" | cut -d' ' -f1)
        [[ "$g4_inventory" == "$PYRITE_SPECTRAL_GEANT4_SHA256" ]]
        (
            cd "$check_dir"
            "$PYRITE_PILOT_PYTHON" - "$g4" "$g4_inventory" <<'PY'
import sys
from pathlib import Path

from benchmark_pilot import verify_geant4_build

verify_geant4_build({"geant4_sha256sums": sys.argv[2]}, Path(sys.argv[1]))
PY
        )
        export G4LEDATA="$g4/data/EMLOW8.8" G4ENSDFSTATEDATA="$g4/data/ENSDFSTATE3.0"
        export LD_LIBRARY_PATH="$g4/lib"
        adapter=( "$check_dir/geant4_spectral.py" run --threads "$SLURM_CPUS_PER_TASK"
            --executable "$g4/bin/g4bench" )
        ;;
    pyrite-cpu)
        [[ "$PYRITE_PILOT_ENV" == runtime-cpu && "$SLURM_CPUS_PER_TASK" == 1 ]]
        adapter=( "$check_dir/pyrite_bench.py" --transport-core per-electron --transport-precision fp64 )
        ;;
    pyrite-cuda)
        : "${PYRITE_SPECTRAL_GPU_CLASS:?set a100-40, a100-80 or h200}"
        case "$PYRITE_SPECTRAL_GPU_CLASS" in
            a100-40|a100-80|h200) ;;
            *) echo "Unknown spectral GPU class $PYRITE_SPECTRAL_GPU_CLASS" >&2; exit 2 ;;
        esac
        [[ "$PYRITE_PILOT_ENV" == runtime-nvidia ]]
        # The staged interpreter runs unactivated. Conda-packaged CuPy finds the
        # runtime's CUDA headers only through CONDA_PREFIX (job 22850).
        export CONDA_PREFIX
        CONDA_PREFIX=$(dirname "$(dirname "$PYRITE_PILOT_PYTHON")")
        if [[ ! -f "$CONDA_PREFIX/targets/$(uname -m)-linux/include/cuda_runtime.h" ]]; then
            echo "No CUDA headers under staged runtime $CONDA_PREFIX" >&2
            exit 1
        fi
        export PYRITE_MC_BACKEND=cuda
        adapter=( "$check_dir/pyrite_bench.py" --transport-core cuda --transport-precision fp64 )
        ;;
    *) echo "Unknown campaign engine $engine" >&2; exit 2 ;;
esac

receipt=$(sha256sum "$PYRITE_SPECTRAL_RUNTIME_RECEIPT" | cut -d' ' -f1)
PYRITE_SPECTRAL_RUNTIME_SHA256=$(printf '%s\n' "$receipt" "$g4_inventory" | sha256sum | cut -d' ' -f1)
export PYRITE_SPECTRAL_RUNTIME_SHA256
# Use a fresh attempt directory. A failed or completed attempt remains inspectable.
mkdir "$out"
cp .pyrite-sync "$out/sync.json"
cp "$PYRITE_SPECTRAL_RUNTIME_RECEIPT" "$out/runtime-receipt"
if [[ -n "$g4_inventory" ]]; then
    cp "$g4/SHA256SUMS" "$out/geant4-SHA256SUMS"
fi
lscpu > "$out/cpu.txt"
lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE > "$out/topology.txt"
scontrol show job "$SLURM_JOB_ID" > "$out/allocation.txt"
printf '%q ' "$PYRITE_PILOT_PYTHON" "${adapter[@]}" "$@" --output "$out/run.json" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
srun --exact --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --cpu-bind=verbose,threads "$PYRITE_PILOT_PYTHON" "${adapter[@]}" "$@" --output "$out/run.json"
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
