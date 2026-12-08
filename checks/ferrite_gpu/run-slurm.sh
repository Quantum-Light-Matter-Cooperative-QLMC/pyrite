#!/usr/bin/env bash
# Invoke via sbatch with the deployment directory as --chdir and the exports
# printed by pyrite remote sync --pin. Pass the built Rust binary or score-case.
set -euo pipefail
./preflight || exit 1

mode=${1:?pass score-case or the absolute path to the cargo release binary}
export PATH="$HOME/.pixi/bin:$PATH"
pixi install --locked -e runtime-nvidia
export PYTHONPATH="$PWD/src"
export LD_LIBRARY_PATH="$PWD/.pixi/envs/runtime-nvidia/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYRITE_MC_BACKEND=cuda PYRITE_FP64=1
: "${PYRITE_CATALOG:?apply the exports from pyrite remote sync --pin}"

echo "pin=$CODE_SHA"
lscpu | awk -F: '$1 == "Model name" {print}'
nvidia-smi --query-gpu=name,driver_version,memory.total,pstate --format=csv

out="${SLURM_SUBMIT_DIR:?}/${SLURM_JOB_ID:?}"
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm \
  --format=csv -l 1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
if [[ "$mode" == score-case ]]; then
  export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
  pixi run --as-is -e runtime-nvidia /usr/bin/time -v \
    python checks/ferrite_gpu/score_case.py > "$out/score-case.jsonl"
  exit
fi

sha256sum "$mode"
pixi run --as-is -e runtime-nvidia /usr/bin/time -v \
  python checks/ferrite_gpu/compare.py "$mode" > "$out/cupy-first.jsonl"
pixi run --as-is -e runtime-nvidia /usr/bin/time -v \
  python checks/ferrite_gpu/compare.py "$mode" --cubecl-first > "$out/cubecl-first.jsonl"
