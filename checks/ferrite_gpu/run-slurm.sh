#!/usr/bin/env bash
# Invoke via sbatch with the deployment directory as --chdir and the exports
# printed by pyrite remote sync --pin. Pass the built Rust binary as argument.
set -euo pipefail
./preflight || exit 1

binary=${1:?missing absolute path to the cargo release binary}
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
sha256sum "$binary"

out="${SLURM_SUBMIT_DIR:?}/${SLURM_JOB_ID:?}"
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,clocks.sm \
  --format=csv -l 1 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
pixi run --as-is -e runtime-nvidia /usr/bin/time -v \
  python checks/ferrite_gpu/compare.py "$binary" > "$out/cupy-first.jsonl"
pixi run --as-is -e runtime-nvidia /usr/bin/time -v \
  python checks/ferrite_gpu/compare.py "$binary" --cubecl-first > "$out/cubecl-first.jsonl"
