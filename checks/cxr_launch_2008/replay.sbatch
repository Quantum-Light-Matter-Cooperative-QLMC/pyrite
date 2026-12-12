#!/bin/bash
#SBATCH --partition=gpu-cuda
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "usage: sbatch replay.sbatch DEPLOYMENT ENV_FILE HARNESS_DIR OUTPUT_ROOT" >&2
    exit 2
fi
deployment=$1
env_file=$2
harness=$3
output_root=$4
cd "$deployment"
source "$env_file"
./preflight || exit 1
[[ "${CODE_SHA:-}" == 0e076b190d796f608b5be274448d3d791b0a231e ]]

export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_MC_BACKEND=cuda PYRITE_MATH=reproducible PYRITE_GPU_PHASES=1 PYRITE_MC_NSYS=1
export PYRITE_MC_TRANSPORT_PRECISION=fp64 PYRITE_FP64=0 STREAM_GRID=final STREAM_CXR=mc
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pixi install --locked -e runtime-nvidia

out="$output_root/$SLURM_JOB_ID"
mkdir -p "$out"
cp "$harness"/{replay.py,prism_candidate.py,replay.sbatch} "$out/"
runner=(pixi run --as-is -e runtime-nvidia python -c 'import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name="__main__")' "$out/replay.py")
"${runner[@]}" plain "$out/plain.json"
"${runner[@]}" memory "$out/memory.json"
"${runner[@]}" cprofile "$out/cprofile.json"
nsys profile --force-overwrite=true --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out/trace" "${runner[@]}" device "$out/device.json"
nsys export --type sqlite --output "$out/trace.sqlite" "$out/trace.nsys-rep"
(cd "$out" && sha256sum ./* > SHA256SUMS)
