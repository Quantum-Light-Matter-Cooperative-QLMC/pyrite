#!/bin/bash
#SBATCH --job-name=pyrite-2013
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:20:00
set -euo pipefail

# Optional file containing the exports printed by pyrite remote sync --pin.
if [[ $# -gt 0 ]]; then source "$1"; fi
cd "${PYRITE_HOME:?set the pinned deployment exports}"
./preflight
export PATH="$HOME/.pixi/bin:$PATH" MALLOC_MMAP_THRESHOLD_=16777216
out="$HOME/runs/2013/$SLURM_JOB_ID"
mkdir -p "$out"
trap 'cd "$out"; find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS' EXIT
printf 'source=%s lock=%s catalog=%s\n' "$CODE_SHA" "$(sha256sum pixi.lock)" "$PYRITE_CATALOG"
pixi install --locked -e py314t
run=(pixi run --as-is -e py314t)
PYTHON_GIL=1 "${run[@]}" pyrite tables verify > "$out/tables.txt" 2>&1
find "$PYRITE_CATALOG" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$out/catalog.sha256"
lscpu > "$out/cpu.txt"
nvidia-smi -q > "$out/gpu.txt"
nsys --version > "$out/nsys.txt"
for source in mc none; do
    STREAM_CXR="$source" "${run[@]}" python -m checks.free_threaded_lanes \
        --output "$out/$source.json" --nsys 2>&1 | tee "$out/$source.log"
done
