#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=00:35:00
set -euo pipefail

source "$1"
backend="$2"
env_name="$3"
cd "$PYRITE_HOME"
./preflight
export PATH="$HOME/.pixi/bin:$PATH"
if [[ "$backend" == rocm ]]; then
    # env.sh selects the bundled catalogs; keep the caller's, as on CUDA.
    catalog="$PYRITE_CATALOG" user_catalog="${PYRITE_USER_CATALOG:-}"
    set +u
    source checks/rocm/env.sh
    set -u
    export PYRITE_CATALOG="$catalog"
    if [[ -n "$user_catalog" ]]; then export PYRITE_USER_CATALOG="$user_catalog"; fi
fi
export PYRITE_MC_BACKEND="$backend" PYRITE_MC_TRANSPORT_CORE=per-electron PYRITE_MATH=reproducible
export NUMBA_THREADING_LAYER=threadsafe NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export STREAM_GRID=final STREAM_CXR=mc MALLOC_MMAP_THRESHOLD_=16777216 PYRITE_FP64=0
out="$HOME/runs/1688/$SLURM_JOB_ID"
mkdir -p "$out"
trap 'cd "$out"; find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS' EXIT
printf 'source=%s lock=%s catalog=%s\n' "$CODE_SHA" "$(sha256sum pixi.lock)" "$PYRITE_CATALOG"
pixi install --locked -e "$env_name"
pixi run --as-is -e "$env_name" pyrite tables verify > "$out/tables.txt" 2>&1
find "$PYRITE_CATALOG" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$out/catalog.sha256"
probe=(pixi run --as-is -e "$env_name" python -m checks.trajectory_movement --backend "$backend")
"${probe[@]}" --arms process thread host resident streamed adaptive-coherent --histories 20000 --block 5000 \
    --audit --output "$out/warm.json"
"${probe[@]}" --arms weighted export --histories 1024 --block 256 --repeats 0 --audit --output "$out/export.json"
if [[ "$backend" == cuda ]]; then
    export TMPDIR="$out/nsys-tmp"
    mkdir -p "$TMPDIR"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
        --output="$out/movement" "${probe[@]}" --arms process thread host resident streamed \
        --histories 20000 --block 5000 --repeats 0 --audit --nvtx --output "$out/device.json"
    nsys export --type sqlite --force-overwrite=true --output="$out/movement.sqlite" "$out/movement.nsys-rep"
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --force-overwrite=true \
        --output="$out/export-movement" "${probe[@]}" --arms export --histories 1024 \
        --block 256 --repeats 0 --audit --nvtx --output "$out/export-device.json"
    nsys export --type sqlite --force-overwrite=true --output="$out/export-movement.sqlite" \
        "$out/export-movement.nsys-rep"
else
    command -v rocprofv3 > "$out/rocprofv3.txt" || echo unavailable > "$out/rocprofv3.txt"
fi
