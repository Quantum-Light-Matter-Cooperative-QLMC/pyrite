#!/bin/bash
set -euo pipefail
study_root="$1"
backend="$2"
shift 2
out="$study_root/$backend-$SLURM_JOB_ID"
mkdir -p "$out"
source "$study_root/pinned.env"
cd "${PYRITE_HOME:?}"
./preflight > "$out/preflight.txt"
# Keep Git revision discovery inside the deployment so evidence uses its stamp.
export GIT_CEILING_DIRECTORIES="${PWD%/*}"
export PATH="$HOME/.pixi/bin:$PATH"
unset PIXI_WORKSPACE_MANIFEST PYRITE_BREM_ZERO_SHARE PYRITE_BREM_FP64_FUSED PYRITE_MC_NSYS PYRITE_GPU_PHASES
export PYRITE_MC_BACKEND="$backend" PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
export PYRITE_MATH=reproducible OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMBA_CACHE_DIR="$out/numba" CUPY_CACHE_DIR="$out/cupy" PYRITE_CACHE_DIR="$out/cache"
case "$backend" in
    cuda) env_name=runtime-nvidia; nvidia-smi -q > "$out/device.txt" ;;
    rocm) env_name=runtime-amd; rocminfo > "$out/device.txt" ;;
    *) exit 2 ;;
esac
trap '(cd "$out" && find . -maxdepth 1 -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 -r sha256sum > SHA256SUMS)' EXIT
cp .pyrite-sync .pyrite-deployment.json "$out"
sha256sum pixi.lock checks/absorption_pruning_factorial_1939.{py,sbatch} > "$out/source.sha256"
find "${PYRITE_CATALOG:?}" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$out/catalog.sha256"
scontrol show job "$SLURM_JOB_ID" > "$out/slurm.txt"
scontrol write batch_script "$SLURM_JOB_ID" "$out/job.sbatch"
pixi install --locked -e "$env_name" > "$out/install.log" 2>&1
pixi run --as-is -e "$env_name" pyrite tables verify > "$out/table-verification.log" 2>&1
pixi list -e "$env_name" > "$out/runtime.txt"
status=0
for entry in "$@"; do
    IFS=: read -r fixture size lines <<< "$entry"
    name="$fixture-$size"
    extra=()
    if [[ "$lines" = lines ]]; then
        name="$name-lines"
        extra+=(--lines)
    fi
    rc=0
    timeout --kill-after=15s 420s srun --cpu-bind=cores /usr/bin/time -v \
      pixi run --as-is -e "$env_name" python checks/absorption_pruning_factorial_1939.py \
      "$fixture" "$size" "$out/$name.json" "$out/$name.pkl" "${extra[@]}" \
      > "$out/$name.log" 2>&1 || { rc=$?; status=1; }
    printf '%s\t%s\n' "$name" "$rc" >> "$out/status.tsv"
done
exit "$status"
