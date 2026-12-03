#!/bin/bash
#SBATCH -p gpu-amd
#SBATCH -w qlmc-ace
#SBATCH -c 8
#SBATCH --mem=22G
#SBATCH -t 45
#SBATCH -J p1631
# One-Radeon independent-pipeline benchmark (#1631). The GPU request selects
# the run, from a `pyrite remote sync --pin` deployment:
#
#   sbatch --gres=gpu:radeon8060s:1    ...probe.sbatch DEPLOYMENT OUT_DIR full
#   sbatch --gres=shard:radeon8060s:32 ...probe.sbatch DEPLOYMENT OUT_DIR shards REFERENCE_DIR
#   sbatch --gres=shard:radeon8060s:2  ...probe.sbatch DEPLOYMENT OUT_DIR preflight
set -euo pipefail
DEPLOYMENT=$1 OUT=$2 MODE=$3 REFERENCE=${4:-}
cd "$DEPLOYMENT"
./preflight || exit 1
mkdir -p "$OUT"
. checks/rocm/env.sh
[[ $PYRITE_GPU_VENDOR == amd ]] || { echo "no ROCm device" >&2; exit 1; }
export PYRITE_DATA_DIR="$PWD" PYRITE_CACHE_DIR="$PWD/cache"
export PYRITE_MC_BACKEND=rocm PYRITE_MC_TRANSPORT_CORE=per-electron PYRITE_MATH=reproducible
export NUMBA_THREADING_LAYER=threadsafe NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pyrite_gpu_sync

probe() { pixi run --as-is -e "$PYRITE_PIXI_ENV" python scripts/independent_pipeline_probe.py "$@"; }

echo "mode=$MODE job=$SLURM_JOB_ID host=$(hostname) deployment=$DEPLOYMENT"
squeue -w "$(hostname)" -o "%i %j %T %b %C %m"

case $MODE in
preflight)
    # Job-level and step-level limits, then allocation past the shard's cap.
    echo "--- job"
    probe limits
    echo "--- one-shard step"
    srun --exact -n 1 -c 2 --mem=4G --gres=shard:radeon8060s:1 \
        pixi run --as-is -e "$PYRITE_PIXI_ENV" \
        python scripts/independent_pipeline_probe.py limits --allocate-mib 2048
    echo "--- two-shard job allocation"
    probe limits --allocate-mib 3072
    ;;
full)
    probe limits >"$OUT/limits.json"
    probe bench --histories 1024 --cases 16 --samples 6 --out "$OUT/full-1024.json"
    probe bench --histories 40000 --cases 8 --samples 6 --out "$OUT/full-40000.json"
    ;;
shards)
    srun --exact -n 1 -c 4 --mem=10G --gres=shard:radeon8060s:16 \
        pixi run --as-is -e "$PYRITE_PIXI_ENV" \
        python scripts/independent_pipeline_probe.py limits >"$OUT/limits.json"
    for size in "1024 16" "40000 8"; do
        read -r histories cases <<<"$size"
        probe bench --histories "$histories" --cases "$cases" --samples 6 --shards 16 \
            --arms pair-proc,pair-local --reference "$REFERENCE/full-$histories.json" \
            --out "$OUT/shards-$histories.json"
    done
    for arm in pair-local pair-proc; do
        probe overbudget --histories 40000 --cases 8 --shards 16 --arms "$arm" \
            --reference "$REFERENCE/full-40000.json" --out "$OUT/overbudget-$arm.json"
    done
    ;;
*)
    echo "unknown mode $MODE" >&2
    exit 2
    ;;
esac
(cd "$OUT" && sha256sum ./*.json >SHA256SUMS 2>/dev/null) || true
echo done
