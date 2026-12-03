#!/bin/bash
#SBATCH -p gpu-rocm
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
#   sbatch --gres=shard:radeon8060s:4  ...probe.sbatch DEPLOYMENT OUT_DIR preflight
#   sbatch --gres=shard:radeon8060s:32 ...probe.sbatch DEPLOYMENT OUT_DIR isolation REFERENCE_DIR
#   sbatch --gres=gpu:radeon8060s:1    ...probe.sbatch DEPLOYMENT OUT_DIR audit REFERENCE_DIR
set -euo pipefail
DEPLOYMENT=$1 OUT=$2 MODE=$3 REFERENCE=${4:-}
cd "$DEPLOYMENT"
./preflight || exit 1
# Reports record the deployed revision.
CODE_SHA=$(sed -n 's/^code_revision: //p' .pyrite-sync)
export CODE_SHA
mkdir -p "$OUT"
. checks/rocm/env.sh
[[ $PYRITE_GPU_VENDOR == amd ]] || { echo "no ROCm device" >&2; exit 1; }
export PYRITE_DATA_DIR="$PWD" PYRITE_CACHE_DIR="$PWD/cache"
export PYRITE_MC_BACKEND=rocm PYRITE_MC_TRANSPORT_CORE=per-electron PYRITE_MATH=reproducible
export NUMBA_THREADING_LAYER=threadsafe NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pyrite_gpu_sync

probe() { pixi run --as-is -e "$PYRITE_PIXI_ENV" python checks/independent_pipeline_probe.py "$@"; }

echo "mode=$MODE job=$SLURM_JOB_ID host=$(hostname) deployment=$DEPLOYMENT"
squeue -w "$(hostname)" -o "%i %j %T %b %C %m"

case $MODE in
preflight)
    # Job- and step-level limits, allocation past a step's cap, then a tiny
    # rehearsal of the shard bench and the failure trial. Needs four shards.
    echo "--- job"
    probe limits
    echo "--- one-shard step"
    srun --exact -n 1 -c 2 --mem=4G --gres=shard:1 \
        pixi run --as-is -e "$PYRITE_PIXI_ENV" \
        python checks/independent_pipeline_probe.py limits --allocate-mib 2048
    echo "--- shard bench rehearsal"
    probe bench --histories 64 --cases 4 --samples 1 --shards 2 \
        --arms pair-proc,pair-local --out "$OUT/rehearsal.json"
    probe bench --histories 1024 --cases 8 --samples 1 --shards 2 --arms pair-local \
        --orders forward --out "$OUT/reference-1024.json"
    for arm in pair-local pair-proc; do
        echo "--- overbudget rehearsal $arm"
        probe overbudget --histories 1024 --cases 8 --shards 2 --victim-shards 1 \
            --margin-mib 512 --arms "$arm" --reference "$OUT/reference-1024.json" \
            --out "$OUT/overbudget-$arm.json"
    done
    ;;
full)
    probe limits >"$OUT/limits.json"
    probe bench --histories 1024 --cases 16 --samples 6 --out "$OUT/full-1024.json"
    probe bench --histories 40000 --cases 8 --samples 6 --out "$OUT/full-40000.json"
    ;;
shards)
    srun --exact -n 1 -c 4 --mem=10G --gres=shard:16 \
        pixi run --as-is -e "$PYRITE_PIXI_ENV" \
        python checks/independent_pipeline_probe.py limits >"$OUT/limits.json"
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
audit)
    # Payload and spectrum digests for every delivered case of every batch,
    # against the full-GPU reference. Not a throughput run.
    for size in "1024 16" "40000 8"; do
        read -r histories cases <<<"$size"
        probe bench --histories "$histories" --cases "$cases" --samples 3 --parity-all \
            --reference "$REFERENCE/full-$histories.json" --out "$OUT/audit-$histories.json"
    done
    ;;
isolation)
    # Does one pipeline's failed allocation affect the other? Alternate the
    # trial with a no-ballast control, in fresh processes each time.
    for repeat in 1 2 3; do
        for arm in pair-local pair-proc; do
            for variant in fill control; do
                extra=()
                [[ $variant == control ]] && extra=(--no-fill)
                echo "--- $arm $variant $repeat $(date +%T)"
                probe overbudget --histories 40000 --cases 8 --shards 16 --arms "$arm" \
                    "${extra[@]}" --reference "$REFERENCE/full-40000.json" \
                    --out "$OUT/$arm-$variant-$repeat.json" || echo "driver failed rc=$?"
            done
        done
    done
    ;;
*)
    echo "unknown mode $MODE" >&2
    exit 2
    ;;
esac
(cd "$OUT" && sha256sum ./*.json >SHA256SUMS 2>/dev/null) || true
echo done
