#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=DESKTOP-QNIHO3D
#SBATCH --gres=gpu:rtx5080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=fig2-fixed-5000-%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test "$(sed -n 's/^code_revision: //p' .pyrite-sync)" = 6975189d6d136d2a4f9cb426eb989eb620504f08
test "$(sed -n 's/^code_dirty: //p' .pyrite-sync)" = False
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_HOME="$PWD" PYRITE_DATA_DIR="$PWD" PYRITE_CACHE_DIR="$PWD/cache"
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog" PYRITE_USER_CATALOG="$PWD/user-catalog"
export PYRITE_MC_BACKEND=cuda PYRITE_MC_TRANSPORT_PRECISION=fp64 PYRITE_FP64=1
export PYRITE_MATH=reproducible
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
unset PYRITE_BREM_FP64_FUSED PYRITE_BREM_ZERO_SHARE PIXI_WORKSPACE_MANIFEST
out="$PWD/evidence/$SLURM_JOB_ID"
mkdir -p "$out"
export XDG_CONFIG_HOME="$out/config" PYRITE_CONFIG_DIR="$out/config" PYRITE_STATE_DIR="$out/state"
cp .pyrite-sync "$out/sync.txt"
cp precision_transport.py precision_score.py fixed_5000.{py,sbatch} "$out/"
nvidia-smi | sed 's/[[:blank:]]*$//' > "$out/gpu.txt"
lscpu > "$out/cpu.txt"
squeue -w "$(hostname)" > "$out/node-jobs.txt"
sha256sum pixi.lock precision_transport.py precision_score.py fixed_5000.py fixed_5000.sbatch > "$out/source.sha256"
pixi install --locked -e nvidia
/usr/bin/time -v -o "$out/fixed-5000.resources" pixi run --as-is -e nvidia python -u fixed_5000.py "$out/precision-score.json"
(cd "$out" && sha256sum *.json *.txt *.py *.sbatch *.sha256 *.resources > SHA256SUMS)
