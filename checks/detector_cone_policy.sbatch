#!/bin/bash
#SBATCH -p gpu-rocm
#SBATCH --nodelist=qlmc-ace
#SBATCH --gres=gpu:radeon8060s:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH -t 06:00:00
#SBATCH -o cone203-policy-%j.log
# #203 cone half-angle scan (k/gamma): measurement only, no ledger claim.
set -euo pipefail
export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
export PYRITE_HOME="$PWD"
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="$PWD/user-catalog"
export OPENBLAS_NUM_THREADS=1
export CUPY_INSTALL_USE_HIP=1
source src/pyrite/remote/rocm_build_env.sh
_pyrite_rocm_env "$PWD"
export PYRITE_MC_BACKEND=rocm
echo "code $(cat CODE_SHA)"
pixi install --locked -e amd
OUT=${1:-cone203_policy_out}
mkdir -p "$OUT"
pixi run --as-is -e amd python checks/detector_cone_policy.py \
  --ne 512 --seeds 0 1 2 3 4 --repeats 1 "${@:2}" \
  --out "$OUT/policy.json"
