#!/usr/bin/env bash
# Capture one CUDA tutorial on the lab GPU (#776).
#
# From a clean checkout of the branch on the box (a git clone or `git archive`
# of the commit under test):
#   sbatch checks/tutorial_capture_cuda.sbatch 19-tuning-cuda-execution
# Copy docs/notebooks/__marimo__/session/<name>.py.json and the corresponding
# docs/notebooks/*/<name>.marimo back; remove its old .ipynb when promoting.
# Native captures fail closed if the computational source is stale; regenerate
# changed CUDA tutorials before merging their computational changes.
#SBATCH --job-name=pyrite-tutorial-cuda
#SBATCH --partition=gpu
#SBATCH --gres=gpu:rtx5080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=tutorial-cuda-%j.log
set -euo pipefail
name=${1:?usage: sbatch checks/tutorial_capture_cuda.sbatch <tutorial-name>}
root=${SLURM_SUBMIT_DIR:-$PWD}
cd "$root"
export PATH=$HOME/.pixi/bin:$PATH  # SLURM batch environments lack pixi
export PYRITE_HOME=$root PYRITE_CATALOG=$root/src/pyrite/data/catalog
PYRITE_USER_CATALOG=$(mktemp -d)/catalog
XDG_CONFIG_HOME=$(mktemp -d)  # ignore the box's stale catalog pin
export PYRITE_USER_CATALOG XDG_CONFIG_HOME
echo "revision=$(git rev-parse HEAD 2>/dev/null || echo archive) tutorial=$name"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
pixi install --locked -e nvidia
pixi run --as-is -e nvidia pyrite tables fetch
pixi run --as-is -e nvidia python docs/_notebooks.py --capture-session "$name"
