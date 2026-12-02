#!/bin/bash
#SBATCH --cpus-per-task=16
#SBATCH --mem=22G
#SBATCH -t 12:00:00
#SBATCH -o core-parity-1618-%j.log
# #1618 CPU lockstep vs per-electron transport parity; measurement only.
# Site flags at submit: qlmc `-p cpu -w qlmc-queen`. One worker per task, so
# numba stays single-threaded; ~1.5 GB per worker at 1536 primaries, 1 mm h-BN.
# ARGS: the arguments of `checks/transport_core_parity_1618.py run` (mode omitted);
# set --workers to fit --mem. The JSONL output resumes a killed job.
set -euo pipefail
export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
export PYRITE_HOME="$PWD"
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="$PWD/user-catalog"
if [ -n "${QLMC_SCRATCH:-}" ]; then
  export TMPDIR="$QLMC_SCRATCH/jobs/$SLURM_JOB_ID"
  mkdir -p "$TMPDIR"
  trap 'rm -rf "$TMPDIR"' EXIT
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CODE_SHA="$(cat CODE_SHA 2>/dev/null || git rev-parse HEAD 2>/dev/null || echo unknown)"
export CODE_SHA
echo "code $CODE_SHA"
pixi install --locked -e default
read -r -a argv <<<"${ARGS:?set ARGS}"
pixi run --as-is -e default python checks/transport_core_parity_1618.py run "${argv[@]}"
