#!/bin/bash
#SBATCH --cpus-per-task=6
#SBATCH --mem=13G
#SBATCH -t 12:00:00
#SBATCH -o core-parity-1618-%j.log
# #1618 CPU lockstep vs per-electron transport parity; measurement only.
# Site flags at submit: qlmc `-p cpu -w qlmc-queen`. One worker per task, so
# numba stays single-threaded; peak RSS ~2.2 GB per per-electron worker at 1536
# primaries, 2 MeV h-BN 1 mm, so --workers 5 fits --mem=13G. --brem-stride with
# --characteristic peaks near 4.5 GB per worker: --workers 3 at --mem=13G (job
# 17186; 5 workers were OOM-killed, job 17182).
# Submit from a `pyrite remote sync --pin` deployment with its printed exports.
# ARGS: the arguments of `checks/transport_core_parity_1618.py run` (mode omitted);
# set --workers to fit --mem. The JSONL output resumes a killed job.
set -euo pipefail
export PATH="$HOME/.pixi/bin:$PATH"
cd "$SLURM_SUBMIT_DIR"
if [ -x ./preflight ]; then ./preflight || exit 1; fi
export PYRITE_HOME="${PYRITE_HOME:-$PWD}"
export PYRITE_CATALOG="${PYRITE_CATALOG:-$PWD/src/pyrite/data/catalog}"
export PYRITE_USER_CATALOG="${PYRITE_USER_CATALOG:-$PWD/user-catalog}"
if [ -n "${QLMC_SCRATCH:-}" ]; then
  export TMPDIR="$QLMC_SCRATCH/jobs/$SLURM_JOB_ID"
  mkdir -p "$TMPDIR"
  trap 'rm -rf "$TMPDIR"' EXIT
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
CODE_SHA="${CODE_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
export CODE_SHA
echo "code $CODE_SHA"
pixi install --locked -e default
read -r -a argv <<<"${ARGS:?set ARGS}"
pixi run --as-is -e default python checks/transport_core_parity_1618.py run "${argv[@]}"
