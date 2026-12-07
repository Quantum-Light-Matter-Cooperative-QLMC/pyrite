#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=00:45:00
set -euo pipefail
./preflight
: "${OUTPUT:?set a new result directory}" "${BEAM_KEV:?set the beam}" "${HISTORIES:?set the primary count}"
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_MC_BACKEND=cpu PYRITE_PREPARED_BREMSLIB_CACHE="$OUTPUT/prepared"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir "$OUTPUT"
printf 'source_revision=%s\nslurm_job=%s\n' "$CODE_SHA" "$SLURM_JOB_ID" > "$OUTPUT/estimator.log"
pixi install --locked -e runtime-cpu
pixi run --as-is -e runtime-cpu python checks/fixed_w_brem/estimator.py "$BEAM_KEV" "$HISTORIES" \
  "$OUTPUT/estimator-$BEAM_KEV" >> "$OUTPUT/estimator.log"
