#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:50:00
set -euo pipefail
./preflight
: "${G4_PREFIX:?set the pinned Geant4 installation}" "${OUTPUT:?set a new replay directory}"
: "${PYRITE_CATALOG:?set the replay catalog explicitly}"
export PATH="$HOME/.pixi/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
incident=$1
histories=$2
populations=$3
mkdir -p "$OUTPUT"
(
  flock -x 9
  pixi install --locked -e runtime-cpu
) 9>"$OUTPUT/install.lock"

rung=${SLURM_ARRAY_TASK_ID:-0}
dest="$OUTPUT/$rung"
mkdir "$dest"
options=(--order 8)
if (( rung == 1 )); then
  options=(--fine --order 16)
fi
printf 'source_revision=%s\nslurm_job=%s\nenergy_MeV=%s\nhistories=%s\n' \
  "$CODE_SHA" "$SLURM_JOB_ID" "$incident" "$histories" > "$dest/run.log"
replay=(pixi run --as-is -e runtime-cpu python -m checks.w_transport_tails.replay)
"${replay[@]}" table "$incident" "$G4_PREFIX/share/Geant4/data/EMLOW8.8/brem_SB/br74" \
  "$dest/table.npz" "${options[@]}"
(
  cd "$populations"
  grep -E '[[:space:]]\./(ss.t0|pyrite-ss)\.rows$' SHA256SUMS | sha256sum --check --strict
)
"${replay[@]}" score "$dest/table.npz" "$histories" "$dest/dpwa.npz" "$populations/ss.t0.rows"
"${replay[@]}" score "$dest/table.npz" "$histories" "$dest/pyrite.npz" "$populations/pyrite-ss.rows"
(
  cd "$dest"
  sha256sum table.npz dpwa.npz pyrite.npz run.log > SHA256SUMS
)
