#!/bin/bash
#SBATCH --partition=cpu-dedicated
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:15:00
set -euo pipefail
./preflight
: "${OUTPUT:?set the replay directory}" "${PYRITE_CATALOG:?set the replay catalog explicitly}"
export PATH="$HOME/.pixi/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
populations=$1
table=$(realpath "$2")
histories=$3
seed_base=$4
task=${SLURM_ARRAY_TASK_ID:-0}
arms=(dpwa pyrite)
arm=${arms[task % 2]}
seed=$((seed_base + task / 2))
source_shard="$populations/$arm/$seed"
dest="$OUTPUT/$arm/$seed"
mkdir -p "$OUTPUT/$arm"
mkdir "$dest"
work=$(mktemp -d)
cleanup() {
  rm -f -- "$work/track.rows"
  rmdir "$work"
}
trap cleanup EXIT
(
  cd "$source_shard"
  sha256sum -c --quiet SHA256SUMS
)
(
  cd "$(dirname "$table")"
  grep -E '  table\.npz$' SHA256SUMS | sha256sum --check --strict
)
zstd -q -d -o "$work/track.rows" "$source_shard/track.rows.zst"
pixi run --as-is -e runtime-cpu python -m checks.w_transport_tails.replay score \
  "$table" "$histories" "$dest/scores.npz" "$work/track.rows"
printf 'source_revision=%s\njob=%s\nseed=%s\narm=%s\nhistories=%s\n' \
  "$CODE_SHA" "$SLURM_JOB_ID" "$seed" "$arm" "$histories" > "$dest/run.log"
(
  cd "$dest"
  sha256sum scores.npz run.log > SHA256SUMS
)
