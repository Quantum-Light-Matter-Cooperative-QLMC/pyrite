#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodelist=DESKTOP-QNIHO3D
#SBATCH --gres=gpu:rtx5080:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=fig2-%j.log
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
mkdir -p "$out" "$PYRITE_USER_CATALOG"
export XDG_CONFIG_HOME="$out/config" PYRITE_CONFIG_DIR="$out/config" PYRITE_STATE_DIR="$out/state"
cp .pyrite-sync "$out/sync.txt"
cp score.sbatch "$out/"
nvidia-smi > "$out/gpu.txt"
lscpu > "$out/cpu.txt"
squeue -w "$(hostname)" > "$out/node-jobs.txt"
find "$PYRITE_CATALOG" "$PYRITE_USER_CATALOG" xsgen/tables datasets -type f -print0 |
  sort -z | xargs -0 sha256sum > "$out/data.sha256"
sha256sum pixi.lock checks/escape_pruning_profile_1568.py checks/score_qualification_1567_1568.py score.sbatch > "$out/source.sha256"
pixi install --locked -e nvidia
run() {
  local seed=$1 block=$2 label="s$1-b$2"
  local cmd=(pixi run --as-is -e nvidia python -u checks/escape_pruning_profile_1568.py
      bremslib tungsten 1000 10000000 "$out/$label.json" --primaries 128
      --seed "$seed" --reps 3 --threshold 1e-8 --photon-block "$block")
  printf '%q ' "${cmd[@]}" >> "$out/commands.txt"
  printf '\n' >> "$out/commands.txt"
  /usr/bin/time -v -o "$out/$label.resources" "${cmd[@]}" > "$out/$label.log" 2>&1
}
run 11 512
run 11 256
run 11 1024
# Pick the fastest passing pruned arm from seed 11 only.
block=$(pixi run --as-is -e nvidia python - "$out" <<'PY'
import json
import sys
from pathlib import Path
from statistics import median

ranked = []
for path in Path(sys.argv[1]).glob("s11-b*.json"):
    record = json.loads(path.read_text())
    arms = record["arms"]
    if len(arms) != 3:
        raise ValueError(f"Incomplete timing record: {path}")
    if all(arm["errors"]["relative_l1"] <= 1e-7 for arm in arms):
        seconds = median(arm["candidate"]["seconds"] for arm in arms)
        ranked.append((seconds, record["policy"]["photon_block"]))
print(min(ranked)[1])
PY
)
printf '%s\n' "$block" > "$out/selected-block.txt"
for seed in 21 22 23; do
  run "$seed" "$block"
done
nvidia-smi > "$out/gpu-end.txt"
(cd "$out" && sha256sum *.json *.txt *.sbatch *.sha256 *.log *.resources > SHA256SUMS)
