#!/bin/bash
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH -t 08:00:00
#SBATCH -o char-cpu-1691-%j.log
# #1691 CPU characteristic attribution and cache scaling; measurement only.
# Site flags at submit: qlmc `-p cpu-dedicated -w qlmc-queen`. Exclusive, so no
# other job shares the node's cores, L3 or memory bandwidth during timing.
# Submit from a `pyrite remote sync --pin` deployment with its printed exports.
# OUT (default ~/runs/1691/$SLURM_JOB_ID) receives every JSON and log;
# ROWS (default ~/runs/1691/rows) holds frozen fixtures, reused when present.
# STEPS selects phases (default "freeze frozen concurrent complete").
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
CODE_SHA="${CODE_SHA:-$(git rev-parse HEAD 2>/dev/null || echo unknown)}"
export CODE_SHA
OUT="${OUT:-$HOME/runs/1691/$SLURM_JOB_ID}"
ROWS="${ROWS:-$HOME/runs/1691/rows}"
STEPS="${STEPS:-freeze frozen concurrent complete}"
FIXTURES=(au w cu alpha-quartz mos2 w-on-si)
mkdir -p "$OUT" "$ROWS"
echo "code $CODE_SHA out $OUT rows $ROWS catalog $PYRITE_CATALOG steps $STEPS"
pixi install --locked -e default
{ lscpu; free -g; pixi list -e default 2>/dev/null | grep -Ei 'numpy|openblas|mkl|blas'; } > "$OUT/node.txt" 2>&1 || true
py() { pixi run --as-is -e default python checks/characteristic_cpu_attribution_1691.py "$@"; }
single() { OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "$@"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has freeze; then
  pids=()
  for f in "${FIXTURES[@]}"; do
    if [ ! -f "$ROWS/$f/meta.json" ]; then
      single py freeze "$f" "$ROWS/$f" > "$OUT/freeze-$f.log" 2>&1 &
      pids+=($!)
    fi
  done
  for p in "${pids[@]}"; do wait "$p"; done
fi

if has frozen; then
  for f in "${FIXTURES[@]}"; do
    single py frozen "$ROWS/$f" "$OUT/frozen-$f.json" > "$OUT/frozen-$f.log" 2>&1
  done
  # Threaded BLAS, one process (the default thread pool), for contrast.
  py frozen "$ROWS/cu" "$OUT/frozen-cu-threaded.json" --headline-only \
    > "$OUT/frozen-cu-threaded.log" 2>&1
fi

if has concurrent; then
  for chunk in production 2048; do
    for n in 1 4 8 16; do
      for f in au cu; do
        pids=()
        for ((i = 0; i < n; i++)); do
          env_chunk=()
          [ "$chunk" != production ] && env_chunk=(PYRITE_MC_CHARACTERISTIC_CHUNK="$chunk")
          env "${env_chunk[@]}" C1691_WORKER="$i" C1691_WORKERS="$n" \
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
            pixi run --as-is -e default python checks/characteristic_cpu_attribution_1691.py \
            frozen "$ROWS/$f" "$OUT/conc-$chunk-$f-n$n-w$i.json" --headline-only --repeats 3 \
            --variants eedl:none:spectrum eedl:none:band \
            > "$OUT/conc-$chunk-$f-n$n-w$i.log" 2>&1 &
          pids+=($!)
        done
        for p in "${pids[@]}"; do wait "$p"; done
      done
    done
  done
fi

if has complete; then
  for f in "${FIXTURES[@]}"; do
    single py complete "$f" "$OUT/complete-$f.json" > "$OUT/complete-$f.log" 2>&1
  done
  for f in au cu; do
    PYRITE_MC_CHARACTERISTIC_CHUNK=2048 single py complete "$f" "$OUT/complete-$f-chunk2048.json" \
      > "$OUT/complete-$f-chunk2048.log" 2>&1
  done
fi

shopt -s nullglob
jsons=("$OUT"/frozen-*.json "$OUT"/conc-*.json)
[ ${#jsons[@]} -gt 0 ] && py summary "$OUT/summary.json" "${jsons[@]}" > "$OUT/summary.txt" 2>&1
(cd "$OUT" && sha256sum ./*.json ./*.log ./*.txt > SHA256SUMS) || true
echo done
