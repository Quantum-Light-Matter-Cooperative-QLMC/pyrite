#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH -t 06:00:00
#SBATCH -o char1692-%j.log
# #1692 characteristic primary-band attribution (checks/characteristic_band_1692.py).
# usage (from a pinned deployment root, after `pyrite remote sync --pin`):
#   sbatch -p gpu-cuda|gpu-rocm checks/characteristic_band_1692.sbatch OUTROOT [FIXTURES] [MODE]
# MODE: all (default) | adaptive | frozen | profile. FIXTURES: comma list (default all).
# PROBE_OBSERVABLES=cxr,brem,characteristic opts characteristic into stopping (#1456).
# Writes OUTROOT/<job>/: per fixture adaptive json/npz/capture, frozen json, and
# (profile) one nsys or rocprofv3 window per arm with its counts json.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
[ -x ./preflight ] && { ./preflight || exit 1; }
export TMPDIR="/scratch/$USER/jobs/$SLURM_JOB_ID"; mkdir -p "$TMPDIR"
. checks/rocm/env.sh
export PATH="$PATH:/usr/local/cuda/bin"
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
echo "code $(grep code_revision .pyrite-sync 2>/dev/null) node $(hostname) vendor $PYRITE_GPU_VENDOR"
pyrite_gpu_sync || exit 1
pyrite_gpu_info
OUT="${1:?OUTROOT}/${SLURM_JOB_ID}"
FIXTURES="${2:-au-thick,w-thick,cu,hbn,mos2-layered}"
MODE="${3:-all}"
mkdir -p "$OUT"
export PROBE_ALLOW_UNIGNORED=1
PY=(pixi run --as-is -e "$PYRITE_PIXI_ENV" python checks/characteristic_band_1692.py)
status=0
IFS=, read -r -a names <<< "$FIXTURES"
for name in "${names[@]}"; do
    if [ "$MODE" = all ] || [ "$MODE" = adaptive ]; then
        "${PY[@]}" adaptive "$OUT/$name" --fixture "$name" --repeats 2 \
            ${PROBE_OBSERVABLES:+--observables "$PROBE_OBSERVABLES"} || status=1
    fi
    cap="$OUT/$name.capture.pkl"
    [ -f "$cap" ] || cap="${1}/captures/$name.capture.pkl"
    if [ -f "$cap" ] && { [ "$MODE" = all ] || [ "$MODE" = frozen ]; }; then
        "${PY[@]}" frozen "$cap" "$OUT/$name-frozen" --repeats 5 || status=1
    fi
    if [ -f "$cap" ] && { [ "$MODE" = all ] || [ "$MODE" = profile ]; }; then
        for arm in band spectrum direct; do
            dir="$OUT/profile-$name-$arm"
            mkdir -p "$dir"
            if [ "$PYRITE_GPU_VENDOR" = nvidia ]; then
                nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
                    --capture-range=cudaProfilerApi --capture-range-end=stop -o "$dir/trace" -f true \
                    "${PY[@]}" window "$cap" "$arm" > "$dir/window.log" 2>&1 || status=1
                nsys export --type sqlite -o "$dir/trace.sqlite" -f true "$dir/trace.nsys-rep" > /dev/null
            else
                # ROCm counts need a CuPy wheel built against the locked ROCm SDK and
                # its rocprofv3 (see the #1620 wheeltrace recipe); not run in this job.
                echo "rocprofv3 window not run on $PYRITE_GPU_VENDOR" > "$dir/window.log"
                continue
            fi
            "${PY[@]}" counts "$dir" > "$dir/counts.json" || status=1
        done
    fi
done
( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
echo "exit $status"
exit $status
