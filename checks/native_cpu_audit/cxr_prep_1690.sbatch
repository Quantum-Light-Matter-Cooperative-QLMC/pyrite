#!/bin/bash
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:35:00
#SBATCH --job-name=cxr-prep-1690
set -euo pipefail

suite=${1:?benchmark artifact directory}
deploy=${2:?pinned deployment directory}
profile=${3:?absolute path to cxr_prep_1690.py}
: "${CODE_SHA:?export the revision printed by pyrite remote sync --pin}"
cd "$deploy"
./preflight || exit 1
out="$suite/$SLURM_JOB_ID"
mkdir -p "$out/user-catalog" "$out/xdg"
exec > >(tee "$out/run.log") 2>&1

record_checksums() {
    (
        cd "$out"
        find . -maxdepth 1 -type f ! -name SHA256SUMS ! -name run.log -print0 |
            sort -z | xargs -0 -r sha256sum > SHA256SUMS
    )
}
trap record_checksums EXIT

allocation_record=$(scontrol show job "$SLURM_JOB_ID" -d -o)
taskset -pc "$$"
python3 -c 'import os; a = sorted(os.sched_getaffinity(0)); print("Slurm OS CPUs", a); assert len(a) == 4, a'
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_DATA_DIR="$deploy" PYRITE_CACHE_DIR="$out/cache" PYRITE_HOME="$out"
export PYRITE_CATALOG="$deploy/src/pyrite/data/catalog" PYRITE_USER_CATALOG="$out/user-catalog"
export XDG_CONFIG_HOME="$out/xdg"
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64 PYRITE_MATH=reproducible
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYRITE_FFT_THREADS=1
echo "$allocation_record"
hostname
lscpu -e=cpu,core,socket,node
sha256sum pixi.lock "$profile"
find "$PYRITE_CATALOG" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$out/catalog.sha256"
install_started=$SECONDS
timeout 90 pixi install --locked -e default
echo "locked_install_s=$((SECONDS-install_started))"
py=(pixi run --as-is -e default python)
for case in photon-case layered; do
    arm=0
    for threads in 1 4 4 1; do
        arm=$((arm+1))
        export NUMBA_NUM_THREADS=$threads
        export NUMBA_CACHE_DIR="$out/jit-$case-t$threads"
        opts=()
        if ((arm <= 2)); then opts=(--stage); fi
        name="$case-a$arm-t$threads"
        echo "START $name"
        rc=0
        timeout 540 "${py[@]}" "$profile" "$case" "$out/$name.json" "${opts[@]}" \
            2>&1 | tee "$out/$name.log" || rc=$?
        echo "$name rc=$rc" | tee -a "$out/arms.log"
        if ((rc != 0)); then exit "$rc"; fi
    done
done
