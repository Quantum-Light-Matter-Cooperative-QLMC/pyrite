#!/bin/bash
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:45:00
set -euo pipefail

# Submit from the pinned deployment with its sync exports. Use a private
# packed project environment containing the wheel built from that revision.
cd "$SLURM_SUBMIT_DIR"
./preflight || exit 1
runtime=$1
project=$2
out=$3
mkdir -p "$out"
. "$runtime/activate.sh"
. src/pyrite/remote/rocm_wheel_env.sh
_pyrite_rocm_activate_wheels "$runtime/env"
export PYRITE_MC_BACKEND=rocm PYRITE_FP64=1 PYRITE_BREM_FP64_FUSED=fp64
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYRITE_BREM_ROCM_AOT CUPY_CACHE_IN_MEMORY
export CUPY_CACHE_DIR="$out/cache-build" NUMBA_CACHE_DIR="$out/numba"
runner=("$project/bin/python" -I checks/brem_rocm_aot_1724.py)
"${runner[@]}" build "$out/artifact"
"${runner[@]}" build "$out/rebuilt"
cmp "$out/artifact/bremslib-fp64.hsaco" "$out/rebuilt/bremslib-fp64.hsaco"
cmp "$out/artifact/manifest.json" "$out/rebuilt/manifest.json"
mkdir "$out/incompatible"
cp "$out/artifact/bremslib-fp64.hsaco" "$out/incompatible/"
sed 's/"gfx1151[^"]*"/"gfx1100"/' "$out/artifact/manifest.json" > "$out/incompatible/manifest.json"

sample() {
    local rep=$1 arm=$2 cache=$3 artifact=${4:-}
    CUPY_CACHE_DIR="$out/$cache" PYRITE_BREM_ROCM_AOT="$artifact" \
        "${runner[@]}" sample "$arm" "$out/$rep-$arm"
}
# Populate the shared Numba cache before timing any of the compared arms.
sample prime cold cache-prime
for rep in 1 2 3; do
    if [[ $rep == 2 ]]; then
        sample "$rep" aot "cache-$rep-aot" "$out/artifact"
    fi
    sample "$rep" cold "cache-$rep-jit"
    sample "$rep" warm "cache-$rep-jit"
    if [[ $rep != 2 ]]; then
        sample "$rep" aot "cache-$rep-aot" "$out/artifact"
    fi
done
sample 1 incompatible cache-incompatible "$out/incompatible"
"${runner[@]}" compare "$out" | tee "$out/comparison.json"
