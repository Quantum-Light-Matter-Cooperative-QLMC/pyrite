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
backend=${5:-rocm}
mkdir -p "$out"
export PYRITE_MC_BACKEND="$backend" PYRITE_FP64=1 PYRITE_BREM_FP64_FUSED=fp64
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYRITE_BREM_ROCM_AOT PYRITE_ROCM_KERNEL_BUNDLE PYRITE_GPU_KERNEL_BUNDLE CUPY_CACHE_IN_MEMORY
export CUPY_CACHE_DIR="$out/cache-build" NUMBA_CACHE_DIR="$out/numba"
if [[ ${4:-} == managed ]]; then
    JOBDIR="$out/job"
    mkdir -p "$JOBDIR"
    export CUDA_CACHE_PATH="$out/driver-cache"
    mkdir -p "$CUDA_CACHE_PATH"
    . "$runtime"
    runner=(python -I checks/brem_rocm_aot_1724.py)
elif [[ $backend == cuda ]]; then
    export PATH="$HOME/.pixi/bin:$PATH"
    export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$out/driver-cache}"
    mkdir -p "$CUDA_CACHE_PATH"
    pixi install --locked -e "$runtime"
    runner=(pixi run --as-is -e "$runtime" python -I checks/brem_rocm_aot_1724.py)
else
    . "$runtime/activate.sh"
    . src/pyrite/remote/rocm_wheel_env.sh
    _pyrite_rocm_activate_wheels "$runtime/env"
    runner=("$project/bin/python" -I checks/brem_rocm_aot_1724.py)
fi
if [[ ${4:-} == managed ]]; then
    case_flags=()
    if [[ ${6:-} == no-cxr ]]; then
        case_flags+=(--no-cxr)
    fi
    cuda_primaries=${PYRITE_BUNDLE_BENCH_PRIMARIES:-64}
    managed_sample() {
        local arm=$1 local_cache=$2 bundle=${3:-} label=${4:-1}
        local fp64_mode=${5:-fp64} mode=${6:-band}
        CUPY_CACHE_DIR="$out/$local_cache" PYRITE_GPU_KERNEL_BUNDLE="$bundle" \
            PYRITE_BREM_FP64_FUSED="$fp64_mode" "${runner[@]}" sample "$arm" "$out/$label-$arm" \
            --bundle-matrix --primaries "$cuda_primaries" --mode "$mode" "${case_flags[@]}"
    }
    # Build from kernels exercised at this deployment's final dependency prefix.
    PYRITE_GPU_KERNEL_BUNDLE_REPORT="$out/provision-status" managed_sample capture cache-seed off seed-fp64
    PYRITE_GPU_KERNEL_BUNDLE_REPORT="$out/provision-status" managed_sample capture cache-seed off seed-spectrum auto spectrum
    PYRITE_GPU_KERNEL_BUNDLE_REPORT="$out/provision-status" managed_sample capture cache-seed off seed-band auto
    path=$("${runner[@]}" build-bundle "$out/cache-seed")
    ln -s "$path" "$out/bundle"
    managed_sample bundle cache-bundle
    grep -Fx "using $path" "$JOBDIR/gpu-kernel-bundle"
    managed_sample cold cache-cold off
    managed_sample warm cache-cold off
    mkdir "$out/mismatch"
    sed -E 's/"arch": "[^"]+"/"arch": "incompatible"/' "$path/manifest.json" \
        > "$out/mismatch/manifest.json"
    managed_sample bundle-mismatch cache-mismatch "$out/mismatch"
    "${runner[@]}" compare "$out" --bundle | tee "$out/comparison.json"
    exit
fi
if [[ ${4:-} == bundle ]]; then
    case_flags=()
    if [[ ${6:-} == no-cxr ]]; then
        case_flags+=(--no-cxr)
    fi
    bundle_sample() {
        local label=$1 arm=$2 cache=$3 bundle=${4:-} fp64_mode=${5:-fp64} mode=${6:-band}
        CUPY_CACHE_DIR="$out/$cache" PYRITE_GPU_KERNEL_BUNDLE="$bundle" \
            PYRITE_BREM_FP64_FUSED="$fp64_mode" "${runner[@]}" sample "$arm" "$out/$label-$arm" \
            --bundle-matrix --mode "$mode" --primaries "${PYRITE_BUNDLE_BENCH_PRIMARIES:-64}" "${case_flags[@]}"
    }
    bundle_sample seed-band capture cache-seed
    bundle_sample seed-spectrum capture cache-seed "" auto spectrum
    bundle_sample seed-auto-band capture cache-seed "" auto
    "${runner[@]}" build-bundle "$out/cache-seed" "$out/bundle"
    mkdir "$out/mismatch"
    sed -E 's/"arch": "[^"]+"/"arch": "incompatible"/' "$out/bundle/manifest.json" > "$out/mismatch/manifest.json"
    for rep in 1 2 3; do
        fp64_mode=fp64
        mode=band
        if [[ $rep == 2 ]]; then
            fp64_mode=auto
            mode=spectrum
            bundle_sample "$rep" bundle "cache-$rep-bundle" "$out/bundle" "$fp64_mode" "$mode"
        elif [[ $rep == 3 ]]; then
            fp64_mode=auto
        fi
        bundle_sample "$rep" cold "cache-$rep-cold" "" "$fp64_mode" "$mode"
        bundle_sample "$rep" warm "cache-$rep-cold" "" "$fp64_mode" "$mode"
        if [[ $rep != 2 ]]; then
            bundle_sample "$rep" bundle "cache-$rep-bundle" "$out/bundle" "$fp64_mode" "$mode"
        fi
    done
    bundle_sample 1 bundle-mismatch cache-mismatch "$out/mismatch"
    "${runner[@]}" compare "$out" --bundle | tee "$out/comparison.json"
    exit
fi
"${runner[@]}" build "$out/artifact"
"${runner[@]}" build "$out/rebuilt"
cmp "$out/artifact/bremslib-fp64.hsaco" "$out/rebuilt/bremslib-fp64.hsaco"
cmp "$out/artifact/manifest.json" "$out/rebuilt/manifest.json"
cp -R "$out/artifact" "$out/incompatible"
for folder in "" "/single"; do
    sed 's/"gfx1151[^"]*"/"gfx1100"/' "$out/artifact$folder/manifest.json" \
        > "$out/incompatible$folder/manifest.json"
done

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
