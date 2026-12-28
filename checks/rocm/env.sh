# shellcheck shell=bash
# Shared job environment for #888 evaluation scripts, sourced from the synced
# checkout root on either GPU partition. AMD nodes get the same CuPy-HIP build
# environment as `pyrite run --remote` (src/pyrite/remote/rocm_build_env.sh).
# On gfx1151 use the locked SDK at runtime to avoid HIP 7.1 shutdown leaks.
# NVIDIA nodes use `nvidia`. Pass `-e "$PYRITE_PIXI_ENV"` to `pixi run`.
export PATH="$HOME/.pixi/bin:$PATH"
export PYRITE_HOME="$PWD" PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
export PYRITE_USER_CATALOG="$PWD/user-catalog" XDG_CONFIG_HOME="$PWD/.xdg-config"
mkdir -p "$XDG_CONFIG_HOME" "$PYRITE_USER_CATALOG"
if [ -e "${PYRITE_ROCM_KFD:-/dev/kfd}" ] && command -v rocminfo >/dev/null 2>&1; then
    export PYRITE_GPU_VENDOR=amd PYRITE_MC_BACKEND=rocm
    export CUPY_INSTALL_USE_HIP=1 CUPY_NUM_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-8}"
    # shellcheck source=src/pyrite/remote/rocm_provision.sh
    . src/pyrite/remote/rocm_provision.sh && _pyrite_rocm_env "$PWD"
else
    export PYRITE_GPU_VENDOR=nvidia PYRITE_MC_BACKEND=cuda
fi

# pixi GPU environment of this node: `nvidia` or `amd` (#1462).
export PYRITE_PIXI_ENV="$PYRITE_GPU_VENDOR"

pyrite_gpu_sync() {
    local prefix
    # AMD: ROCm preflight, toolchain-keyed CuPy cache, HIP smoke test (#1611);
    # pixi install options (e.g. -q) apply to NVIDIA only.
    if [ "$PYRITE_GPU_VENDOR" = amd ]; then
        # An earlier sync (e.g. the other checkout of a benchmark) must
        # never alter the compiler or fingerprint used for a CuPy build.
        if [[ -n ${PYRITE_ROCM_CHECK_SDK:-} ]]; then
            unset CUPY_CACHE_DIR
        fi
        unset PYRITE_ROCM_CHECK_SDK PYRITE_ROCM_CHECK_RUNTIME
        pyrite_rocm_provision pixi "$PYRITE_PIXI_ENV" "$PWD" || return 1
        if [[ ${HCC_AMDGPU_TARGET:-} == gfx1151 && ${PYRITE_ROCM_USE_HOST:-0} != 1 ]]; then
            if [[ -n ${PYRITE_PACK_DEPENDENCY_PREFIX:-} ]]; then
                prefix="$PYRITE_PACK_DEPENDENCY_PREFIX/env"
            else
                pixi install --locked -e rocm-wheel-gfx1151 || return 1
                prefix=$(pixi run --as-is -e rocm-wheel-gfx1151 \
                    python -c 'import sys; print(sys.prefix)') || return 1
            fi
            pyrite_rocm_check_runtime pixi "$prefix" || return 1
        fi
    else
        pixi install --locked -e "$PYRITE_PIXI_ENV" "$@"
    fi
}

pyrite_gpu_info() {
    echo "c++: $(command -v c++ || echo none); CXX: ${CXX:-unset}"
    if [ "$PYRITE_GPU_VENDOR" = amd ]; then
        if [[ -n ${PYRITE_ROCM_CHECK_RUNTIME:-} ]]; then
            echo "CuPy runtime: $PYRITE_ROCM_CHECK_RUNTIME ($PYRITE_ROCM_CHECK_SDK)"
            echo "Host toolchain:"
        fi
        rocminfo | grep -E "Marketing Name|Name: +gfx"
        hipconfig --full 2>&1
    else
        nvidia-smi
    fi
    # Informational only: never fail a caller running under set -e.
    return 0
}
