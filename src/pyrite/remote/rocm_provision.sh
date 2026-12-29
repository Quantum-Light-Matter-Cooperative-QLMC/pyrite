# shellcheck shell=bash
# Checked provisioning of the AMD pixi environments (`amd`, `runtime-amd`; #1611).
#
#   . src/pyrite/remote/rocm_provision.sh
#   pyrite_rocm_provision <pixi> <environment> [checkout]
#
# Used by the AMD SLURM install block and checks/rocm/env.sh. Steps:
#
# 1. Build environment (rocm_build_env.sh) and a preflight that fails before
#    any CuPy build when ROCm, the GPU architecture or a compiler is missing.
# 2. CuPy build cache guard. uv keys a built sdist wheel on the sdist and its
#    config-settings only, never on CUPY_INSTALL_USE_HIP, ROCm, the GPU
#    architecture or the compiler, so a toolchain change would silently reuse
#    a stale build. The toolchain fingerprint is stamped beside pixi's uv cache;
#    on a mismatch the cached CuPy builds are discarded and rebuilt. Wheels
#    already linked into environments are untouched.
# 3. `pixi install --locked`; an environment stamped with another fingerprint
#    gets `pixi reinstall cupy`.
# 4. Verification once per environment and fingerprint: CuPy must be a HIP
#    build and run an elementwise, reduction, FFT and RawKernel smoke test on
#    the GPU. Only then is the environment stamped.
#
# Steps 2-4 hold an flock beside the pixi cache, so concurrent jobs on a node
# neither purge nor build underneath one another.
#
# PYRITE_PIXI_DETACHED_ENVS=1 lets step 1 place the workspace's environments
# beside the pixi cache (pixi `detached-environments`, written to the
# checkout's .pixi/config.toml) when the checkout and cache are on different
# filesystems: pixi then hardlinks instead of copying (~3 min on an NFS
# checkout with node-local cache, against seconds). The setting applies to
# every environment of that checkout, so callers enable it only for checkouts
# they own (revision-pinned deployments).

_PYRITE_PROVISION_DIR=$(dirname "${BASH_SOURCE[0]}")
# shellcheck source=src/pyrite/remote/rocm_build_env.sh
. "$_PYRITE_PROVISION_DIR/rocm_build_env.sh"
# shellcheck source=src/pyrite/remote/rocm_smoke.sh
. "$_PYRITE_PROVISION_DIR/rocm_smoke.sh"

_pyrite_rocm_fail() {
  echo "rocm-provision: $*" >&2
  return 1
}

_pyrite_rocm_preflight() {
  # Run after _pyrite_rocm_env. Each failure names what to install or set.
  local compiler=${CXX:-c++}
  [ -e "$ROCM_HOME/include/hip/hip_runtime.h" ] \
    || _pyrite_rocm_fail "no HIP headers under ROCM_HOME=$ROCM_HOME;" \
      "install ROCm (hip-dev / rocm-hip-sdk) or set ROCM_HOME to its root" || return 1
  command -v hipcc >/dev/null 2>&1 || [ -x "$ROCM_HOME/bin/hipcc" ] \
    || _pyrite_rocm_fail "hipcc not found on PATH or in $ROCM_HOME/bin;" \
      "install the ROCm HIP compiler (hipcc)" || return 1
  command -v "$compiler" >/dev/null 2>&1 \
    || _pyrite_rocm_fail "C++ compiler $compiler not found; install g++ or set CXX" || return 1
  [ -n "${HCC_AMDGPU_TARGET:-}" ] \
    || _pyrite_rocm_fail "GPU architecture unknown (rocminfo reported no gfx target);" \
      "run on the GPU node or set HCC_AMDGPU_TARGET (e.g. gfx1151)" || return 1
  return 0
}

_pyrite_rocm_toolchain_fingerprint() {
  # Every input that changes the compiled CuPy-HIP extension, one per line.
  local compiler=${CXX:-c++} hipcc
  hipcc=$(command -v hipcc 2>/dev/null || echo "$ROCM_HOME/bin/hipcc")
  printf 'schema=1\n'
  printf 'use_hip=%s\n' "${CUPY_INSTALL_USE_HIP:-}"
  printf 'rocm_home=%s\n' "$ROCM_HOME"
  printf 'hip=%s\n' "$(hipconfig --version 2>/dev/null || echo unknown)"
  printf 'arch=%s\n' "$HCC_AMDGPU_TARGET"
  printf 'hipcc=%s %s\n' "$hipcc" "$("$hipcc" --version 2>/dev/null | grep -m1 -i 'clang version')"
  printf 'cxx=%s %s\n' "$compiler" "$("$compiler" --version 2>/dev/null | head -n 1)"
  printf 'shim=%s\n' "${PYRITE_ROCM_SHIM_STATE:-none}"
}

_pyrite_rocm_cupy_lock() {
  # The locked CuPy distribution (sdist URL); "none" if the lock has none.
  grep -m1 -o 'https://[^ ]*/cupy-[0-9][^ /]*\.tar\.gz' "$1/pixi.lock" 2>/dev/null || echo none
}

_pyrite_rocm_detached_envs() {
  # <checkout> <cache>: opt-in env placement beside the cache (header comment).
  local checkout=$1 cache=$2 config=$1/.pixi/config.toml
  [ "${PYRITE_PIXI_DETACHED_ENVS:-}" = 1 ] || return 0
  [ "$(stat -c %d "$checkout")" = "$(stat -c %d "$cache")" ] && return 0
  if [ -f "$config" ]; then
    grep -q '^detached-environments' "$config" \
      || echo "rocm-provision: $config exists without detached-environments;" \
        "environments are copied, not hardlinked" >&2
    return 0
  fi
  mkdir -p "$checkout/.pixi" || return 1
  printf '%s\n' "# Written by rocm_provision.sh (#1611): environments live beside the" \
    "# pixi cache, on its filesystem, so installs hardlink instead of copying." \
    "detached-environments = true" > "$config.$$" && mv -f "$config.$$" "$config"
  echo "rocm-provision: placing environments beside the pixi cache ($config)" >&2
}

_pyrite_rocm_verify() {
  _pyrite_rocm_smoke "$1" run --as-is -e "$2" python
}

_pyrite_rocm_install() {
  # <pixi> <environment> <checkout> <cache> <toolchain> <env fingerprint>; holds the flock.
  local pixi=$1 environment=$2 checkout=$3 uv=$4/uv-cache toolchain=$5 wanted=$6 prefix stamp
  if [ "$(cat "$uv/pyrite-cupy-hip.toolchain" 2>/dev/null)" != "$toolchain" ]; then
    if compgen -G "$uv/sdists-v*/pypi/cupy" >/dev/null; then
      echo "rocm-provision: CuPy HIP toolchain changed; discarding cached CuPy builds" >&2
      rm -rf "$uv"/sdists-v*/pypi/cupy || return 1
    fi
    mkdir -p "$uv" && printf '%s\n' "$toolchain" > "$uv/pyrite-cupy-hip.toolchain.$$" \
      && mv -f "$uv/pyrite-cupy-hip.toolchain.$$" "$uv/pyrite-cupy-hip.toolchain" || return 1
  fi
  (cd "$checkout" && "$pixi" install --locked -e "$environment") || return 1
  prefix=$(cd "$checkout" && "$pixi" run --as-is -e "$environment" \
    python -c 'import sys; print(sys.prefix)') || return 1
  stamp=$prefix/conda-meta/pyrite-cupy-hip.fingerprint
  [ "$(cat "$stamp" 2>/dev/null)" = "$wanted" ] && return 0
  if [ -f "$stamp" ]; then
    echo "rocm-provision: $environment was built for another toolchain; reinstalling cupy" >&2
    (cd "$checkout" && "$pixi" reinstall --locked -e "$environment" cupy) || return 1
  fi
  if [ ! -e "${PYRITE_ROCM_KFD:-/dev/kfd}" ]; then
    echo "rocm-provision: no /dev/kfd; CuPy HIP smoke test deferred to a GPU job" >&2
    return 0
  fi
  (cd "$checkout" && _pyrite_rocm_verify "$pixi" "$environment") \
    || _pyrite_rocm_fail "installed CuPy failed verification in $environment" || return 1
  printf '%s\n' "$wanted" > "$stamp.$$" && mv -f "$stamp.$$" "$stamp"
}

pyrite_rocm_provision() {
  local pixi=${1:?pixi executable} environment=${2:?pixi environment} checkout=${3:-$PWD}
  local cache toolchain
  checkout=$(cd "$checkout" && pwd) || return 1
  echo "rocm-provision: using host ROCm fallback" >&2
  _pyrite_rocm_env "$checkout" || _pyrite_rocm_fail "ROCm build environment setup failed" || return 1
  _pyrite_rocm_preflight || return 1
  export CUPY_INSTALL_USE_HIP=1
  cache=$(cd "$checkout" && "$pixi" info --json 2>/dev/null \
    | python3 -c 'import json, sys; print(json.load(sys.stdin)["cache_dir"])') \
    || _pyrite_rocm_fail "cannot read the pixi cache directory from '$pixi info --json'" || return 1
  mkdir -p "$cache" || return 1
  _pyrite_rocm_detached_envs "$checkout" "$cache" || return 1
  toolchain=$(_pyrite_rocm_toolchain_fingerprint)
  (
    flock -w 3600 9 || _pyrite_rocm_fail "timed out waiting for $cache/pyrite-cupy-hip.lock" || exit 1
    _pyrite_rocm_install "$pixi" "$environment" "$checkout" "$cache" "$toolchain" \
      "$(printf '%s\ncupy=%s\n' "$toolchain" "$(_pyrite_rocm_cupy_lock "$checkout")")"
  ) 9>"$cache/pyrite-cupy-hip.lock"
}

# Select the SDK only for runs after the host-built amd environment exists.
# The SDK path alone does not prove which HIP library the CuPy extension loaded.
pyrite_rocm_check_runtime() {
  local pixi=$1 prefix=$2 runtime cache="${PYRITE_CACHE_DIR:-$HOME/.cache/pyrite}/cupy-714"
  [[ -x "$prefix/bin/rocm-sdk" ]] || _pyrite_rocm_fail "missing gfx1151 SDK in $prefix" || return 1
  runtime=$(PYRITE_ROCM_CHECK_SDK="$prefix" CUPY_CACHE_DIR="$cache" \
    "$pixi" run --as-is -e amd python -c '
import os
import cupy as cp
if os.environ.get("ROCM_SDK_TARGET_FAMILY") != "gfx1151":
    raise SystemExit("expected the locked gfx1151 SDK")
r = cp.cuda.runtime
if not r.is_hip:
    raise SystemExit("expected a CuPy HIP build")
arch = r.getDeviceProperties(0)["gcnArchName"]
if isinstance(arch, bytes):
    arch = arch.decode()
if arch.partition(":")[0] != "gfx1151":
    raise SystemExit(f"expected gfx1151, got {arch}")
print(r.runtimeGetVersion())
') || return 1
  if [[ "$runtime" != 71460850 ]]; then
    _pyrite_rocm_fail "expected gfx1151 HIP 71460850, got HIP $runtime"
    return 1
  fi
  export PYRITE_ROCM_CHECK_SDK="$prefix" CUPY_CACHE_DIR="$cache"
  PYRITE_ROCM_CHECK_RUNTIME="gfx1151 HIP $runtime"
  echo "rocm-check: $PYRITE_ROCM_CHECK_RUNTIME" >&2
}

# After provisioning the amd developer environment, use the same locked
# gfx1151 userspace SDK as the packed runtime for this test process only.
pyrite_rocm_test() {
  [[ $# -ge 3 ]] || { _pyrite_rocm_fail "expected pixi, SDK prefix and test selection"; return 1; }
  local pixi=${1:?pixi executable} prefix=${2:?wheel SDK environment prefix}
  local PYRITE_ROCM_CHECK_SDK PYRITE_ROCM_CHECK_RUNTIME CUPY_CACHE_DIR
  local -x PYRITE_TEST_BACKEND=rocm PYRITE_MC_BACKEND=rocm
  shift 2
  pyrite_rocm_check_runtime "$pixi" "$prefix" || return 1
  "$pixi" run --as-is -e amd pyrite-dev test "$@"
}
