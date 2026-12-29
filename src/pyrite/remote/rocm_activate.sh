# shellcheck shell=bash
# Pixi activation of the `amd` feature (`amd` and `runtime-amd`, #1611).
#
# Pixi applies activation to PyPI source builds as well as to `pixi run` and
# `pixi shell`, so every install of either AMD environment builds CuPy for HIP
# (the feature's activation.env sets CUPY_INSTALL_USE_HIP=1) with the same
# ROCm root, compiler and header shim as the SLURM prelude. Without this a bare
# `pixi install -e runtime-amd` fell through to a CUDA build.
#
# Activation must never fail a command: a host without ROCm gets one warning,
# and the CuPy build then fails on the missing HIP toolchain. Hard, actionable
# checks live in rocm_provision.sh (`pyrite_rocm_provision`).
# GPU checks can borrow an SDK after provisioning the host-built amd environment.
# Activate it inside the Pixi process so the caller retains its build toolchain.
_pyrite_sdk_prefix=${CONDA_PREFIX:-}
if [ ! -x "$_pyrite_sdk_prefix/bin/rocm-sdk" ] && [ -n "${PYRITE_ROCM_CHECK_SDK:-}" ]; then
  _pyrite_sdk_prefix=$PYRITE_ROCM_CHECK_SDK
fi
if [ "${PYRITE_ROCM_USE_HOST:-0}" != 1 ] && [ -n "$_pyrite_sdk_prefix" ] \
  && [ -x "$_pyrite_sdk_prefix/bin/rocm-sdk" ] && [ -n "${PIXI_PROJECT_ROOT:-}" ] \
  && [ -f "$PIXI_PROJECT_ROOT/src/pyrite/remote/rocm_wheel_env.sh" ]; then
  # shellcheck source=src/pyrite/remote/rocm_wheel_env.sh
  . "$PIXI_PROJECT_ROOT/src/pyrite/remote/rocm_wheel_env.sh"
  _pyrite_rocm_activate_wheels "$_pyrite_sdk_prefix" \
    || echo "rocm-env: ROCm wheel SDK activation failed" >&2
elif [ -z "${ROCM_HOME:-}" ] && [ ! -d /opt/rocm ] && ! command -v hipconfig >/dev/null 2>&1; then
  echo "rocm-env: no ROCm toolchain found (ROCM_HOME, /opt/rocm or hipconfig);" \
    "the amd environments build CuPy for HIP and need ROCm" >&2
elif [ -n "${PIXI_PROJECT_ROOT:-}" ] \
  && [ -f "$PIXI_PROJECT_ROOT/src/pyrite/remote/rocm_build_env.sh" ]; then
  # shellcheck source=src/pyrite/remote/rocm_build_env.sh
  echo "rocm-env: using host ROCm fallback" >&2
  . "$PIXI_PROJECT_ROOT/src/pyrite/remote/rocm_build_env.sh"
  PYRITE_ROCM_ENV_QUIET=1 _pyrite_rocm_env "$PIXI_PROJECT_ROOT" \
    || echo "rocm-env: ROCm build environment setup failed; CuPy may not build" >&2
fi
unset _pyrite_sdk_prefix
