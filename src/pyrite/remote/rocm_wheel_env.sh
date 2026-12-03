# shellcheck shell=bash
# Shared activation for a single-target ROCm SDK installed from AMD wheels.

_pyrite_rocm_wheel_root() {
    local prefix root arch=$2
    prefix=$(realpath "$1") || return 1
    root=$(ROCM_SDK_TARGET_FAMILY="$arch" "$prefix/bin/rocm-sdk" path --root) || return 1
    root=$(realpath "$root") || return 1
    case "$root/" in
        "$prefix/"*) ;;
        *) printf 'rocm-env: SDK root is outside %s: %s\n' "$prefix" "$root" >&2; return 1 ;;
    esac
    [[ -x "$root/bin/hipcc" && -x "$root/bin/amdclang++" ]] || {
        echo "rocm-env: the wheel SDK compiler is missing under $root" >&2
        return 1
    }
    printf '%s\n' "$root"
}

_pyrite_rocm_wheel_identity() {
    "$1/bin/python" - <<'PY'
import re
import sysconfig
from importlib.metadata import distributions, version

rocm = version("rocm")
devices = [
    (match[1], package.version)
    for package in distributions()
    if (match := re.fullmatch(r"rocm-sdk-device-(gfx[0-9a-f]+)", package.metadata["Name"]))
]
if len(devices) != 1 or devices[0][1] != rocm:
    raise SystemExit("expected one GPU target wheel matching the ROCm metapackage")
print(rocm, devices[0][0], sysconfig.get_config_var("SOABI"))
PY
}

_pyrite_rocm_activate_wheels() {
    local sdk identity arch
    identity=$(_pyrite_rocm_wheel_identity "$1") || return 1
    read -r _ arch _ <<< "$identity"
    sdk=$(_pyrite_rocm_wheel_root "$1" "$arch") || return 1
    export ROCM_SDK_TARGET_FAMILY="$arch"
    export ROCM_HOME="$sdk" ROCM_PATH="$sdk" HCC_AMDGPU_TARGET="$arch"
    export HIPCC="$sdk/bin/hipcc" CC="$sdk/bin/amdclang" CXX="$sdk/bin/amdclang++"
    export PYRITE_ROCM_SHIM_STATE=none
    case ":$PATH:" in *":$sdk/bin:"*) ;; *) export PATH="$sdk/bin:$PATH" ;; esac
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$sdk/lib:"*) ;;
        *) export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
}
