#!/usr/bin/env bash
# Build CuPy against a pinned, single-target AMD wheel SDK in a Pixi environment.
set -Eeuo pipefail

# shellcheck source=src/pyrite/remote/rocm_wheel_env.sh
. "$(dirname "${BASH_SOURCE[0]}")/rocm_wheel_env.sh"

cupy_version=14.2.0
cupy_sdist="cupy-$cupy_version.tar.gz"
cupy_sha256=cfed725e612178cfbdbf62f4a3a598b60edecbbca718c0d4580c21a16ae4a62c
cupy_url="https://files.pythonhosted.org/packages/dc/10/059a92d40b161ea24607c9e41a75098812ca7021f2b565524f87beba15c9/$cupy_sdist"

fail() {
    printf 'rocm-build-wheel: %s\n' "$*" >&2
    exit 1
}

[[ $# -eq 1 ]] || fail "pass one wheel cache directory"
cache=$1
mkdir -p "$cache"
cache=$(realpath "$cache")
prefix=$(realpath "${CONDA_PREFIX:?activate the ROCm wheel build environment}")

sdk=$(_pyrite_rocm_wheel_root "$prefix")
identity=$(_pyrite_rocm_wheel_identity "$prefix")
read -r rocm_version arch python_abi <<< "$identity"
compiler_version=$("$sdk/bin/amdclang++" --version | sed -n '1p')
compiler_hash=$(sha256sum "$sdk/bin/amdclang++")
fingerprint=$(printf '%s\n' \
    'schema=2; hip=1; rpath=0' "cupy=$cupy_version" "sdist=$cupy_sha256" \
    "rocm=$rocm_version" "arch=$arch" "abi=$python_abi" \
    "compiler=$compiler_version" "compiler_sha256=${compiler_hash%% *}")
key=$(printf '%s\n' "$fingerprint" | sha256sum)
artifact="$cache/${key%% *}"

exec 9>"$artifact.lock"
flock -w 3600 9 || fail "timed out waiting for $artifact.lock"
shopt -s nullglob
if [[ ! -e "$artifact" ]]; then
    tmp=$(mktemp -d "$cache/.build-XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
    mkdir "$tmp/wheels"
    curl --retry 2 --max-time 120 -fLsS "$cupy_url" -o "$tmp/$cupy_sdist"
    printf '%s  %s\n' "$cupy_sha256" "$tmp/$cupy_sdist" | sha256sum -c --status
    env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u HIP_PATH -u HIP_DEVICE_LIB_PATH \
        PATH="$sdk/bin:$PATH" ROCM_HOME="$sdk" ROCM_PATH="$sdk" HIPCC="$sdk/bin/hipcc" \
        LD_LIBRARY_PATH="$sdk/lib:$prefix/lib" LIBRARY_PATH="$sdk/lib" \
        CC="$sdk/bin/amdclang" CXX="$sdk/bin/amdclang++" HCC_AMDGPU_TARGET="$arch" \
        LDFLAGS= CUPY_INSTALL_USE_HIP=1 CUPY_INSTALL_NO_RPATH=1 CUPY_NUM_NVCC_THREADS=1 \
        PIP_NO_CACHE_DIR=1 TMPDIR="$tmp" \
        python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$tmp/wheels" \
        "$tmp/$cupy_sdist" >&2
    wheels=("$tmp/wheels"/cupy-*.whl)
    [[ ${#wheels[@]} -eq 1 ]] || fail "expected one CuPy wheel"
    "$prefix/bin/python" - "${wheels[0]}" "$tmp" <<'PYTHON'
import pathlib
import re
import subprocess
import sys
import zipfile

with zipfile.ZipFile(sys.argv[1]) as wheel:
    scratch = pathlib.Path(sys.argv[2]) / "check.so"
    for name in wheel.namelist():
        if not name.endswith(".so"):
            continue
        scratch.write_bytes(wheel.read(name))
        dynamic = subprocess.check_output(["readelf", "-d", scratch], text=True)
        for paths in re.findall(r"\((?:RPATH|RUNPATH)\).*?\[(.*?)\]", dynamic):
            if any(part.startswith("/") for part in paths.split(":")):
                raise SystemExit(f"non-relocatable ELF search path in {name}: {paths}")
PYTHON
    printf '%s\n' "$fingerprint" > "$tmp/wheels/toolchain.txt"
    (cd "$tmp/wheels" && sha256sum ./*.whl > SHA256SUMS)
    mv -T "$tmp/wheels" "$artifact"
fi
wheels=("$artifact"/cupy-*.whl)
[[ ${#wheels[@]} -eq 1 && $(cat "$artifact/toolchain.txt") == "$fingerprint" ]] \
    || fail "invalid wheel cache entry: $artifact"
(cd "$artifact" && sha256sum -c --status SHA256SUMS) || fail "wheel checksum mismatch: $artifact"
printf '%s\n' "${wheels[0]}"
