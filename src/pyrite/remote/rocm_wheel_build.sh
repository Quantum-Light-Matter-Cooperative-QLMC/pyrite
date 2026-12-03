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

[[ $# -ge 1 && $# -le 2 && ${2:---pack} == --pack ]] \
    || fail "usage: rocm-build-wheel CACHE [--pack]"
cache=$1
mkdir -p "$cache"
cache=$(realpath "$cache")
prefix=$(realpath "${CONDA_PREFIX:?activate the ROCm wheel build environment}")

identity=$(_pyrite_rocm_wheel_identity "$prefix")
read -r rocm_version arch python_abi <<< "$identity"
sdk=$(_pyrite_rocm_wheel_root "$prefix" "$arch")
# AMD publishes the SDK command as an sdist. pixi-pack can only inject a wheel.
[[ $rocm_version == 7.14.1 ]] || fail "no verified SDK helper source for ROCm $rocm_version"
rocm_sha256=ffea97f6a9da9987a9260f9e635995b27a44dd6985d1b2b1663431356aaf669b
rocm_url="https://repo.amd.com/rocm/whl-multi-arch/rocm-$rocm_version.tar.gz"
compiler_version=$("$sdk/bin/amdclang++" --version | sed -n '1p')
compiler_hash=$(sha256sum "$sdk/bin/amdclang++")
# The build recipe (flags, linker overrides, audits) keys the cache with the inputs.
recipe_hash=$(cat "${BASH_SOURCE[0]}" "$(dirname "${BASH_SOURCE[0]}")/rocm_wheel_env.sh" | sha256sum)
fingerprint=$(printf '%s\n' \
    'schema=4; hip=1; rpath=0' "cupy=$cupy_version" "sdist=$cupy_sha256" \
    "rocm=$rocm_version" "rocm_sdist=$rocm_sha256" "arch=$arch" "abi=$python_abi" \
    "compiler=$compiler_version" "compiler_sha256=${compiler_hash%% *}" "recipe_sha256=${recipe_hash%% *}")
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
    # Conda Python embeds its own prefix RPATH in both shared-linker commands.
    env -u CPATH -u C_INCLUDE_PATH -u CPLUS_INCLUDE_PATH -u HIP_PATH -u HIP_DEVICE_LIB_PATH \
        -u CFLAGS -u CXXFLAGS -u CPPFLAGS -u LDFLAGS \
        PATH="$sdk/bin:$PATH" ROCM_HOME="$sdk" ROCM_PATH="$sdk" HIPCC="$sdk/bin/hipcc" \
        LD_LIBRARY_PATH="$sdk/lib:$prefix/lib" LIBRARY_PATH="$sdk/lib" \
        CC="$sdk/bin/amdclang" CXX="$sdk/bin/amdclang++" HCC_AMDGPU_TARGET="$arch" \
        LDSHARED="$sdk/bin/amdclang -shared" LDCXXSHARED="$sdk/bin/amdclang++ -shared" \
        CUPY_INSTALL_USE_HIP=1 CUPY_INSTALL_NO_RPATH=1 CUPY_NUM_NVCC_THREADS=1 CUPY_NUM_BUILD_JOBS=4 \
        PIP_NO_CACHE_DIR=1 TMPDIR="$tmp" \
        python -m pip wheel --no-deps --no-build-isolation --wheel-dir "$tmp/wheels" \
        "$tmp/$cupy_sdist" >&2
    curl --retry 2 --max-time 120 -fLsS "$rocm_url" -o "$tmp/rocm-$rocm_version.tar.gz"
    printf '%s  %s\n' "$rocm_sha256" "$tmp/rocm-$rocm_version.tar.gz" | sha256sum -c --status
    "$prefix/bin/python" -m pip wheel --no-deps --no-build-isolation --no-cache-dir \
        --wheel-dir "$tmp/wheels" "$tmp/rocm-$rocm_version.tar.gz" >&2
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
helper="$artifact/rocm-$rocm_version-py3-none-any.whl"
[[ ${#wheels[@]} -eq 1 && -f "$helper" && $(cat "$artifact/toolchain.txt") == "$fingerprint" ]] \
    || fail "invalid wheel cache entry: $artifact"
(cd "$artifact" && sha256sum -c --status SHA256SUMS) || fail "wheel checksum mismatch: $artifact"
printf '%s\n' "${wheels[0]}"
if [[ ${2:-} == --pack ]]; then
    printf '%s\n' "$helper"
fi
