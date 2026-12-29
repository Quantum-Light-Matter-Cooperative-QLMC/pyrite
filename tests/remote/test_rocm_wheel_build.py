"""The ROCm wheel build cache only accepts matching, intact artifacts."""

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "src/pyrite/remote/rocm_wheel_build.sh"
ACTIVATION = SCRIPT.with_name("rocm_activate.sh")
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux ROCm build tools")


def _executable(path, text):
    path.write_text(f"#!/bin/bash\n{text}\n")
    path.chmod(0o755)


def _wheel_environment(prefix):
    sdk = prefix / "sdk"
    sdk_bin = sdk / "bin"
    tools = prefix / "bin"
    sdk_bin.mkdir(parents=True)
    tools.mkdir()
    _executable(sdk_bin / "hipcc", "exit 1")
    _executable(sdk_bin / "amdclang++", "echo AMD clang version test")
    _executable(tools / "rocm-sdk", 'printf "%s\\n" "$TEST_SDK"')
    _executable(tools / "python", 'printf "%s\\n" "$TEST_IDENTITY"')
    return {
        **os.environ,
        "CONDA_PREFIX": str(prefix),
        "PATH": f"{tools}:{os.environ['PATH']}",
        "TEST_SDK": str(sdk),
        "TEST_IDENTITY": "7.14.1 gfx1151 cp313",
    }


@pytest.mark.parametrize("borrowed", [False, True])
def test_pixi_activation_uses_the_sdk_from_the_prefix(tmp_path, borrowed):
    env = _wheel_environment(tmp_path / "wheel")
    # An SDK environment must keep its own toolchain when nested in a check.
    env["PYRITE_ROCM_CHECK_SDK"] = str(tmp_path / "other")
    if borrowed:
        env["PYRITE_ROCM_CHECK_SDK"] = env["CONDA_PREFIX"]
        env["CONDA_PREFIX"] = str(tmp_path / "amd")
    env["PIXI_PROJECT_ROOT"] = str(ACTIVATION.parents[3])
    env["PYRITE_ROCM_USE_HOST"] = "0"
    env["LD_LIBRARY_PATH"] = "/legacy"
    result = subprocess.run(
        [
            "/bin/bash",
            "-c",
            '. "$1"; . "$1"; printf "%s\\n" "$ROCM_PATH" "$CXX" "$HCC_AMDGPU_TARGET" '
            '"$LD_LIBRARY_PATH" "$PYRITE_ROCM_SHIM_STATE"',
            "_",
            str(ACTIVATION),
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    sdk = Path(env["TEST_SDK"])
    assert result.stdout.splitlines() == [
        str(sdk),
        str(sdk / "bin/amdclang++"),
        "gfx1151",
        f"{sdk}/lib:/legacy",
        "none",
    ]


@pytest.mark.parametrize(
    ("identity", "tampered", "expected"),
    [
        ("7.14.1 gfx1151 cp313", False, "wheel"),
        ("7.14.1 gfx1201 cp313", False, "cache miss"),
        ("7.14.0 gfx1151 cp313", False, "no verified SDK helper source"),
        ("7.14.1 gfx1151 cp313", True, "checksum mismatch"),
    ],
)
def test_wheel_cache_identity(tmp_path, identity, tampered, expected):
    env = _wheel_environment(tmp_path)
    env["TEST_IDENTITY"] = identity
    compiler = Path(env["TEST_SDK"]) / "bin/amdclang++"
    _executable(tmp_path / "bin/curl", "echo 'cache miss' >&2; exit 1")
    compiler_hash = hashlib.sha256(compiler.read_bytes()).hexdigest()
    recipe_hash = hashlib.sha256(
        SCRIPT.read_bytes() + SCRIPT.with_name("rocm_wheel_env.sh").read_bytes()
    ).hexdigest()
    fingerprint = (
        "schema=4; hip=1; rpath=0\n"
        "cupy=14.2.0\n"
        "sdist=cfed725e612178cfbdbf62f4a3a598b60edecbbca718c0d4580c21a16ae4a62c\n"
        "rocm=7.14.1\n"
        "rocm_sdist=ffea97f6a9da9987a9260f9e635995b27a44dd6985d1b2b1663431356aaf669b\n"
        "arch=gfx1151\nabi=cp313\n"
        f"compiler=AMD clang version test\ncompiler_sha256={compiler_hash}\n"
        f"recipe_sha256={recipe_hash}\n"
    )
    cache = tmp_path / "cache"
    artifact = cache / hashlib.sha256(fingerprint.encode()).hexdigest()
    artifact.mkdir(parents=True)
    wheel = artifact / "cupy-14.2.0-cp313-cp313-linux_x86_64.whl"
    wheel.write_bytes(b"modified" if tampered else b"wheel")
    (artifact / "toolchain.txt").write_text(fingerprint)
    wheel_hash = hashlib.sha256(b"wheel").hexdigest()
    helper = artifact / "rocm-7.14.1-py3-none-any.whl"
    helper.write_bytes(b"SDK helper")
    helper_hash = hashlib.sha256(helper.read_bytes()).hexdigest()
    (artifact / "SHA256SUMS").write_text(
        f"{wheel_hash}  ./{wheel.name}\n{helper_hash}  ./{helper.name}\n"
    )
    result = subprocess.run(
        ["/bin/bash", str(SCRIPT), str(cache), "--pack"],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    if expected == "wheel":
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [str(wheel), str(helper)]
    else:
        assert result.returncode != 0
        assert expected in result.stderr
