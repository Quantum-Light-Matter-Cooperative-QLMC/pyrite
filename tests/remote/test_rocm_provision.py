"""Checked AMD environment provisioning (``rocm_provision.sh``, #1611).

A fake ``pixi`` records each call, so these tests pin the contract without
ROCm or a GPU: preflight before any install, a toolchain-keyed CuPy build
cache, one verification per environment and fingerprint, and reinstalling
CuPy when an environment was built for another toolchain.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

import pyrite.remote

SCRIPT = Path(pyrite.remote.__file__).with_name("rocm_provision.sh")
CHECK_ENV = Path(__file__).parents[2] / "checks/rocm/env.sh"

_FAKE_PIXI = """#!/bin/bash
echo "pixi $*" >> "$PIXI_CALLS"
case "$1" in
  info) printf '{"cache_dir": "%s"}\\n' "$FAKE_CACHE" ;;
  run)
    if [[ ${*: -1} == - ]]; then cat > /dev/null; echo "verified"
    elif [[ ${*: -1} == *runtimeGetVersion* ]]; then
      [[ $PYRITE_ROCM_CHECK_SDK == "$FAKE_SDK" && $CUPY_CACHE_DIR == "$FAKE_CACHE/cupy-714" ]] || exit 1
      echo "$TEST_RUNTIME"
    elif [[ $4 == rocm-wheel-gfx1151 ]]; then echo "$FAKE_SDK"
    else echo "$FAKE_PREFIX"
    fi ;;
esac
"""


def _rocm(tmp_path, *, headers=True):
    rocm = tmp_path / "rocm"
    include = rocm / "include"
    (include / "roctracer").mkdir(parents=True, exist_ok=True)
    if headers:
        (include / "hip").mkdir(exist_ok=True)
        (include / "hip" / "hip_runtime.h").write_text("")
    for header in ("roctx.h", "roctracer/roctx.h", "roctracer/roctracer_ext.h"):
        (include / header).write_text("")
    for lib in ("hipblas", "hipsparse", "hipfft", "rocsolver"):
        (include / f"{lib}.h").write_text("")
    (rocm / "lib").mkdir(exist_ok=True)
    (rocm / "lib" / "libroctx64.so").write_text("")
    return rocm


def _tools(tmp_path, hip="7.1.0"):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    scripts = {
        "pixi": _FAKE_PIXI,
        "hipconfig": f"#!/bin/sh\necho {hip}\n",
        "hipcc": "#!/bin/sh\necho 'clang version 20.0.0'\n",
        "c++": "#!/bin/sh\necho 'g++ 14.2.0'\n",
    }
    for name, body in scripts.items():
        (bin_dir / name).write_text(body)
        (bin_dir / name).chmod(0o755)
    return bin_dir


def _provision(
    tmp_path, *, hip="7.1.0", arch="gfx1151", headers=True, kfd=True, extra=None, check=False
):
    checkout = tmp_path / "checkout"
    checkout.mkdir(exist_ok=True)
    (checkout / "pixi.lock").write_text(
        "- pypi: https://files.pythonhosted.org/packages/aa/cupy-14.2.0.tar.gz\n"
    )
    prefix = tmp_path / "env"
    (prefix / "conda-meta").mkdir(parents=True, exist_ok=True)
    cache = tmp_path / "cache"
    calls = tmp_path / "calls.log"
    calls.write_text("")
    kfd_path = tmp_path / "kfd"
    if kfd:
        kfd_path.write_text("")
    bin_dir = _tools(tmp_path, hip)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "ROCM_HOME": str(_rocm(tmp_path, headers=headers)),
        "HCC_AMDGPU_TARGET": arch,
        "PIXI_CALLS": str(calls),
        "FAKE_CACHE": str(cache),
        "FAKE_PREFIX": str(prefix),
        "PYRITE_ROCM_KFD": str(kfd_path),
        **(extra or {}),
    }
    command = '. "$1" && pyrite_rocm_provision pixi runtime-amd "$2"'
    if check:
        (checkout / "src").symlink_to(SCRIPT.parents[2], target_is_directory=True)
        sdk = tmp_path / "pack/env"
        (sdk / "bin").mkdir(parents=True)
        for path in (sdk / "bin/rocm-sdk", bin_dir / "rocminfo"):
            path.write_text("#!/bin/sh\necho 'Name: gfx1151'\n")
            path.chmod(0o755)
        env.update(FAKE_SDK=str(sdk), PYRITE_CACHE_DIR=str(cache))
        command = 'cd "$2" && . "$3" && pyrite_gpu_sync -q && pyrite_gpu_sync -q && pyrite_gpu_info'
    completed = subprocess.run(  # noqa: S603
        ["/bin/bash", "-uc", command, "_", str(SCRIPT), str(checkout), str(CHECK_ENV)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    return completed, calls.read_text().splitlines(), cache, prefix


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("runtime", ["71460850", "70152801"])
def test_gpu_checks_require_the_verified_gfx1151_runtime(tmp_path, packed, runtime):
    extra = {"TEST_RUNTIME": runtime}
    if packed:
        extra["PYRITE_PACK_DEPENDENCY_PREFIX"] = str(tmp_path / "pack")
    completed, calls, _, prefix = _provision(tmp_path, check=True, extra=extra)
    assert ("pixi install --locked -e rocm-wheel-gfx1151" in calls) == (not packed)
    assert "pixi install --locked -e amd" in calls
    if runtime != "71460850":
        assert completed.returncode != 0
        assert "expected gfx1151 HIP 71460850" in completed.stderr
        return
    assert completed.returncode == 0, completed.stderr
    assert "CuPy runtime: gfx1151 HIP 71460850" in completed.stdout
    assert completed.stderr.count("rocm-check: gfx1151 HIP 71460850") == 2
    assert not any("reinstall" in call for call in calls)
    assert "hip=7.1.0" in (prefix / "conda-meta/pyrite-cupy-hip.fingerprint").read_text()


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_gpu_checks_reject_a_missing_pack_sdk(tmp_path):
    result, calls, _, _ = _provision(
        tmp_path, check=True, extra={"PYRITE_PACK_DEPENDENCY_PREFIX": str(tmp_path / "missing")}
    )
    assert result.returncode != 0
    assert "missing gfx1151 SDK" in result.stderr
    assert not any("rocm-wheel-gfx1151" in line or "runtimeGetVersion" in line for line in calls)


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize(
    "options", [{"arch": "gfx1100"}, {"extra": {"PYRITE_ROCM_USE_HOST": "1"}}, {"kfd": False}]
)
def test_gpu_checks_leave_other_devices_and_explicit_host_alone(tmp_path, options):
    completed, calls, _, _ = _provision(tmp_path, check=True, **options)
    assert completed.returncode == 0, completed.stderr
    assert not any("rocm-wheel-gfx1151" in line or "runtimeGetVersion" in line for line in calls)
    assert "CuPy runtime:" not in completed.stdout
    if options.get("kfd") is False:
        assert "pixi install --locked -e nvidia -q" in calls


def _cupy_build(cache):
    build = cache / "uv-cache" / "sdists-v10" / "pypi" / "cupy" / "14.2.0" / "wheel.whl"
    build.parent.mkdir(parents=True)
    build.write_text("")
    return build


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_first_provision_installs_verifies_and_stamps(tmp_path):
    completed, calls, cache, prefix = _provision(tmp_path)

    assert completed.returncode == 0, completed.stderr
    assert calls[0].startswith("pixi info --json")
    assert "pixi install --locked -e runtime-amd" in calls
    assert sum(call.endswith("python -") for call in calls) == 1
    stamp = (prefix / "conda-meta" / "pyrite-cupy-hip.fingerprint").read_text()
    assert "arch=gfx1151" in stamp and "hip=7.1.0" in stamp
    assert stamp.endswith("cupy=https://files.pythonhosted.org/packages/aa/cupy-14.2.0.tar.gz\n")
    assert (cache / "uv-cache" / "pyrite-cupy-hip.toolchain").is_file()

    # Same toolchain: no second verification, no reinstall.
    completed, calls, _, _ = _provision(tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert not any(call.endswith("python -") or "reinstall" in call for call in calls)


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
@pytest.mark.parametrize("change", [{"hip": "7.2.0"}, {"arch": "gfx1100"}])
def test_toolchain_change_discards_cached_cupy_and_reinstalls(tmp_path, change):
    assert _provision(tmp_path)[0].returncode == 0
    build = _cupy_build(tmp_path / "cache")

    completed, calls, _, prefix = _provision(tmp_path, **change)

    assert completed.returncode == 0, completed.stderr
    assert not build.exists()
    assert "discarding cached CuPy builds" in completed.stderr
    assert "pixi reinstall --locked -e runtime-amd cupy" in calls
    assert sum(call.endswith("python -") for call in calls) == 1
    stamp = (prefix / "conda-meta" / "pyrite-cupy-hip.fingerprint").read_text()
    assert ("hip=7.2.0" in stamp) or ("arch=gfx1100" in stamp)


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_unchanged_toolchain_keeps_the_cached_cupy_build(tmp_path):
    assert _provision(tmp_path)[0].returncode == 0
    build = _cupy_build(tmp_path / "cache")

    assert _provision(tmp_path)[0].returncode == 0
    assert build.exists()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"headers": False}, "no HIP headers"),
        ({"arch": ""}, "GPU architecture unknown"),
    ],
)
def test_missing_toolchain_fails_before_any_install(tmp_path, kwargs, message):
    # Without rocminfo on PATH an empty HCC_AMDGPU_TARGET stays unknown.
    completed, calls, _, _ = _provision(tmp_path, **kwargs)

    assert completed.returncode != 0
    assert message in completed.stderr
    assert not any("install" in call for call in calls)


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_without_a_gpu_verification_is_deferred_and_unstamped(tmp_path):
    completed, calls, _, prefix = _provision(tmp_path, kfd=False)

    assert completed.returncode == 0, completed.stderr
    assert "smoke test deferred" in completed.stderr
    assert not any(call.endswith("python -") for call in calls)
    assert not (prefix / "conda-meta" / "pyrite-cupy-hip.fingerprint").exists()


@pytest.mark.skipif(shutil.which("flock") is None, reason="needs util-linux flock")
def test_detached_environments_only_on_request_and_across_filesystems(tmp_path):
    config = tmp_path / "checkout" / ".pixi" / "config.toml"
    assert _provision(tmp_path)[0].returncode == 0
    assert not config.exists()

    other = Path("/dev/shm")
    if not other.is_dir() or other.stat().st_dev == tmp_path.stat().st_dev:
        pytest.skip("needs a second filesystem for the pixi cache")
    with tempfile.TemporaryDirectory(dir=other) as cache:
        completed, _, _, _ = _provision(
            tmp_path, extra={"PYRITE_PIXI_DETACHED_ENVS": "1", "FAKE_CACHE": cache}
        )
    assert completed.returncode == 0, completed.stderr
    assert "detached-environments = true" in config.read_text()


@pytest.mark.parametrize("runtime,expected", [("71460850", 0), ("70152801", 1)])
def test_developer_tests_require_selected_wheel_runtime(tmp_path, runtime, expected):
    """A host fallback must not silently reintroduce HIP shutdown warnings."""
    sdk = tmp_path / "bin/rocm-sdk"
    sdk.parent.mkdir()
    sdk.touch(mode=0o755)
    fake = tmp_path / "pixi"
    fake.write_text("""#!/bin/bash
if [[ "$5" == python ]]; then
    echo "$TEST_RUNTIME"
else
    echo "$PYRITE_TEST_BACKEND $PYRITE_MC_BACKEND $CUPY_CACHE_DIR $PYRITE_ROCM_CHECK_SDK $*"
fi
""")
    fake.chmod(0o755)
    completed = subprocess.run(  # noqa: S603
        [
            "/bin/bash",
            "-c",
            """
. "$1"
pyrite_rocm_test "$2" "$3" tests/example.py -k sample || exit 1
test -z "${PYRITE_ROCM_CHECK_SDK:-}${CUPY_CACHE_DIR:-}${PYRITE_TEST_BACKEND:-}"
""",
            "_",
            str(SCRIPT),
            str(fake),
            str(tmp_path),
        ],
        env={
            "HOME": str(tmp_path),
            "PATH": "/usr/bin:/bin",
            "TEST_RUNTIME": runtime,
            "PYRITE_CACHE_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == expected
    if expected:
        assert "71460850" in completed.stderr
        assert "pyrite-dev test" not in completed.stdout
    else:
        assert f"rocm rocm {tmp_path}/cupy-714 {tmp_path}" in completed.stdout
        assert "run --as-is -e amd pyrite-dev test tests/example.py -k sample" in completed.stdout
