"""Qualify Ferrite release artifacts with the system Python and clean venvs."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import venv
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "native/ferrite"
DEPENDENCY_NOTICES = "LICENSE-DEPENDENCIES"
PRIMARY = ("manylinux_2_28_x86_64", "win_amd64")
MACOS = ("macosx_11_0_arm64",)
PLATFORMS = PRIMARY + MACOS
BUILDS = {
    "manylinux_2_28_x86_64": (
        "ubuntu-latest",
        "x86_64-unknown-linux-gnu",
        "/opt/python/cp313-cp313/bin/python",
    ),
    "win_amd64": ("windows-latest", "x86_64-pc-windows-msvc", "python"),
    "macosx_11_0_arm64": ("macos-15", "aarch64-apple-darwin", "python"),
}


def selected_platforms():
    return {"primary": PRIMARY, "macos": MACOS}[os.environ.get("FERRITE_CHANNEL", "primary")]


def targets():
    builds = []
    for platform in selected_platforms():
        runner, target, interpreter = BUILDS[platform]
        builds.append(dict(os=runner, target=target, platform=platform, interpreter=interpreter))
    print("builds=" + json.dumps(builds))
    print("runners=" + json.dumps([build["os"] for build in builds]))


def wheel_name(platform):
    native = tomllib.loads((NATIVE / "pyproject.toml").read_text(encoding="utf-8"))
    version = native["project"]["version"]
    main = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cargo = tomllib.loads((NATIVE / "Cargo.toml").read_text(encoding="utf-8"))
    assert cargo["package"]["version"] == version
    assert "abi3-py313" in cargo["dependencies"]["pyo3"]["features"]
    assert main["project"]["optional-dependencies"]["ferrite"] == [f"pyrite-ferrite=={version}"]
    return f"pyrite_ferrite-{version}-cp313-abi3-{platform}.whl"


# Workspace MIT licenses omitted from published crate archives. Match the
# revision recorded by Cargo, including faer's separate algorithm notices.
WORKSPACE_LICENSES = {
    "9d4107bdd6a75598aed4a60fe46200c9e9f4e653": "equator",
    "c9061f3da9a7cc53b0d388f26ab6bb95422823c3": "equator",
    "0539947ffb757a739d7e703a7d2fa0c792a909c1": "faer",
    "8dfcceee8eb3d81231366acc9d3f157ac5e7057a": "faer",
    "806b012a6f5ee0615042bf64675180fb97ff2ccc": "nano-gemm",
    "d5f1cd77f0af31fb90aa0d128a76e2366c5dabc7": "nano-gemm",
    "5eb07fd7b68edf0a5e19f71737d315f72a510295": "pulp",
}


def write_notices():
    """Collect declared licenses and shipped notices from the locked Rust crates."""
    output = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--format-version", "1"], cwd=NATIVE
    )
    packages = json.loads(output)["packages"]
    sections = ["Ferrite Rust dependency notices (from Cargo.lock)"]
    for package in sorted(packages, key=lambda item: (item["name"], item["version"])):
        if package["source"] is None:
            continue
        source = Path(package["manifest_path"]).parent
        sections.append(
            f"{package['name']} {package['version']} | {package['license'] or package['license_file']}"
        )
        sections.append(package["repository"] or package["source"])
        notice_names = ("LICENSE", "LICENCE", "COPYING", "COPYRIGHT", "NOTICE", "UNLICENSE")
        notices = {
            path
            for path in source.iterdir()
            if path.is_file() and path.name.upper().startswith(notice_names)
        }
        if package["license_file"]:
            notices.add(source / package["license_file"])
        if not notices or package["name"] == "faer":
            vcs = json.loads((source / ".cargo_vcs_info.json").read_text(encoding="utf-8"))
            revision = vcs["git"]["sha1"]
            owner = WORKSPACE_LICENSES.get(revision)
            if not owner or package["license"] != "MIT":
                raise ValueError(f"Review missing license for {source.name} at {revision}")
            sections.extend(
                (
                    f"Workspace LICENSE at {revision}",
                    (NATIVE / "notices" / owner).read_text(encoding="utf-8"),
                )
            )
        for path in sorted(notices):
            sections.extend((path.relative_to(source).as_posix(), path.read_text(encoding="utf-8")))
    (NATIVE / DEPENDENCY_NOTICES).write_text(
        "\n\n".join(sections) + "\n", encoding="utf-8", newline="\n"
    )


def audit(directory, platform):
    (wheel,) = directory.glob("pyrite_ferrite-*.whl")
    assert wheel.name == wheel_name(platform), wheel.name
    assert (NATIVE / DEPENDENCY_NOTICES).is_file(), (
        "Generate locked Rust dependency notices before building."
    )
    with ZipFile(wheel) as archive:
        info = wheel.name.split("-cp313-")[0] + ".dist-info"
        tags = archive.read(f"{info}/WHEEL").decode().splitlines()
        assert f"Tag: cp313-abi3-{platform}" in tags
        assert "Root-Is-Purelib: false" in tags
        suffix = ".pyd" if platform == "win_amd64" else ".abi3.so"
        extension = "_pyrite_ferrite/_pyrite_ferrite" + suffix
        payload = {name for name in archive.namelist() if not name.startswith(info + "/")}
        assert payload == {"_pyrite_ferrite/__init__.py", extension}, payload
        # Leave the dynamic imports in the build log for release review.
        with tempfile.TemporaryDirectory() as temp:
            binary = archive.extract(extension, temp)
            if platform == "win_amd64":
                command = ["llvm-objdump", "-p"]
            elif platform == "macosx_11_0_arm64":
                command = ["otool", "-L"]
            else:
                command = ["readelf", "-d"]
            subprocess.run([*command, binary], check=True)
        for license_file in NATIVE.glob("LICENSE-*"):
            (path,) = [
                name
                for name in archive.namelist()
                if name.endswith(f"/licenses/{license_file.name}")
            ]
            assert archive.read(path) == license_file.read_bytes(), path
        assert (NATIVE / "LICENSE-PYRITE").read_bytes() == (ROOT / "LICENSE.txt").read_bytes()


def _release_files():
    version = wheel_name(PLATFORMS[0]).split("-")[1]
    try:
        with urlopen(
            f"https://pypi.org/pypi/pyrite-ferrite/{version}/json", timeout=30
        ) as response:
            return {file["filename"]: file for file in json.load(response)["urls"]}
    except HTTPError as exc:
        if exc.code != 404:
            raise
        return {}


def validate_files(files, required):
    allowed = {wheel_name(platform) for platform in PLATFORMS}
    missing = {wheel_name(platform) for platform in required} - files.keys()
    unexpected = files.keys() - allowed
    yanked = {name for name, file in files.items() if file["yanked"]}
    if missing or unexpected or yanked:
        raise SystemExit(
            f"Invalid Ferrite release: missing {missing}, unexpected {unexpected}, yanked {yanked}"
        )


def check_published():
    validate_files(_release_files(), PRIMARY)
    print("Pinned Linux and Windows Ferrite wheels are available on PyPI.")


def prepare_upload(directory):
    """Retain only missing wheels for this channel after checking existing files."""
    platforms = selected_platforms()
    expected = {wheel_name(platform) for platform in platforms}
    staged = {path.name: path for path in directory.glob("*.whl")}
    if staged.keys() != expected:
        raise SystemExit(f"Incorrect staged Ferrite wheel set: {staged.keys()}")
    files = _release_files()
    validate_files(files, PRIMARY if platforms == MACOS else ())
    existing = staged.keys() & files.keys()
    for name in existing:
        file = files[name]
        digest = hashlib.sha256(staged[name].read_bytes()).hexdigest()
        if file["digests"]["sha256"] != digest:
            raise SystemExit(
                f"Published Ferrite artifact is yanked or differs from the staged wheel: {name}"
            )
    for name in existing:
        staged[name].unlink()
    print(f"upload={str(bool(staged.keys() - files.keys())).lower()}")


def _bin_dir(path):
    return path / ("Scripts" if os.name == "nt" else "bin")


def _executable(directory, name):
    return directory / (name + ".exe" if os.name == "nt" else name)


def smoke(directory):
    from ferrite_bundle import bundle, predecessor

    (pyrite,) = directory.glob("pyrite_mc-*-py3-none-any.whl")
    (ferrite,) = directory.glob("pyrite_ferrite-*.whl")
    # pipx requires a trusted ancestor for metadata, which excludes a shared /tmp.
    with (
        tempfile.TemporaryDirectory(prefix="ferrite-smoke-") as temp,
        tempfile.TemporaryDirectory(prefix="ferrite-pipx-", dir=Path.home()) as tool_temp,
    ):
        work = Path(temp)
        work_env = os.environ.copy()
        for name in tuple(work_env):
            if name.startswith(("PYRITE_FERRITE_", "PYTHONPATH", "PYTHONHOME")):
                del work_env[name]
        work_env.update(
            PYTHONNOUSERSITE="1",
            PIP_ONLY_BINARY=":all:",
            PYRITE_MC_BACKEND="cpu",
            PYRITE_DATA_DIR=str(work / "data"),
            PYRITE_TEST_FERRITE_BIN_MEAN="1",
            PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
            PYTHONUTF8="1",
        )

        # Launch children outside the checkout with a fresh Python and wheel-only installs.
        def run(*args, env=work_env):
            result = subprocess.run(args, cwd=work, env=env, text=True, stdout=subprocess.PIPE)
            if result.returncode:
                print(result.stdout, file=sys.stderr)
                result.check_returncode()
            return result.stdout

        venv.create(work / "library", with_pip=True)
        bin_dir = _bin_dir(work / "library")
        python = _executable(bin_dir, "python")
        cli = _executable(bin_dir, "pyrite")

        def pip(*args):
            print(run(python, "-m", "pip", *args))

        pip("install", str(pyrite))
        run(
            python,
            "-c",
            "from importlib.util import find_spec; assert find_spec('_pyrite_ferrite') is None",
        )
        print(run(cli, "doctor"))
        constraints = work / "constraints.txt"
        constraints.write_text(f"pyrite-ferrite @ {ferrite.as_uri()}\n", encoding="utf-8")
        requirement = f"pyrite-mc[ferrite] @ {pyrite.as_uri()}"
        pip("install", "--upgrade", "--constraint", constraints, requirement, "pytest", "pipx")
        pip("check")
        report = run(cli, "doctor")
        print(report)
        assert "Philox (default prefer): eligible" in report
        assert "CXR near/far bin means (default prefer): eligible" in report
        disabled = run(
            cli,
            "doctor",
            env=work_env | {"PYRITE_FERRITE_RNG": "0", "PYRITE_FERRITE_BIN_MEAN": "0"},
        )
        assert "Philox (PYRITE_FERRITE_RNG='0'): disabled" in disabled
        assert "CXR near/far bin means (PYRITE_FERRITE_BIN_MEAN='0'): disabled" in disabled

        # The replay exercises real photon collision and relaxation tables.
        for dataset in ("epdl", "epdl-differential", "eadl"):
            print(run(cli, "tables", "fetch", dataset))

        # Reuse the kernel qualification tests in the installed environment without
        # loading the checkout's pytest configuration or importing its package.
        paths = (
            "tests/montecarlo/transport/test_ferrite_numpy_rng.py",
            "tests/montecarlo/spectrum/test_native_cxr_bin_mean_parity.py",
        )
        for path in paths:
            shutil.copy(ROOT / path, work)
        helpers = work / "tests/helpers"
        helpers.mkdir(parents=True)
        for package in (helpers, helpers.parent):
            (package / "__init__.py").touch()
        shutil.copy(ROOT / "tests/helpers/backend.py", helpers)

        def replay():
            output = run(
                python,
                "-m",
                "pytest",
                "-q",
                "test_ferrite_numpy_rng.py::test_philox_default_and_overrides",
                "test_ferrite_numpy_rng.py::test_flight_draws_continue_in_collision_order",
                "test_ferrite_numpy_rng.py::test_photon_queue_philox_parity",
                "test_native_cxr_bin_mean_parity.py",
            )
            print(output)
            assert "skipped" not in output

        replay()
        parallel_gather = """
import numpy as np
from pyrite._native_cpu import load_cxr_cpu

native = load_cxr_cpu()
grid = np.array([10.0, 20.0, 50.0])
x = np.linspace(10.0, 50.0, 4096)
rng = np.random.default_rng(1814)
args = (*native.line_bracket(x, grid),
        *(rng.normal(size=(3, grid.size)) for _ in range(4)),
        rng.normal(size=(9, grid.size)), np.zeros(x.size, dtype=np.int32))
for actual, expected in zip(native.line_gather_parallel(*args, threads=2),
                            native.line_gather(*args), strict=True):
    assert actual.tobytes() == expected.tobytes()
"""
        run(python, "-c", parallel_gather, env=work_env | {"PYRITE_FERRITE_CXR": "1"})

        tool_env = work_env | {
            "PIPX_HOME": str(Path(tool_temp) / "tools"),
            "TMPDIR": tool_temp,
            "TEMP": tool_temp,
            "TMP": tool_temp,
            "PIPX_DEFAULT_BACKEND": "pip",
            "PIPX_BIN_DIR": str(Path(tool_temp) / "commands"),
            "PIP_CONSTRAINT": str(constraints),
        }
        print(run(python, "-m", "pipx", "install", "--python", python, requirement, env=tool_env))
        isolated = run(
            _executable(Path(tool_env["PIPX_BIN_DIR"]), "pyrite"), "doctor", env=tool_env
        )
        print(isolated)
        assert "Philox (default prefer): eligible" in isolated
        assert "CXR near/far bin means (default prefer): eligible" in isolated

        # Stage both candidates without any standalone Ferrite wheel. Resolve
        # offline against the dependencies already installed for the extra.
        candidates = work / "candidates"
        candidates.mkdir()
        shutil.copy(pyrite, candidates)
        python_tag = sys.implementation.cache_tag.replace("cpython-", "cp")
        platform_wheel = bundle(pyrite, ferrite, candidates, python_tag)

        pip("uninstall", "-y", "pyrite-mc", "pyrite-ferrite")
        pip("install", "--no-index", "--find-links", candidates, "pyrite-mc")
        pip("check")
        bundled = run(cli, "doctor")
        print(bundled)
        assert "(bundled)" in bundled
        assert "Philox (default prefer): eligible" in bundled
        assert "CXR near/far bin means (default prefer): eligible" in bundled
        replay()
        # Upgrade a user with a stale extra through both distribution paths.
        old_main = predecessor(work, "pyrite-mc")
        old_native = predecessor(work, "pyrite-ferrite")
        pip("install", "--no-index", old_main, old_native)
        pip("install", "--no-index", "--upgrade", pyrite)
        fallback = run(cli, "doctor")
        assert "found 0" in fallback and "using NumPy/Numba" in fallback
        forced = subprocess.run(
            [cli, "doctor"],
            cwd=work,
            env=work_env | {"PYRITE_FERRITE_RNG": "1"},
            capture_output=True,
            text=True,
        )
        assert forced.returncode == 1 and "forced Ferrite route is unavailable" in forced.stderr
        pip("install", "--no-index", old_main)
        pip("install", "--no-index", "--upgrade", "--find-links", candidates, "pyrite-mc")
        assert "(bundled)" in run(cli, "doctor")
        pip("uninstall", "-y", "pyrite-ferrite")
        assert "Philox (default prefer): eligible" in run(cli, "doctor")
        pip("check")

        # The isolated install must not use the extra's constraint or environment.
        tool_env.pop("PIP_CONSTRAINT")
        tool_env["PIPX_HOME"] = str(Path(tool_temp) / "plain")
        tool_env["PIPX_BIN_DIR"] = str(Path(tool_temp) / "plain-bin")
        print(
            run(
                python,
                "-m",
                "pipx",
                "install",
                "--python",
                python,
                str(platform_wheel),
                env=tool_env,
            )
        )
        isolated = run(
            _executable(Path(tool_env["PIPX_BIN_DIR"]), "pyrite"), "doctor", env=tool_env
        )
        assert "(bundled)" in isolated and "Philox (default prefer): eligible" in isolated
        shutil.copy(platform_wheel, directory)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["wheel", directory, platform]:
            audit(Path(directory), platform)
        case ["targets"]:
            targets()
        case ["notices"]:
            write_notices()
        case ["prepare-upload", directory]:
            prepare_upload(Path(directory))
        case ["published"]:
            check_published()
        case ["smoke", directory]:
            smoke(Path(directory).resolve())
        case ["matrix", directory]:
            from ferrite_bundle import check_matrix

            check_matrix(Path(directory).resolve(), selected_platforms(), PLATFORMS)
        case _:
            raise SystemExit(
                "Usage: ferrite_release.py wheel DIRECTORY PLATFORM | targets | notices | published | prepare-upload DIRECTORY | smoke DIRECTORY | matrix DIRECTORY"
            )
