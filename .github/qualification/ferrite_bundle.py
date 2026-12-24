"""Build qualification-only platform wheels without changing the universal release."""

import base64
import csv
import hashlib
import io
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def bundle(pyrite, ferrite, destination, python_tag):
    """Keep identical dependencies across wheels and give each file a single owner."""
    if python_tag not in {"cp313", "cp314"}:
        raise ValueError(python_tag)
    platform = ferrite.stem.split("-")[-1]
    tag = f"{python_tag}-{python_tag}-{platform}"
    prefix = pyrite.name.removesuffix("-py3-none-any.whl")
    info = f"{prefix}.dist-info"
    output = destination / f"{prefix}-{tag}.whl"
    record = io.StringIO()
    rows = csv.writer(record)

    with (
        ZipFile(pyrite) as main,
        ZipFile(ferrite) as native,
        ZipFile(output, "w", ZIP_DEFLATED) as archive,
    ):

        def write(name, data):
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            rows.writerow((name, "sha256=" + digest.decode(), len(data)))
            archive.writestr(name, data)

        for name in main.namelist():
            if name == f"{info}/RECORD":
                continue
            data = main.read(name)
            if name == f"{info}/WHEEL":
                data = data.replace(b"Root-Is-Purelib: true", b"Root-Is-Purelib: false")
                data = data.replace(b"Tag: py3-none-any", f"Tag: {tag}".encode())
                assert f"Tag: {tag}".encode() in data and b"Purelib: false" in data
            write(name, data)

        version = ferrite.name.split("-")[1]
        write("pyrite/_pyrite_ferrite/VERSION", version.encode())
        for name in native.namelist():
            if name.startswith("_pyrite_ferrite/"):
                write("pyrite/" + name, native.read(name))
            elif ".dist-info/licenses/" in name or ".dist-info/sboms/" in name:
                write(info + "/" + name.split(".dist-info/")[1], native.read(name))
        rows.writerow((f"{info}/RECORD", "", ""))
        archive.writestr(f"{info}/RECORD", record.getvalue())
    return output


def predecessor(directory, name):
    """Minimal old installations for offline resolver and ABI upgrade checks."""
    prefix = name.replace("-", "_") + "-0.0.1"
    path = directory / f"{prefix}-py3-none-any.whl"
    info = prefix + ".dist-info"
    with ZipFile(path, "w") as archive:
        archive.writestr(
            info + "/METADATA", f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.0.1\n"
        )
        archive.writestr(
            info + "/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
        )
        if name == "pyrite-ferrite":
            archive.writestr("_pyrite_ferrite.py", "def abi_version(): return 0\n")
        record = info + "/RECORD"
        archive.writestr(record, "".join(f"{entry},,\n" for entry in [*archive.namelist(), record]))
    return path


def check_matrix(directory, platforms, all_platforms):
    """Check offline pip selection against the complete staged release."""
    (universal,) = directory.glob("pyrite_mc-*-py3-none-any.whl")
    prefix = universal.name.removesuffix("-py3-none-any.whl")
    targets = {}
    for version in ("313", "314"):
        abi = f"cp{version}"
        for platform in all_platforms:
            targets[version, abi, platform] = (
                f"{prefix}-{abi}-{abi}-{platform}.whl" if platform in platforms else universal.name
            )
            targets[version, abi + "t", platform] = universal.name
        for platform in (
            "musllinux_1_2_x86_64",
            "manylinux_2_17_x86_64",
            "win_arm64",
            "macosx_11_0_x86_64",
        ):
            targets[version, abi, platform] = universal.name

    staged = {path.name for path in directory.glob("*.whl")}
    expected = set(targets.values())
    if staged != expected:
        raise SystemExit(f"Missing wheels {expected - staged}, unexpected {staged - expected}")
    for name in sorted(staged):
        print(hashlib.sha256((directory / name).read_bytes()).hexdigest(), name, flush=True)

    for (version, abi, platform), expected_name in targets.items():
        with tempfile.TemporaryDirectory() as destination:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "--isolated",
                    "install",
                    "--quiet",
                    "--no-index",
                    "--no-deps",
                    "--only-binary=:all:",
                    "--find-links",
                    directory,
                    "--implementation",
                    "cp",
                    "--python-version",
                    version,
                    "--platform",
                    platform,
                    "--abi",
                    abi,
                    "--target",
                    destination,
                    "pyrite-mc",
                ],
                check=True,
            )
            root = Path(destination)
            metadata = (root / f"{prefix}.dist-info/WHEEL").read_text(encoding="utf-8")
            tag = expected_name.removeprefix(prefix + "-").removesuffix(".whl")
            print(abi, platform, tag, flush=True)
            assert f"Tag: {tag}" in metadata.splitlines(), metadata
            assert (root / "pyrite/__init__.py").is_file()
            assert (root / "pyrite/_pyrite_ferrite").exists() == (expected_name != universal.name)
