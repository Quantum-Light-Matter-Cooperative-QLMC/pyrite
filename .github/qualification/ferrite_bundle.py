"""Build qualification-only platform wheels without changing the universal release."""

import base64
import csv
import hashlib
import io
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


def check_universal_fallback(pip, candidates, work, python_tag):
    """Exercise pip's foreign target selection without executing foreign binaries."""
    for selector, target in (
        ("--platform", "musllinux_1_2_x86_64"),
        ("--platform", "manylinux_2_17_x86_64"),
        ("--platform", "win_arm64"),
        ("--abi", python_tag + "t"),
    ):
        destination = work / target
        pip(
            "install",
            "--no-index",
            "--no-deps",
            "--only-binary=:all:",
            "--find-links",
            candidates,
            selector,
            target,
            "--target",
            destination,
            "pyrite-mc",
        )
        assert (destination / "pyrite/__init__.py").is_file()
        assert not (destination / "pyrite/_pyrite_ferrite").exists()
