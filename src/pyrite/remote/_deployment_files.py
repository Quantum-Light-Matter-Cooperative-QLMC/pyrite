#!/usr/bin/env python3
"""Stdlib-only deployment verifier and remote staging operations."""

import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

MANIFEST = ".pyrite-deployment.json"


def read_manifest(root):
    return json.loads((root / MANIFEST).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def inventory_digest(inventory):
    result = hashlib.sha256()
    for name, expected in sorted(inventory.items()):
        result.update(f"{name}\0{expected}\0".encode())
    return result.hexdigest()


def matches(path, expected):
    return path.is_file() and digest(path) == expected


def verify(root, revision, *, full=False):
    manifest = read_manifest(root)
    stamp = dict(
        line.split(": ", 1)
        for line in (root / ".pyrite-sync").read_text(encoding="utf-8").splitlines()
    )
    if (
        revision not in (manifest["revision"], manifest["revision"][:12])
        or stamp.get("code_revision") != manifest["revision"]
        or stamp.get("code_dirty") != "False"
        or stamp.get("code_digest") != manifest["code_digest"]
        or inventory_digest(manifest["code"]) != manifest["code_digest"]
        or stamp.get("code_tables_digest") != inventory_digest(manifest["data"])
    ):
        raise ValueError(f"revision or code stamp mismatch for {revision}")
    packaged = {
        name: expected
        for name, expected in manifest["code"].items()
        if name.startswith("src/pyrite/data/xsgen/") or name == "pixi.lock"
    }
    code = manifest["code"] if full else packaged
    groups = (manifest["data"], code, {"preflight": manifest["preflight"]})
    for group in groups:
        for name, expected in group.items():
            path = root / name
            if not path.is_file():
                raise ValueError(f"missing {name}")
            if not matches(path, expected):
                raise ValueError(f"checksum mismatch for {name}")


def existing(base, revision, expected):
    target = base / "deployments" / revision[:12]
    if not target.exists():
        return {"intact": False}
    if not matches(target / MANIFEST, expected):
        raise ValueError(f"deployment {target} already exists with a different manifest")
    verify(target, revision, full=True)
    return {"intact": True}


def probe(base, stage):
    incoming = read_manifest(stage)
    available = []
    for name, expected in incoming["data"].items():
        source = base / name
        if matches(source, expected):
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            available.append(name)
    return {"available": available}


def publish(base, stage, revision, archive):
    with tarfile.open(archive, "r:gz") as payload:
        for member in payload:
            relative = Path(member.name)
            if not member.isfile() or relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"invalid deployment archive member {member.name}")
            destination = stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = payload.extractfile(member)
            if source is None:
                raise ValueError(f"could not read archive member {member.name}")
            with source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
            destination.chmod(member.mode & 0o777)
    verify(stage, revision, full=True)
    target = base / "deployments" / revision[:12]
    if target.exists():
        raise ValueError(f"deployment {target} already exists")
    stage.rename(target)


def main():
    if len(sys.argv) > 1:
        action, base, stage, revision, *extra = sys.argv[1:]
        if action == "existing":
            print(json.dumps(existing(Path(base), revision, extra[0])))
        elif action == "probe":
            print(json.dumps(probe(Path(base), Path(stage))))
        elif action == "publish":
            publish(Path(base), Path(stage), revision, Path(extra[0]))
        else:
            raise ValueError(f"unknown deployment operation {action}")
        return
    root = Path(__file__).resolve().parent
    verify(root, os.environ.get("CODE_SHA", root.name))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, tarfile.TarError) as error:
        sys.exit(
            f"deployment preflight failed: {error}\n"
            "Fix: run pyrite remote sync --pin from the clean revision. "
            "If that path is damaged, move it aside after all jobs using it have finished."
        )
