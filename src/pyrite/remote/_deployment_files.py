#!/usr/bin/env python3
"""Stdlib-only deployment verifier and remote staging operations."""

import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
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


def object_root(base):
    return base / "deployments" / ".objects"


def object_path(base, expected):
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError(f"invalid object checksum {expected!r}")
    return object_root(base) / expected


def store_seed(source, blob, expected):
    """Copy a mutable base file into a new immutable store inode."""
    blob.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=blob.parent, prefix=".seed-") as temporary:
        candidate = Path(temporary.name)
        shutil.copyfile(source, candidate)
        if not matches(candidate, expected):
            raise ValueError(f"checksum mismatch while seeding {source}")
        candidate.chmod(0o444)
        os.link(candidate, blob)


def probe(base, stage):
    incoming = read_manifest(stage)
    available = []
    for name, expected in incoming["data"].items():
        blob = object_path(base, expected)
        if not blob.exists():
            source = base / name
            if not matches(source, expected):
                continue
            store_seed(source, blob, expected)
        destination = stage / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.link(blob, destination)
        available.append(name)
    return {"available": available}


def store_uploaded_objects(base, stage):
    """Publish verified uploads, using the same inode in every deployment."""
    for name, expected in read_manifest(stage)["data"].items():
        path = stage / name
        blob = object_path(base, expected)
        blob.parent.mkdir(parents=True, exist_ok=True)
        if not blob.exists():
            path.chmod(0o444)
            os.link(path, blob)
        elif not path.samefile(blob):
            if not matches(blob, expected):
                raise ValueError(f"checksum mismatch for object {expected}")
            path.unlink()
            os.link(blob, path)


def collect(base, *, delete=False):
    """Collect store entries whose inode has no deployment or staging links."""
    root = object_root(base)
    if not root.is_dir():
        return []
    candidates = []
    for blob in sorted(root.iterdir()):
        if re.fullmatch(r"[0-9a-f]{64}", blob.name) is None:
            continue
        info = blob.lstat()
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            candidates.append({"sha256": blob.name, "bytes": info.st_size})
            if delete:
                blob.unlink()
    return candidates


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
    store_uploaded_objects(base, stage)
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
        elif action == "gc":
            print(json.dumps(collect(Path(base), delete=extra == ["delete"])))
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
