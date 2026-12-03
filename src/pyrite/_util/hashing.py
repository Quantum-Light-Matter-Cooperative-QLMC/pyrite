"""Streamed file digests and canonical-JSON identity digests."""

import hashlib
import json
import os
from collections.abc import Sequence
from typing import Any

_BLOCK_BYTES = 1 << 20


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Return the hex SHA-256 of a file's bytes, read in bounded blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(payload: Any, *, allow_nan: bool = False) -> bytes:
    """Compact, sorted-key, ASCII-escaped JSON bytes of ``payload``.

    These bytes are hashed into persisted identities: changing the separators,
    key order, or escaping here changes every digest built on them.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=allow_nan).encode()


def canonical_json_digest(payload: Any, *, allow_nan: bool = False) -> str:
    """Hex SHA-256 of :func:`canonical_json_bytes`."""
    return hashlib.sha256(canonical_json_bytes(payload, allow_nan=allow_nan)).hexdigest()


def file_stamp(stat: os.stat_result) -> tuple[int, ...]:
    """Identify a local file revision, including rewrites with restored mtime."""
    return (stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns, stat.st_ino, stat.st_dev)


def unchanged_while_reading(before: Sequence[int], after: Sequence[int]) -> bool:
    """Compare two :func:`file_stamp` values for an in-flight read guard.

    Ignores ``st_ctime_ns``: adding or removing a hard link to the inode, as
    pinned deployments do, bumps ctime without touching the bytes. So a
    same-size in-place rewrite with restored mtime passes this check; callers
    must also verify content, and cache keys keep using the full
    :func:`file_stamp`. An atomic replace shows as a new inode only when both
    stamps come from the path, not from one open descriptor.
    """
    return (*before[:2], *before[3:]) == (*after[:2], *after[3:])
