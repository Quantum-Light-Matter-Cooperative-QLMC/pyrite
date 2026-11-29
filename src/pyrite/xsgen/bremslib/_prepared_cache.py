"""Immutable, process-shared prepared BremsLib table cache.

Uses managed storage by default. PYRITE_PREPARED_BREMSLIB_CACHE accepts a
trusted local directory or an empty value to disable persistent caching.
The raw store remains authoritative. No pickle is loaded.
"""

import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
import warnings
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..._bremslib_electron import ELECTRON_ELECTRON_DATA
from ..._bremslib_table import BREMSSTRAHLUNG_BREMSLIB_MODEL, BremsLibBremsstrahlungTable

_SCHEMA = 1
_FIELDS = (
    "incident_energy_keV",
    "nominal_reduced_energy",
    "top_reduced_energy",
    "scaled_sdcs_mb",
    "theta_rad",
    "scaled_ddcs_mb_sr",
)
_LOG = logging.getLogger(__name__)


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(key: str, digest: str, source: Path, z: int) -> dict:
    package = Path(__file__).resolve().parents[2]
    code = {
        name: _sha(package / name)
        for name in (
            "_bremslib_table.py",
            "_bremslib_electron.py",
            "_bremslib_extension.py",
            "_bremslib_reduced_energy.py",
        )
    }
    return {
        "schema": _SCHEMA,
        "key": key,
        "digest": digest,
        "atomic_number": z,
        "raw_sha256": _sha(source),
        "model": BREMSSTRAHLUNG_BREMSLIB_MODEL,
        "code": code,
        "electron_electron_data": _sha(ELECTRON_ELECTRON_DATA),
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "byteorder": sys.byteorder,
    }


def _entry_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _read(entry: Path, identity: dict) -> BremsLibBremsstrahlungTable:
    manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    if manifest["identity"] != identity or set(manifest["arrays"]) != set(_FIELDS):
        raise ValueError("prepared cache identity or fields mismatch")
    arrays = {}
    for name in _FIELDS:
        path = entry / f"{name}.npy"
        record = manifest["arrays"][name]
        if _sha(path) != record["sha256"]:
            raise ValueError(f"prepared cache checksum mismatch: {name}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.dtype.str != record["dtype"] or list(array.shape) != record["shape"]:
            raise ValueError(f"prepared cache array metadata mismatch: {name}")
        arrays[name] = array
    return BremsLibBremsstrahlungTable(
        atomic_number=identity["atomic_number"],
        key=identity["key"],
        digest=identity["digest"],
        **arrays,
    )


def _publish(entry: Path, identity: dict, table: BremsLibBremsstrahlungTable) -> None:
    # All payloads and the manifest are written before the directory is visible.
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=entry.parent) as temp:
        stage = Path(temp) / "entry"
        stage.mkdir()
        records = {}
        for name in _FIELDS:
            array = np.asarray(getattr(table, name))
            if array.dtype.hasobject or not np.isfinite(array).all():
                raise ValueError(f"cannot persist non-finite or object array: {name}")
            path = stage / f"{name}.npy"
            np.save(path, array, allow_pickle=False)
            records[name] = {
                "sha256": _sha(path),
                "dtype": array.dtype.str,
                "shape": list(array.shape),
            }
        (stage / "manifest.json").write_text(
            json.dumps({"identity": identity, "arrays": records}, sort_keys=True),
            encoding="utf-8",
        )
        stage.rename(entry)


def _build_with_diagnostics(
    build: Callable[[], BremsLibBremsstrahlungTable],
) -> tuple[BremsLibBremsstrahlungTable, bool]:
    # The pilot is for separate worker processes, not concurrent threads.
    # Never persist a warning-bearing build: subsequent hits must not bypass
    # physical fallback diagnostics or a stricter warning policy.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = build()
    for warning in caught:
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    return table, not caught


def _locked_prepare(
    entry: Path,
    identity: dict,
    source: Path,
    build: Callable[[], BremsLibBremsstrahlungTable],
) -> BremsLibBremsstrahlungTable:
    if entry.exists():
        try:
            return _read(entry, identity)
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            # Do not delete an entry another process may have mapped.
            _LOG.warning("Ignoring invalid prepared BremsLib cache %s: %s", entry, exc)
            return build()
    table, cacheable = _build_with_diagnostics(build)
    if not cacheable:
        return table
    try:
        if _sha(source) != identity["raw_sha256"]:
            raise ValueError("raw source changed during preparation")
        _publish(entry, identity, table)
        return _read(entry, identity)
    except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
        _LOG.warning("Could not publish prepared BremsLib cache %s: %s", entry, exc)
        return table


def prepare_cached(
    root: Path,
    key: str,
    digest: str,
    source: Path,
    z: int,
    build: Callable[[], BremsLibBremsstrahlungTable],
) -> BremsLibBremsstrahlungTable:
    """Reuse a verified read-only mmap table; otherwise use the original builder.

    POSIX advisory locks serialize first construction. The cache is optional;
    failures to access it do not mask errors from the scientific builder.
    """
    if os.name != "posix":
        return build()
    import fcntl

    try:
        identity = _identity(key, digest, source, z)
        root.mkdir(parents=True, exist_ok=True)
        entry = root / _entry_key(identity)
        lock = (root / f"{entry.name}.lock").open("a+b")
    except OSError as exc:
        _LOG.warning("Prepared BremsLib cache unavailable: %s", exc)
        return build()
    with lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        except OSError as exc:
            _LOG.warning("Could not lock prepared BremsLib cache: %s", exc)
            return build()
        return _locked_prepare(entry, identity, source, build)
