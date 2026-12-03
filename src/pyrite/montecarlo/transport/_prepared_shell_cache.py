"""Node-local cache of stopping-closed shell transport tables.

Source data remain authoritative. Use trusted local POSIX storage for process
sharing. Workers assume their inputs are immutable for their lifetime. Restart
workers after editing catalog or scientific data.
"""

import hashlib
import json
import logging
import os
import platform
import sys
import tempfile
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from functools import cache
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np

from ..._util.env import env_value
from ..._util.hashing import file_sha256, file_stamp, unchanged_while_reading
from ..._util.io import atomic_write_json
from ...datasets import PDATCONF_SHA256
from ...paths import cache_dir
from ...xsgen.sbethe.catalog import resolve_catalog_table
from ...xsgen.store import TableCorruptError
from ..eedl_ionization import EEDL_SHA256, eedl_path
from ..shell_configuration import _default_path
from .shell_rates import _catalog_inputs, catalog_shell_oscillators

if TYPE_CHECKING:
    from .shell_transport import ShellInelasticTables

_LOG = logging.getLogger(__name__)
_FIELDS = (
    "n_grid",
    "log_energy_keV",
    "hard_rate_per_ang",
    "soft_straggling_keV2_per_ang",
    "n_channels",
    "channel_rate_per_ang",
    "channel_ionization_eV",
    "channel_resonance_eV",
    "channel_branch",
    "channel_code",
)


@contextmanager
def _timed(phase: str, material: str = ""):
    if env_value("PYRITE_MC_TIMING", "") in ("", "0"):
        yield
        return
    start = perf_counter()
    try:
        yield
    finally:
        print(
            f"[pyrite-timing] shell-cache pid={os.getpid()} phase={phase}"
            f" material={material or '-'} seconds={perf_counter() - start:.6f}",
            file=sys.stderr,
        )


def _source_index(path: Path) -> dict:
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return index if isinstance(index, dict) else {}


def _source_hash(path: Path, stamp: list[int], previous: object) -> str:
    if isinstance(previous, list) and len(previous) == 2 and previous[0] == stamp:
        digest = previous[1]
        if isinstance(digest, str) and len(digest) == 64:
            try:
                if len(bytes.fromhex(digest)) == 32:
                    return digest
            except ValueError:
                pass
    digest = file_sha256(path)
    after = list(file_stamp(path.stat()))
    # No pinned digest to check against: confirm a ctime-only change by rehashing.
    if after != stamp and (
        not unchanged_while_reading(stamp, after) or file_sha256(path) != digest
    ):
        raise ValueError(f"implementation source changed while hashing: {path}")
    return digest


def _implementation_source_digest(package: Path, index_path: Path) -> str:
    previous = _source_index(index_path)
    current = {}
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        name = str(path.relative_to(package))
        stamp = list(file_stamp(path.stat()))
        source_digest = _source_hash(path, stamp, previous.get(name))
        current[name] = [stamp, source_digest]
        digest.update(name.encode())
        digest.update(bytes.fromhex(source_digest))
    if current != previous:
        try:
            atomic_write_json(index_path, current)
        except OSError as exc:
            _LOG.debug("Could not save shell implementation index %s: %s", index_path, exc)
    return digest.hexdigest()


@cache
def _implementation(root: Path) -> dict:
    # Keep the conservative transitive fingerprint. A trusted node-local index
    # lets fresh workers reuse hashes of files whose revisions still match.
    package = Path(__file__).resolve().parents[2]
    index_key = hashlib.sha256(os.fsencode(package)).hexdigest()
    source_digest = _implementation_source_digest(
        package, root / f"implementation-{index_key}.json"
    )
    return {
        "source_sha256": source_digest,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": version("scipy"),
        "endf_parserpy": version("endf-parserpy"),
        "node": platform.node(),
        "machine": platform.machine(),
        "libc": list(platform.libc_ver()),
        "byteorder": sys.byteorder,
        "numpy_cpu_disable": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
    }


@cache
def _checked_hash(path: Path, stamp: tuple, expected: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"scientific source checksum mismatch: {path}")
    if not unchanged_while_reading(stamp, file_stamp(path.stat())):
        raise ValueError(f"scientific source changed while hashing: {path}")
    return actual


def _verified(path: Path, expected: str) -> str:
    path = path.resolve()
    return _checked_hash(path, file_stamp(path.stat()), expected)


def _identity(request: tuple, root: Path) -> dict:
    keys, cutoff, lo, hi, projectile, stopping_digest = request
    sources = {}
    for key in dict.fromkeys(keys):
        with _timed("sbethe_resolve", key):
            table = resolve_catalog_table(key, projectile=projectile)
        with _timed("sbethe_payload", key):
            payload_digest = table._verified_arrays_digest()
        with _timed("catalog_oscillators", key):
            oscillators = asdict(catalog_shell_oscillators(key))
        with _timed("catalog_material", key):
            material = asdict(_catalog_inputs(key))
        sources[key] = {
            "manifest": table.digest,
            "arrays": payload_digest,
            "oscillators": oscillators,
            "material": material,
        }
    with _timed("implementation"):
        implementation = _implementation(root)
    with _timed("atomic_shells"):
        atomic_shells = _verified(_default_path(), PDATCONF_SHA256)
    result = {
        "schema": 1,
        "implementation": implementation,
        "materials": list(keys),
        "cutoff_eV": cutoff,
        "range_keV": [lo, hi],
        "projectile": projectile,
        "stopping_digest": stopping_digest.hex(),
        "sources": sources,
        "atomic_shells": atomic_shells,
    }
    if projectile == "electron":
        with _timed("eedl_verify"):
            eedl_path()
            result["eedl"] = EEDL_SHA256
    # Normalize tuples and other JSON-compatible containers for exact matching.
    with _timed("identity_normalize"):
        return json.loads(json.dumps(result, sort_keys=True, allow_nan=False))


def _entry_key(identity: dict) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _encode(table: "ShellInelasticTables") -> tuple[dict, dict[str, np.ndarray]]:
    arrays = {name: np.asarray(getattr(table, name)) for name in _FIELDS}
    for i, (energy, stopping) in enumerate(table.soft_stopping_tables):
        arrays[f"energy_{i}"] = energy
        arrays[f"stopping_{i}"] = stopping
    if any(a.dtype.hasobject or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("invalid prepared shell array")
    metadata = {
        "cutoff_eV": table.cutoff_eV,
        "materials": list(table.materials),
        "projectile": table.projectile,
        "channels": [[asdict(ch) for ch in layer] for layer in table.channels],
    }
    return metadata, arrays


def _decode(metadata: dict, arrays: dict[str, np.ndarray]) -> "ShellInelasticTables":
    from .shell_transport import HardChannel, ShellInelasticTables

    materials = tuple(metadata["materials"])
    soft = tuple((arrays[f"energy_{i}"], arrays[f"stopping_{i}"]) for i in range(len(materials)))
    channels = tuple(tuple(HardChannel(**ch) for ch in layer) for layer in metadata["channels"])
    expected = set(_FIELDS) | {
        f"{prefix}_{i}" for i in range(len(materials)) for prefix in ("energy", "stopping")
    }
    if set(arrays) != expected or len(channels) != len(materials):
        raise ValueError("prepared shell fields mismatch")
    # Preserve writable array types as in the original builder. Numba may
    # otherwise create new readonly-array specializations.
    return ShellInelasticTables(
        cutoff_eV=metadata["cutoff_eV"],
        materials=materials,
        soft_stopping_tables=soft,
        channels=channels,
        projectile=metadata["projectile"],
        **{name: arrays[name] for name in _FIELDS},
    )


def _read(entry: Path, identity: dict) -> "ShellInelasticTables":
    record = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
    payload = entry / "table.npz"
    if record["identity"] != identity or record["sha256"] != file_sha256(payload):
        raise ValueError("prepared shell cache identity/checksum mismatch")
    with np.load(payload, allow_pickle=False) as loaded:
        # Include metadata in the checksummed payload, not just the sidecar.
        metadata = json.loads(loaded["metadata"].tobytes().decode())
        arrays = {name: loaded[name] for name in loaded.files if name != "metadata"}
    if (
        metadata["materials"] != identity["materials"]
        or metadata["cutoff_eV"] != identity["cutoff_eV"]
        or metadata["projectile"] != identity["projectile"]
    ):
        raise ValueError("prepared shell metadata mismatch")
    return _decode(metadata, arrays)


def _publish(entry: Path, identity: dict, table: "ShellInelasticTables") -> None:
    metadata, arrays = _encode(table)
    with tempfile.TemporaryDirectory(prefix=".stage-", dir=entry.parent) as temp:
        stage = Path(temp) / "entry"
        stage.mkdir()
        payload = stage / "table.npz"
        payload_arrays = {
            "metadata": np.frombuffer(
                json.dumps(metadata, allow_nan=False).encode(), dtype=np.uint8
            ),
            **arrays,
        }
        with ZipFile(payload, "w") as archive:
            for name, array in payload_arrays.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as stream:
                    np.save(stream, array, allow_pickle=False)
        (stage / "manifest.json").write_text(
            json.dumps({"identity": identity, "sha256": file_sha256(payload)}, sort_keys=True),
            encoding="utf-8",
        )
        stage.rename(entry)


def _root(value: str) -> Path:
    return (
        cache_dir() / "prepared-tables" / "shell"
        if value == "managed"
        else Path(value).expanduser()
    )


def _locked(entry: Path, identity: dict, request: tuple, build):
    if entry.exists():
        try:
            with _timed("read"):
                return _read(entry, identity)
        except (OSError, ValueError, KeyError, TypeError, EOFError) as exc:
            _LOG.warning("Ignoring invalid prepared shell entry %s: %s", entry, exc)
            return build()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = build()
    for warning in caught:
        warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)
    if caught:
        return table
    try:
        if _identity(request, entry.parent) != identity:
            raise ValueError("scientific inputs changed during preparation")
        with _timed("publish"):
            _publish(entry, identity, table)
    except (OSError, ValueError, KeyError, TypeError, EOFError, TableCorruptError) as exc:
        _LOG.warning("Could not publish prepared shell cache %s: %s", entry, exc)
    return table


def prepare_cached(value: str, request: tuple, build):
    """Read a verified entry, or serialize one builder per identity."""
    if os.name != "posix":
        return build()
    import fcntl

    try:
        root = _root(value).resolve()
        root.mkdir(parents=True, exist_ok=True)
        with _timed("identity"):
            identity = _identity(request, root)
        with _timed("identity_key"):
            entry = root / _entry_key(identity)
        lock = (root / f"{entry.name}.lock").open("a+b")
    except (OSError, ValueError, KeyError, TypeError, TableCorruptError) as exc:
        _LOG.warning("Prepared shell cache unavailable: %s", exc)
        return build()
    with lock:
        try:
            with _timed("lock"):
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        except OSError as exc:
            _LOG.warning("Could not lock prepared shell cache: %s", exc)
            return build()
        return _locked(entry, identity, request, build)
