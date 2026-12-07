"""Read-only distribution of precompiled CuPy CUDA and ROCm cache entries."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from ._util.hashing import canonical_json_digest

BUNDLE_ENV = "PYRITE_GPU_KERNEL_BUNDLE"
ROCM_BUNDLE_ENV = "PYRITE_ROCM_KERNEL_BUNDLE"
PACK_PREFIX_ENV = "PYRITE_PACK_PREFIX"
_REPORT_ENV = "PYRITE_GPU_KERNEL_BUNDLE_REPORT"
_MANIFEST = "manifest.json"
_CACHE_ENTRY = re.compile(r"[0-9a-f]{40}\.(?:hsaco|cubin|ltoir)")
_CUPY_VERSION = "14.2.0"


def bundle_identity(xp, props):
    """Return the exact backend stack used to produce or consume native entries."""
    runtime = xp.cuda.runtime
    if xp.__version__ != _CUPY_VERSION:
        return None
    identity = {"schema": 1, "cupy": xp.__version__}
    if runtime.is_hip:
        arch = props.get("gcnArchName")
        if isinstance(arch, bytes):
            arch = arch.decode("ascii")
        version = runtime.runtimeGetVersion()
        if arch != "gfx1151" or version != 71460850:
            return None
        return {**identity, "arch": arch, "hip_runtime": version}
    try:
        nvrtc = list(xp.cuda.nvrtc.getVersion())
    except Exception:  # noqa: BLE001 - a missing NVRTC library must leave native routing in place
        return None
    arch = f"sm_{props['major']}{props['minor']}"
    return {
        **identity,
        "arch": arch,
        "cuda_runtime": runtime.runtimeGetVersion(),
        "cuda_driver": runtime.driverGetVersion(),
        "nvrtc": nvrtc,
    }


def read_entry(directory, name, expected=None):
    """Validate a CuPy cache entry and, when supplied, its bundle digest."""
    if _CACHE_ENTRY.fullmatch(name) is None:
        return None
    try:
        contents = (directory / name).read_bytes()
    except OSError:
        return None
    payload = contents[40:]
    # CUDA also caches PTX, LTO IR and metadata-wrapped CUBINs.
    if not payload or (name.endswith(".hsaco") and not payload.startswith(b"\x7fELF")):
        return None
    if hashlib.sha1(payload, usedforsecurity=False).hexdigest().encode() != contents[:40]:
        return None
    if expected is not None and hashlib.sha256(contents).hexdigest() != expected:
        return None
    return contents


class BundledKernelCache:
    """Read verified bundle entries after ordinary hits, and write ordinary misses."""

    def __init__(self, native, directory, digests):
        self.native = native
        self.directory = directory
        self.digests = digests

    def load(self, name):
        payload = self.native.load(name)
        if payload is not None:
            return payload
        expected = self.digests.get(name)
        if isinstance(expected, str):
            contents = read_entry(self.directory, name, expected)
            if contents is not None:
                return contents[40:]
        return None

    def save(self, name, binary, source):
        self.native.save(name, binary, source)


def managed_bundle_path(identity):
    """Location within the queued job's code- and lock-addressed project prefix."""
    prefix = os.environ.get(PACK_PREFIX_ENV)
    if prefix:
        root = Path(prefix).resolve()
        if (root / "env").resolve() == Path(sys.prefix).resolve():
            key = {
                "stack": identity,
                # CuPy's native keys may carry absolute compiler include paths.
                "dependency_prefix": str(Path(sys.base_prefix).resolve()),
            }
            return root / "gpu-kernel-bundles" / canonical_json_digest(key)
    return None


def _report(message):
    path = os.environ.get(_REPORT_ENV)
    if not path:
        return
    # Multiple distributed workers can reach CuPy initialization together.
    # Only the first worker creates the status file and writes the job log.
    status = Path(path)
    try:
        with status.open("x", encoding="utf-8") as stream:
            stream.write(message + "\n")
        with status.with_name("log").open("a", encoding="utf-8") as stream:
            stream.write(f"GPU kernel bundle: {message}\n")
    except OSError:
        pass  # Reporting must not interfere with GPU selection or fallback.


def _install(xp, props, directory):
    runtime = xp.cuda.runtime
    try:
        identity = bundle_identity(xp, props)
        if identity is None:
            return "stack outside bundle support"
        path = Path(directory).absolute() if directory else managed_bundle_path(identity)
        if path is None:
            return "no managed GPU pack"
        manifest = json.loads((path / _MANIFEST).read_text())
        if manifest["identity"] != identity or not isinstance(manifest["entries"], dict):
            return "incompatible bundle manifest"
    except FileNotFoundError:
        return "no bundle for this stack and pack"
    except (OSError, ValueError, TypeError, KeyError, runtime.CUDARuntimeError):
        return "bundle manifest or stack could not be read"

    compiler = xp.cuda.compiler
    native = compiler._kernel_cache_backend
    if not isinstance(native, BundledKernelCache):
        compiler._set_kernel_cache_backend(BundledKernelCache(native, path, manifest["entries"]))
    return f"using {path}"


def install_bundle(xp, props):
    """Use an explicit bundle or discover one from the managed GPU pack."""
    directory = os.environ.get(BUNDLE_ENV)
    if not directory and xp.cuda.runtime.is_hip:
        directory = os.environ.get(ROCM_BUNDLE_ENV)
    if directory == "off":
        _report("disabled explicitly")
    elif sys.platform == "linux" and (directory or os.environ.get(PACK_PREFIX_ENV)):
        _report(_install(xp, props, directory))
