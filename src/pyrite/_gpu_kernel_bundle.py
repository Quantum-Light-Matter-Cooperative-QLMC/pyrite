"""Read-only distribution of precompiled CuPy CUDA and ROCm cache entries."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

BUNDLE_ENV = "PYRITE_GPU_KERNEL_BUNDLE"
ROCM_BUNDLE_ENV = "PYRITE_ROCM_KERNEL_BUNDLE"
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


def install_bundle(xp, props):
    """Attach the optional read-only bundle to the pinned CuPy cache backend."""
    directory = os.environ.get(BUNDLE_ENV)
    if not directory and xp.cuda.runtime.is_hip:
        directory = os.environ.get(ROCM_BUNDLE_ENV)
    if not directory or sys.platform != "linux":
        return
    runtime = xp.cuda.runtime
    try:
        identity = bundle_identity(xp, props)
        if identity is None:
            return
        path = Path(directory).absolute()
        manifest = json.loads((path / _MANIFEST).read_text())
        if manifest["identity"] != identity or not isinstance(manifest["entries"], dict):
            return
    except (OSError, ValueError, TypeError, KeyError, runtime.CUDARuntimeError):
        return
    compiler = xp.cuda.compiler
    native = compiler._kernel_cache_backend
    if not isinstance(native, BundledKernelCache):
        compiler._set_kernel_cache_backend(BundledKernelCache(native, path, manifest["entries"]))
