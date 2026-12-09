"""Opt-in binary loading for the gfx1151 reciprocal FP64 BremsLib variant."""

import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

from ..._util.hashing import file_sha256

ARTIFACT_ENV = "PYRITE_BREM_ROCM_AOT"
TARGET = "gfx1151"
ROCM_VERSION = "7.14.1"
VARIANT_FLAGS = ("-DPYRITE_RECIPROCAL",)
SINGLE_LAYER_FLAG = "-DPYRITE_ESCAPE_SINGLE"
_VARIANT_FOLDERS = {VARIANT_FLAGS: "", (*VARIANT_FLAGS, SINGLE_LAYER_FLAG): "single"}
MATH_FLAGS = ("-fcuda-flush-denormals-to-zero",)
SCORING_KERNELS = ("fp64_band", "fp64_share_pair", "fp64_spectrum")
ENTRY_POINTS = (*SCORING_KERNELS, "gather_share_pair", "ordered_partials", "row_invariants")
BINARY_NAME = "bremslib-fp64.hsaco"
MANIFEST_NAME = "manifest.json"


def artifact_variants():
    """Relative directories and flags for each precompiled escape geometry."""
    return tuple((folder, flags) for flags, folder in _VARIANT_FOLDERS.items())


def _scoring_kernels(flags):
    return ("fp64_band", "fp64_spectrum") if SINGLE_LAYER_FLAG in flags else SCORING_KERNELS


def artifact_identity(source, arch, runtime_version, cupy_version, flags=VARIANT_FLAGS):
    """Compatibility fields shared by the artifact builder and loader."""
    return {
        "schema": 1,
        "rocm": ROCM_VERSION,
        "arch": arch,
        "hip_runtime": runtime_version,
        "cupy": cupy_version,
        "precision": "fp64",
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "entry_points": list(ENTRY_POINTS),
        "covered_entry_points": list(_scoring_kernels(flags)),
        "variant_flags": list(flags),
        "math_flags": list(MATH_FLAGS),
    }


def device_arch(runtime, device):
    """Return the complete architecture reported by the active HIP runtime."""
    arch = runtime.getDeviceProperties(device)["gcnArchName"]
    return arch.decode() if isinstance(arch, bytes) else arch


@lru_cache(maxsize=16)
def _load_kernels(xp, directory, device, source, flags):
    runtime = xp.cuda.runtime
    binary = directory / BINARY_NAME
    try:
        arch = device_arch(runtime, device)
        if arch.split(":", 1)[0] != TARGET:
            return {}
        manifest = json.loads((directory / MANIFEST_NAME).read_text())
        expected = artifact_identity(
            source, arch, runtime.runtimeGetVersion(), xp.__version__, flags
        )
        if any(manifest[key] != value for key, value in expected.items()):
            return {}
        if file_sha256(binary) != manifest["binary_sha256"]:
            return {}
        module = xp.RawModule(path=str(binary))
        return {name: module.get_function(name) for name in _scoring_kernels(flags)}
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        xp.cuda.driver.CUDADriverError,
        runtime.CUDARuntimeError,
    ):
        return {}


def precompiled_kernel(xp, directory, source, name, flags):
    """Resolve a covered kernel on the current device, or defer to JIT."""
    folder = _VARIANT_FOLDERS.get(flags)
    if (
        sys.platform != "linux"
        or folder is None
        or name not in _scoring_kernels(flags)
        or not xp.cuda.runtime.is_hip
    ):
        return None
    runtime = xp.cuda.runtime
    try:
        device = runtime.getDevice()
        path = Path(directory).absolute() / folder
    except (OSError, runtime.CUDARuntimeError):
        return None
    return _load_kernels(xp, path, device, source, flags).get(name)
