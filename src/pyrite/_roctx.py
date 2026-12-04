"""Lazy discovery of the ROCprofiler SDK marker API."""

import ctypes
import os
from pathlib import Path


def stubbed_components() -> tuple[str, ...]:
    """Legacy CuPy profiler components supplied by PyRITE's no-op shim."""
    state = os.environ.get("PYRITE_ROCM_SHIM_STATE", "").split()
    return tuple(name for name in ("roctx", "roctracer") if f"{name}-stub=1" in state)


def load_markers() -> tuple[ctypes.CDLL | None, str | None]:
    """Load SDK ROCTx, whose SONAME differs from the legacy stub."""
    name = "librocprofiler-sdk-roctx.so"
    root = Path(os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or "/opt/rocm")
    for path in (name, root / "lib" / name, root / "lib64" / name):
        try:
            library = ctypes.CDLL(str(path))
            library.roctxRangePushA.argtypes = (ctypes.c_char_p,)
            library.roctxRangePushA.restype = ctypes.c_int
            library.roctxRangePop.argtypes = ()
            library.roctxRangePop.restype = ctypes.c_int
        except (OSError, AttributeError):
            continue
        return library, None
    stubs = ", ".join(stubbed_components())
    suffix = f" (legacy no-op shim: {stubs})" if stubs else ""
    return None, f"{name} with range support is unavailable{suffix}"
