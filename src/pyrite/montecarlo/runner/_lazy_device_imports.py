"""Isolate deferred device imports from GPU pipeline callers."""

import importlib.util
import sys
import warnings
from threading import Thread

# CuPy registers these with importlib.util.LazyLoader at import time.
_LAZY_DEVICE_MODULES = ("cupyx",)


def _is_lazy(module: object) -> bool:
    return isinstance(module, getattr(importlib.util, "_LazyModule", ()))


def _complete_lazy_device_imports(*, strict: bool = True) -> None:
    """Finish lazy device imports without retaining caller frames.

    The first attribute access on CuPy's lazy ``cupyx`` imports optional
    dependencies (``cupyx.optimizing`` -> Optuna), and Optuna's ``try_import``
    keeps a failed import's exception at module scope for the process
    lifetime. Its traceback reaches, through ``f_back``, the caller frames above
    that first access: inside scoring it pinned the first case's transport
    payload (#1602). Loading on a short-lived helper thread confines any such
    traceback to that thread's own frames, not coordinator or caller state.

    The thread route refuses to start if a load fails (``strict``). The
    default process-fed pipeline and direct scoring only warn. A run that
    never touches the module must not fail on it.
    """
    pending = [name for name in _LAZY_DEVICE_MODULES if _is_lazy(sys.modules.get(name))]
    if not pending:
        return
    failures: list[str] = []

    def load() -> None:
        for name in pending:
            try:
                _ = sys.modules[name].__name__  # any attribute access runs the lazy load
            except BaseException as error:  # reported by name; frames stay on this thread
                failures.append(f"{name}: {error!r}")

    worker = Thread(target=load, name="pyrite-lazy-device-imports")
    worker.start()
    worker.join()
    remaining = [name for name in pending if _is_lazy(sys.modules.get(name))]
    if failures or remaining:
        message = f"GPU pipeline could not finish lazy device imports: {failures or remaining}"
        if strict:
            raise ImportError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
