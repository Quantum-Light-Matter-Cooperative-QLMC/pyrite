"""Exclusive thread-run boundary; entered before the future scheduler submits work."""

import os
from collections.abc import Callable, Generator
from contextlib import contextmanager

from ..._device_access import DeviceOwnershipError, exclusive_runner_scope
from ..._math_mode import math_mode_scope
from ._thread_runtime import validate_thread_runtime

_ENV_PREFIXES = ("PYRITE_", "NUMBA_", "OMP_", "OPENBLAS_", "MKL_", "NUMEXPR_")
_DEVICE_ENV = {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"}


def _environment_snapshot() -> dict[str, str]:
    return {
        key: value
        for key, value in os.environ.items()
        if key.startswith(_ENV_PREFIXES) or key in _DEVICE_ENV
    }


def _check_environment(expected: dict[str, str]) -> None:
    current = _environment_snapshot()
    changed = sorted(
        key for key in expected.keys() | current.keys() if expected.get(key) != current.get(key)
    )
    if changed:
        raise DeviceOwnershipError("thread pipeline environment changed: " + ", ".join(changed))


@contextmanager
def thread_run_scope(
    workers: int, lanes: int = 1, *, free_threading: bool = False
) -> Generator[Callable[[], None]]:
    """Hold exclusive ownership and reproducible math through worker/scorer drain.

    Environment mutation by outside code is forbidden, not intercepted. Detect
    a changed configuration at exit; the scheduler must also check before
    submission and publication. Never mask the primary failure on exit.
    """
    with exclusive_runner_scope(), math_mode_scope("reproducible"):
        expected = _environment_snapshot()
        validate_thread_runtime(workers, lanes, free_threading=free_threading)

        def check() -> None:
            _check_environment(expected)

        try:
            yield check
        except BaseException as error:
            try:
                _check_environment(expected)
            except DeviceOwnershipError as changed:
                error.add_note(str(changed))
            raise
        else:
            _check_environment(expected)
