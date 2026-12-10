"""Import-light executor admission and provenance shared by composition and dispatch."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._numerics import Numerics
    from .execution.protocol import Executor


def validate_executor(executor: Executor, numerics: Numerics) -> None:
    """Reject unsupported scheduling/kernel composition before case preparation."""
    if not callable(getattr(executor, "execute", None)):
        raise TypeError("executor must implement execute(cases, **run_options)")
    if numerics.execution.transport_core != "auto":
        raise ValueError(
            "executor requires numerics.execution.transport_core='auto'; "
            "batch executors cannot preserve an explicit transport-core override"
        )
    execution = getattr(numerics, "execution", None)
    if execution is not None and not execution.spectrum_launch_default():
        raise ValueError(
            "executor requires the default KernelTuning CXR launch (cxr_threads, "
            "cxr_energies_per_block); batch executors use the built-in launch"
        )
    if execution is not None and (
        execution.stream_block_electrons is not None or execution.stream_memory_mib is not None
    ):
        raise ValueError(
            "executor does not support KernelTuning streamed scoring; "
            "live streamed scoring runs in-process only"
        )
    if execution is not None and execution.transport != type(execution.transport)():
        raise ValueError(
            "executor requires the default KernelTuning.transport; batch executors take "
            "PYRITE_MC_TRANSPORT_SCHEDULE, PYRITE_MC_ELECTRON_BATCH_MAX and "
            "PYRITE_MC_TRANSPORT_PRECISION instead"
        )


def execution_provenance(executor: Executor) -> dict[str, Any]:
    """Describe the scheduler and requested policies without serializing clients."""
    cls = type(executor)
    record: dict[str, Any] = {"executor": f"{cls.__module__}.{cls.__qualname__}"}
    for attribute, key in (
        ("resources", "resources_requested"),
        ("config", "configuration"),
        ("retry_policy", "retry_policy"),
    ):
        value = getattr(executor, attribute, None)
        if is_dataclass(value) and not isinstance(value, type):
            record[key] = asdict(value)
    realization = getattr(executor, "transport_realization", None)
    if realization is not None:
        record["transport_realization"] = dict(realization)
    return record


# Existing private imports and pickled function references retain their paths.
validate_executor.__module__ = "pyrite.execution._simulation"
execution_provenance.__module__ = "pyrite.execution._simulation"
