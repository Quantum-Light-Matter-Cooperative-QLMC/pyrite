"""Experimental local executor for one GPU fed by the current case's histories."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _workers(requested: int | None) -> int:
    if requested is None:
        return 2
    if type(requested) is not int or requested < 2:
        raise ValueError("HistoryGPUExecutor requires max_workers >= 2")
    return requested


@dataclass(frozen=True, slots=True, kw_only=True)
class HistoryGPUExecutor:
    """Transport one case on CPU threads and score on one CUDA or ROCm GPU.

    Pass as ``executor=`` to ``simulate`` or ``run_sweep``. The default joins all
    ranges and scores once. A positive ``block_electrons`` overlaps transport
    with GPU scoring on a fixed grid and fixed reflections. It sets the
    shard-sum reduction order and is part of case identity. With ``eager=True``
    the coordinator may score a ready block ahead of a slower predecessor
    while still adding spectra in order.

    In block mode one pool serves the entire execution. Workers remain idle
    between cases. The coordinator alone submits GPU work and drains each
    block before releasing its rows. ``max_workers`` defaults to two producers.
    Reserve one more CPU for the coordinator.
    The native thread limits, Numba threading layer and explicit
    GPU backend must be set before importing PyRITE. A deadline stops admission
    between cases. An admitted case always drains before publication.
    """

    block_electrons: int | None = None
    eager: bool = False

    def __post_init__(self) -> None:
        if self.block_electrons is not None and (
            type(self.block_electrons) is not int or self.block_electrons < 1
        ):
            raise ValueError("block_electrons must be a positive integer or None")
        if type(self.eager) is not bool or (self.eager and self.block_electrons is None):
            raise ValueError("eager must be a bool and eager=True requires block_electrons")

    @property
    def transport_realization(self):
        from ..montecarlo.realization import TransportRealization

        return TransportRealization(
            scoring="gpu",
            reduction="joined" if self.block_electrons is None else "shard-sum",
            shard_electrons=self.block_electrons,
        )

    def validate_run_options(self, options: Mapping[str, Any]) -> None:
        """Reject unsupported options before a sweep touches its checkpoint."""
        _workers(options.get("max_workers"))
        supported = {
            "max_workers",
            "progress",
            "keep_results",
            "should_stop",
            "on_timing",
            "on_activity",
        }
        for key, value in options.items():
            if key in supported or (key == "transport_only" and not value):
                continue
            if (
                key in ("trajectory_capture", "observation_directions", "on_case_error")
                and value is None
            ):
                continue
            raise ValueError(f"HistoryGPUExecutor does not support {key}")

    def runtime_plan(self, cases: Sequence[Any], max_workers: int | None = None) -> dict[str, Any]:
        """Report the requested per-case topology before runtime memory admission."""
        workers = _workers(max_workers)
        return {
            "engine": "gpu",
            "executor": type(self).__name__,
            "requested_workers": max_workers,
            "effective_workers": workers if cases else 0,
            "transport_prefetch_depth": 1 if cases else 0,
            "block_electrons": self.block_electrons,
            "eager": self.eager,
        }

    def execute(self, cases: Sequence[Any], *, callback=None, **options: Any) -> list[Any]:
        """Run pending cases in order and invoke the callback on the coordinator."""
        from ..campaign.realization import prepare_executor_cases
        from ..montecarlo.runner._history_gpu import run_history_cases

        self.validate_run_options(options)
        return run_history_cases(
            prepare_executor_cases(self, cases),
            workers=_workers(options.get("max_workers")),
            eager=self.eager,
            callback=callback,
            should_stop=options.get("should_stop"),
            progress=options.get("progress", True),
            keep_results=options.get("keep_results", True),
            on_timing=options.get("on_timing"),
            on_activity=options.get("on_activity"),
        )
