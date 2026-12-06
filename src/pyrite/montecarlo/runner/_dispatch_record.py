"""Driver-side diagnostics for one local sweep dispatch."""

from dataclasses import asdict, dataclass


@dataclass
class SweepDispatch:
    requested_executor: str
    stop_predicate: bool
    pending_case_count: int = 0
    execution_mode: str | None = None
    feeder: str | None = None
    effective_workers: int = 0
    prefetch_depth: int | None = None
    dispatched_case_count: int = 0
    started: bool = False
    executor_fallback_reason: str | None = None
    backend_fallback_reason: str | None = None

    def select(self, mode, workers, *, feeder=None, depth=None):
        self.execution_mode = mode
        self.effective_workers = workers
        self.feeder = feeder
        self.prefetch_depth = depth

    def record(self, status, error=None):
        fields = asdict(self)
        del fields["started"]
        # A submission alone does not prove a process worker entered transport.
        started = True if self.started else None if self.dispatched_case_count else False
        fields.update(status=status, transport_started=started)
        if error is not None:
            reason = "refusal_reason" if status == "refused" else "failure_reason"
            fields[reason] = str(error)
        return {"sweep_dispatch": fields}
