"""Run the sealed first-passing-look loop through a usable pooled write."""

from time import perf_counter

from pyrite._util.hashing import canonical_json_digest
from pyrite.perf._reliable_precision import evaluate_realization_look

from .memory import sample_memory
from .protocol import save
from .spectral_readback import check_omission, read_fields, scores, write_output


class Interrupted(KeyboardInterrupt):
    """A session-level interruption, eligible to restart on the same reservation."""

    def __init__(self, classification, reason):
        super().__init__(reason)
        self.classification = classification


class WorkerFailure(RuntimeError):
    def __init__(self, response):
        super().__init__(response["reason"])
        self.status = response["status"]


class LiveArtifacts:
    def __init__(self, worker, contract, repeat):
        self.worker = worker
        self.campaign = contract["campaigns"][repeat]
        self.observables = contract["request"]["observable_readback"]
        self.certified = "continuum" in contract["request"]["matched_sample_policy"]["output"]
        self.policy_sha = canonical_json_digest(contract["request"]["matched_sample_policy"])

    def setup(self):
        self.worker("setup", arm=self.campaign["arm"])

    def acquire(self, path, offset, stream):
        row = self.worker("score", offset=offset, directory=str(path))
        if row["stream"] != stream or row["draws"] != self.campaign["draws"]:
            raise ValueError("effective realization departed from frozen stream")
        full_fields, output_fields = (
            read_fields(path / f"{offset}-{label}.npz", row["sha256"][label])
            for label in ("full", "output")
        )
        if self.certified:
            check_omission(full_fields, output_fields)
        full = scores(full_fields, self.observables)
        output = scores(output_fields, self.observables)
        record = dict(
            stream=stream,
            draws=row["draws"],
            unit=self.campaign["unit"],
            usable=True,
            scores=full,
            spectrum_sha256=row["sha256"]["full"],
            matched_output=dict(
                stream=stream,
                policy_sha256=self.policy_sha,
                scores=output,
                spectrum_sha256=row["sha256"]["output"],
            ),
        )
        return record, row

    def pool(self, path, offsets, records, decision):
        return write_output(path, offsets, records, decision, self.observables)

    def memory(self):
        return dict(worker=self.worker("memory"), driver=sample_memory())


def new_attempt(repeat, contract):
    return dict(
        campaign=repeat,
        contract_sha256=contract["sha256"],
        population_sha256=contract["campaigns"][repeat]["sha256"],
        request_sha256=canonical_json_digest(contract["request"]),
        timing_boundary=contract["timing_boundary"],
        looks=[],
        status="budget_exhaustion",
        reason="realization cap reached",
    )


def timed(clock, operation, *args):
    start = clock()
    result = operation(*args)
    return result, clock() - start


def write_decision(report, artifacts, path, offsets, decision, elapsed, budget, clock):
    records = report["realizations"]
    digest, duration = timed(clock, artifacts.pool, path, offsets, records, decision)
    completed = elapsed + duration
    if completed > budget:
        report.update(reason="elapsed cap during final write", terminal_elapsed_s=completed)
        return
    report.update(
        status="success",
        reason=None,
        output=dict(
            elapsed_s=completed,
            look_index=len(report["looks"]) - 1,
            usable=True,
            sha256=digest,
            sample_sha256=canonical_json_digest(records),
        ),
    )


def live_attempt(path, repeat, contract, offsets, artifacts, *, clock=perf_counter):
    """Exclude telemetry and diagnostic persistence from cumulative elapsed time."""
    campaign = contract["campaigns"][repeat]
    looks = [row["spectrum"] for row in contract["looks"]]
    budget = contract["budget_s"]
    report = new_attempt(repeat, contract)
    records, acquisition = [], {}
    report["realizations"] = records
    try:
        _, elapsed = timed(clock, artifacts.setup)
        for offset, stream in zip(offsets, campaign["streams"], strict=True):
            (record, row), duration = timed(clock, artifacts.acquire, path, offset, stream)
            elapsed += duration
            count = len(records) + 1
            acquisition[str(count)] = dict(elapsed_s=elapsed, record=record, worker=row)
            save(path / "acquisition.json", acquisition)
            save(path / "memory" / f"{count}.json", artifacts.memory())
            if elapsed > budget:
                report["reason"] = "elapsed cap during acquisition"
                break
            if count not in looks:
                records.append(record)
                continue
            start = clock()
            decision = evaluate_realization_look(
                contract,
                repeat,
                len(report["looks"]),
                [*records, record],
                elapsed_s=elapsed,
                certificates={},
            )
            report["looks"].append(dict(elapsed_s=elapsed))
            records.append(record)
            elapsed += clock() - start
            if decision["passed"]:
                write_decision(report, artifacts, path, offsets, decision, elapsed, budget, clock)
                break
    except (OSError, FloatingPointError, WorkerFailure, ValueError, AssertionError) as exc:
        report["status"], report["reason"] = failure_status(exc)
    save(path / "attempt.json", report)
    return report


def failure_status(exc):
    if isinstance(exc, WorkerFailure):
        return exc.status, str(exc)
    if isinstance(exc, FloatingPointError):
        return "numerical_failure", str(exc)
    return "operational_failure", f"{type(exc).__name__}: {exc}"
