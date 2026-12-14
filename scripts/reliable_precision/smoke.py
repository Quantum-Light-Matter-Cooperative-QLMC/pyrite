"""Replay the #1938 22398 and 22706 archive receipts without device dependencies."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pyrite._util.hashing import canonical_json_digest

from .audit import acquisition_rows, attempt_evidence, summarize
from .live_confirmation import live_attempt
from .protocol import read_json


class ArchivedArtifacts:
    """Use archived score readbacks and elapsed times as the live loop's inputs."""

    def __init__(self, steps, output):
        self.steps = iter(steps)
        self.output = output
        self.elapsed = 0.0

    def clock(self):
        return self.elapsed

    def setup(self):
        pass

    def acquire(self, _path, _offset, stream):
        step = next(self.steps)
        record, row = step["record"], step["worker"]
        if record["stream"] != stream:
            raise ValueError("offline unit departed from the reserved stream")
        self.elapsed = step["elapsed_s"]
        return record, row

    def pool(self, _path, _offsets, records, decision):
        if canonical_json_digest(records) != self.output["sample_sha256"] or not decision["passed"]:
            raise ValueError("offline output differs from the archived matched prefix")
        self.elapsed = self.output["elapsed_s"]
        return self.output["sha256"]

    def memory(self):
        return {}


def replay_tuning_campaign(path, repeat, contract, offsets, steps, expected):
    adapter = ArchivedArtifacts(steps, expected.get("output"))
    actual = live_attempt(path, repeat, contract, offsets, adapter, clock=adapter.clock)
    decision = (actual["status"], actual.get("output", {}).get("look_index"))
    want = (expected["status"], expected.get("output", {}).get("look_index"))
    if decision != want:
        raise ValueError(f"22398 {path.name}: got {decision}, expected {want}")
    return actual["status"]


def replay_tuning(root):
    plan = read_json(root / "plan.json")
    contracts = read_json(root / "contracts.json")
    statuses = Counter()
    with TemporaryDirectory(prefix="pyrite-22398-smoke-") as temporary:
        for arm, campaigns in plan.items():
            contract = contracts[arm]["32-99"]
            for repeat, offsets in campaigns.items():
                run = root / f"{repeat}-{arm}"
                acquisition_rows(run, offsets, contract, repeat, spectra=False)
                status = replay_tuning_campaign(
                    Path(temporary) / run.name,
                    repeat,
                    contract,
                    offsets,
                    read_json(run / "acquisition.json").values(),
                    read_json(run / "32-99-attempt.json"),
                )
                statuses[status] += 1
    return dict(campaigns=sum(statuses.values()), status=dict(statuses))


def posthoc_details(contract, attempts, observations, reference):
    first_pass, statuses, limiters = Counter(), Counter(), Counter()
    exhausted, overlap_only = [], []
    sample_work = None
    z = {name: [] for name in contract["observables"]}
    for attempt, replay in zip(attempts, observations, strict=True):
        status = replay["status"]
        statuses[status] += 1
        for look in replay["looks"]:
            if not look["passed"]:
                work = look["work"]
                sample_work = sample_work or {
                    name: sorted(value) if isinstance(value, dict) else value
                    for name, value in work.items()
                    if name != "observables"
                }
                limiters[str(work.get("limiting_observable"))] += 1
        if status != "success":
            exhausted.append(
                dict(
                    campaign=attempt["campaign"],
                    reason=attempt["reason"],
                    units=len(attempt["realizations"]),
                )
            )
            continue
        index = replay["first_passing_look"]
        size = contract["looks"][index]["spectrum"]
        first_pass[str(size)] += 1
        look = replay["looks"][index]
        for name, row in look["statistics"].items():
            low, high = reference[name]["interval"]
            center = look["numerical"][name]["certificate"]["output_center"]
            half_width = row["half_width"]
            z[name].append((center - 0.5 * (low + high)) / half_width if half_width else np.nan)
        unresolved = [key for key, value in look["reference_coverage"].items() if value is None]
        if unresolved:
            overlap_only.append(
                dict(
                    campaign=attempt["campaign"],
                    units=size,
                    unresolved=sorted(unresolved),
                    z={name: round(values[-1], 2) for name, values in z.items()},
                )
            )
    return dict(
        first_pass=dict(first_pass),
        status=dict(statuses),
        overlap_only=overlap_only,
        exhausted=exhausted,
        fail_limiter=dict(limiters),
        sample_work_keys=sample_work,
        center_offset_over_halfwidth={
            name: dict(
                mean=float(np.nanmean(values)), sd=float(np.nanstd(values, ddof=1)), n=len(values)
            )
            for name, values in z.items()
        },
        statistics_keys=sorted(observations[0]["looks"][-1]["statistics"]["cxr"]),
    )


def audit_22706(root):
    archive = root / "archive"
    expected = read_json(root / "22706-posthoc-280.json")
    arm = "conditioned-iid"
    original = read_json(archive / "contracts.json")[arm]["32-99"]
    plan = read_json(archive / "plan.json")[arm]
    keep = [str(i) for i in range(280)]
    contract = {**original, "campaigns": {name: original["campaigns"][name] for name in keep}}
    del contract["sha256"]
    contract["sha256"] = canonical_json_digest(contract)

    attempts, observed = [], []
    for repeat in keep:
        report, _, replay = attempt_evidence(
            archive / f"{repeat}-{arm}",
            plan[repeat],
            original,
            repeat,
            spectra=False,
        )
        attempts.append({**report, "contract_sha256": contract["sha256"]})
        observed.append(replay)
    reference = read_json(archive / "reference.json")
    costs = dict(
        joint_warmup=read_json(archive / "warmup.json")["seconds"],
        fixed_budget_reference_process=reference["process_wall_s"],
    )
    actual = summarize(contract, attempts, costs, all_looks=True)
    del actual["completion"]["attempts"]
    actual["derived_from_contract_sha256"] = original["sha256"]
    actual["posthoc"] = posthoc_details(contract, attempts, observed, reference["observations"])
    # The archived unresolved-name lists were emitted in declaration order.
    for row in expected["posthoc"]["overlap_only"]:
        row["unresolved"].sort()
    for key, value in actual.items():
        if value != expected[key]:
            raise ValueError(f"22706 audit differs from the archived report: {key}")
    return dict(
        campaigns=len(attempts),
        status=actual["posthoc"]["status"],
        first_pass=actual["posthoc"]["first_pass"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path, help="issue-1938 evidence directory")
    root = parser.parse_args().archive_root
    print(json.dumps({"22398": replay_tuning(root / "22398")}), flush=True)
    print(json.dumps({"22706": audit_22706(root / "22706")}), flush=True)


if __name__ == "__main__":
    main()
