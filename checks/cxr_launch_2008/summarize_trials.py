import collections
import json
import pathlib
import statistics
import sys


def spread(values):
    return f"{statistics.median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


root = pathlib.Path(sys.argv[1])
for mode in ("plain", "memory"):
    report = json.loads((root / f"{mode}.json").read_text())
    groups = collections.defaultdict(list)
    for trial in report["trials"]:
        groups[trial["arm"]].append(trial)
    print(mode, "rows", report["rows"], "tail rows", report["tail_rows"])
    if "prism_calls" in report:
        print("prism", report["prism_calls"], report["prism_first_ns"], report["prism_fallbacks"])
    for arm, records in groups.items():
        times = [trial["wall_ns"] / 1e6 for trial in records]
        print(arm, spread(times), "first ms", report["first_ns"][arm] / 1e6)
        if mode == "memory":
            print(
                "  additional live pool MiB",
                max((t["peak_live_bytes"] - t["baseline_live_bytes"]) / 2**20 for t in records),
                "allocation count",
                [t.get("allocation_calls") for t in records],
            )
        ref_trials = groups.get(arm.removeprefix("fused."), ())
        if mode == "plain" and arm.startswith("fused."):
            diffs = [
                (ref["wall_ns"] - cand["wall_ns"]) / 1e6
                for ref, cand in zip(ref_trials, records, strict=True)
            ]
            print(
                "  paired saved ms",
                spread(diffs),
                "wins",
                sum(d > 0 for d in diffs),
                "/",
                len(diffs),
            )
            assert {t["digest"] for t in records} == {t["digest"] for t in ref_trials}
