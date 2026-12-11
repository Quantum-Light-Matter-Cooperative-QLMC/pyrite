"""Summarize timed replay ranges by CUDA API correlation ID."""

import bisect
import collections
import sqlite3
import statistics
import sys


def union_ms(intervals):
    total = 0
    high = 0
    for lo, hi in sorted(intervals):
        if hi > high:
            total += hi - max(high, lo)
            high = hi
    return total / 1e6


db = sqlite3.connect(sys.argv[1])
ranges = db.execute("""
    select start, end, text, globalTid
    from NVTX_EVENTS
    where end is not null and (text like 'trial.%' or text like 'cxr.%')
    order by start
""").fetchall()
runtime = db.execute("""
    select start, end, correlationId, globalTid, s.value
    from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id
    order by start
""").fetchall()
starts = [r[0] for r in runtime]
device = collections.defaultdict(list)
for name, detail in (("KERNEL", "0"), ("MEMCPY", "copyKind"), ("MEMSET", "0")):
    for start, end, corr, info in db.execute(
        f"select start,end,correlationId,{detail} from CUPTI_ACTIVITY_KIND_{name}"
    ):
        device[corr].append((start, end, name, info))

stats = collections.defaultdict(list)
for start, end, trial, tid in (r for r in ranges if r[2].startswith("trial.")):
    nested = [(start, end, "total", tid)]
    nested.extend(r for r in ranges if start <= r[0] and r[1] <= end and r[2].startswith("cxr."))
    trial_groups = collections.defaultdict(list)
    for lo, hi, label, thread in nested:
        indices = range(bisect.bisect_left(starts, lo), bisect.bisect_left(starts, hi))
        calls = [runtime[i] for i in indices if runtime[i][3] == thread]
        trial_groups[label].append((lo, hi, calls))
    for label, sections in trial_groups.items():
        calls = [c for _, _, group in sections for c in group]
        api = [c[4] for c in calls]
        dev = [activity for corr in {c[2] for c in calls} for activity in device[corr]]
        d2h = {r[2] for r in calls if any(a[2:] == ("MEMCPY", 2) for a in device[r[2]])}
        stats[trial[6:], label].append(
            (
                sum(hi - lo for lo, hi, _ in sections) / 1e6,
                sum("launch" in name.lower() for name in api),
                sum(a[2] == "KERNEL" for a in dev),
                union_ms((a[0], a[1]) for a in dev),
                sum(c[1] - c[0] for c in calls if "launch" in c[4].lower()) / 1e6,
                len(d2h),
                sum(c[1] - c[0] for c in calls if c[2] in d2h) / 1e6,
                sum("synchronize" in name.lower() for name in api),
                sum(c[1] - c[0] for c in calls if "synchronize" in c[4].lower()) / 1e6,
                sum("malloc" in name.lower() for name in api),
            )
        )
print(
    "arm / range / wall ms, API launches, kernels, device busy ms, launch API ms, "
    "D2H calls, D2H API ms, sync calls, sync API ms, malloc calls"
)
for (arm, label), trials in stats.items():
    print(arm, label, *(f"{statistics.median(values):.2f}" for values in zip(*trials, strict=True)))
