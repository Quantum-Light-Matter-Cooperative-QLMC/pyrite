"""Cumulative host costs in one warmed cudaProfilerApi lane capture (#2013)."""

import sqlite3
from contextlib import closing
from pathlib import Path

from pyrite.perf.gpu_capture.nsys import _columns, _tables

_WAITS = {
    "pthread_mutex_lock",
    "pthread_mutex_timedlock",
    "pthread_cond_wait",
    "pthread_cond_timedwait",
    "pthread_cond_clockwait",
    "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock",
    "sem_wait",
    "sem_timedwait",
    "sem_clockwait",
}


def _stacks(db):
    # Collapse the frame table first. Multiple matching frames still describe one API call.
    if not {"id", "symbol", "module", "unresolved"} <= _columns(db, "OSRT_CALLCHAINS"):
        return {}
    return {
        chain: (gil, driver, unresolved)
        for chain, gil, driver, unresolved in db.execute(
            """
            SELECT c.id,
                   max(NOT coalesce(c.unresolved, 0) AND instr(s.value, 'take_gil') > 0),
                   max(instr(m.value, 'libcuda.so') > 0 OR instr(m.value, 'libnvidia-') > 0),
                   max(coalesce(c.unresolved, 0) OR s.value IS NULL)
            FROM OSRT_CALLCHAINS c
            LEFT JOIN StringIds s ON c.symbol = s.id
            LEFT JOIN StringIds m ON c.module = m.id
            GROUP BY c.id
            """
        )
    }


def _osrt(db, where, tids, add):
    columns = _columns(db, "OSRT_API")
    chain_column = "callchainId" if "callchainId" in columns else "NULL"
    stacks = _stacks(db) if "callchainId" in columns else {}
    for name, chain, calls, ns in db.execute(
        f"SELECT s.value, {chain_column}, count(*), sum(end - start) "
        f"FROM OSRT_API JOIN StringIds s ON nameId = s.id {where} GROUP BY 1, 2",
        tids,
    ):
        gil, driver, unresolved = stacks.get(chain, (False, False, True))
        if name in _WAITS:
            add("lock_wait", calls, ns)
            if gil:
                add("take_gil", calls, ns)
            elif unresolved:
                add("unresolved_wait", calls, ns)
        elif name == "ioctl":
            add("ioctl", calls, ns)
            if driver:
                add("driver_ioctl", calls, ns)


def summarize_trace(path, repeats, *, lane_tids=None):
    """Normalize traced calls across cases, optionally for just the scorer threads.

    Lock API duration includes idle condition waits. Stack-attributed times are
    observed subsets. Unresolved stacks and capture thresholds limit coverage.
    A missing measurement is null. Durations can overlap across threads and APIs.
    """
    if repeats < 1:
        raise ValueError("trace requires positive repeats")
    tids = () if lane_tids is None else tuple(sorted(set(lane_tids)))
    if lane_tids is not None and not tids:
        raise ValueError("expected at least one lane thread")
    # Nsight serializes the native thread ID in the low 24 bits of globalTid.
    where = f"WHERE (globalTid & 0xffffff) IN ({','.join('?' for _ in tids)})" if tids else ""
    totals = {}

    def add(name, calls, ns):
        count, duration = totals.get(name, (0, 0))
        totals[name] = count + calls, duration + ns

    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        tables = _tables(db)
        if {"OSRT_API", "StringIds"} <= tables:
            _osrt(db, where, tids, add)
            # Only a complete set of observed wait stacks can support a zero.
            if "lock_wait" in totals and "unresolved_wait" not in totals:
                totals.setdefault("take_gil", (0, 0))
                totals["unresolved_wait"] = (0, 0)
        for kind in ("RUNTIME", "DRIVER"):
            table = f"CUPTI_ACTIVITY_KIND_{kind}"
            if table in tables:
                calls, ns = db.execute(
                    f"SELECT count(*), sum(end - start) FROM {table} {where}", tids
                ).fetchone()
                if calls:
                    add(f"cuda_{kind.lower()}", calls, ns)
    report = dict(scope="lanes" if tids else "all", repeats=repeats)
    for name in (
        "lock_wait",
        "take_gil",
        "unresolved_wait",
        "ioctl",
        "driver_ioctl",
        "cuda_runtime",
        "cuda_driver",
    ):
        report[name] = None
        if name in totals:
            calls, ns = totals[name]
            report[name] = dict(calls_per_case=calls / repeats, ms_per_case=ns / repeats / 1e6)
    return report
