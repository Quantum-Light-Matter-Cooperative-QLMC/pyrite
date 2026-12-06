"""Count observed sweep dispatches from retained performance sessions."""

from collections import Counter, defaultdict

DISPATCH_FIELDS = (
    "launch_path",
    "status",
    "execution_mode",
    "feeder",
    "requested_executor",
    "stop_predicate",
    "effective_workers",
    "prefetch_depth",
    "pending_case_count",
    "dispatched_case_count",
    "transport_started",
    "executor_fallback_reason",
    "backend_fallback_reason",
    "refusal_reason",
    "failure_reason",
)

_LAUNCH_PATHS = ("local", "remote-chunked", "remote-unchunked")
_EXECUTION_MODES = ("cpu-pool", "cpu-serial", "gpu-device-serial", "gpu-pipeline", "gpu-serial")

CENSUS_FIELDS = (
    "launch_path",
    "execution_mode",
    "feeder",
    "observed_sessions",
    "unknown_sessions",
    "no_transport_sessions",
    "eligible_dispatches",
    "gpu_feeder_dispatches",
    "bounded_feeder_dispatches",
    "depth_one_bounded_feeder_dispatches",
)


def session_dispatch_fields(records):
    """Take the last retained dispatch mapping, once per sampling session."""
    dispatch = next(
        (
            record["sweep_dispatch"]
            for record in reversed(records)
            if isinstance(record.get("sweep_dispatch"), dict)
        ),
        {},
    )
    return {f"sweep_{field}": dispatch.get(field) for field in DISPATCH_FIELDS}


def _counts(session):
    counts = Counter(observed_sessions=1)
    started = session["sweep_transport_started"]
    mode = session["sweep_execution_mode"]
    feeder = session["sweep_feeder"]
    predicate = session["sweep_stop_predicate"]
    cases = session["sweep_dispatched_case_count"]
    depth = session["sweep_prefetch_depth"]
    gpu_pipeline = mode == "gpu-pipeline"
    valid_feeder = feeder in ("thread", "process") and type(depth) is int and depth > 0
    if started is False and type(cases) is int and cases == 0:
        counts["no_transport_sessions"] = 1
    elif (
        started is True
        and type(cases) is int
        and cases > 0
        and mode in _EXECUTION_MODES
        and isinstance(predicate, bool)
        and (not gpu_pipeline or valid_feeder)
    ):
        counts["eligible_dispatches"] = 1
        counts["gpu_feeder_dispatches"] = int(gpu_pipeline)
        counts["bounded_feeder_dispatches"] = int(gpu_pipeline and predicate)
        counts["depth_one_bounded_feeder_dispatches"] = int(
            gpu_pipeline and predicate and depth == 1
        )
    else:
        counts["unknown_sessions"] = 1
    return counts


def sweep_census_rows(sessions):
    """Aggregate by launch path and route, including per-path and overall totals."""
    groups = defaultdict(Counter)
    for session in sessions:
        counts = _counts(session)
        launch = session["sweep_launch_path"]
        if launch not in _LAUNCH_PATHS:
            launch = "unknown"
        mode = session["sweep_execution_mode"]
        if mode not in _EXECUTION_MODES:
            mode = "no-transport" if counts["no_transport_sessions"] else "unknown"
        feeder = session["sweep_feeder"]
        if feeder not in ("thread", "process"):
            feeder = ""
        groups["all", "all", ""] += counts
        groups[launch, "all", ""] += counts
        groups[launch, mode, feeder] += counts
    return [
        {
            "launch_path": launch,
            "execution_mode": mode,
            "feeder": feeder,
            **{field: counts[field] for field in CENSUS_FIELDS[3:]},
        }
        for (launch, mode, feeder), counts in sorted(groups.items())
    ]
