"""``pyrite-dev performance doctor|capture|report|compare``: GPU profiler captures."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import click

from ...console.output import CLIError, emit_diagnostic, emit_json, emit_result, output_option
from ...console.outputs import output_default, output_label
from .._options import remote_option
from .performance import _profile_name

_SECTIONS_HELP = (
    "Nsight Compute section (repeatable); default: SpeedOfLight, LaunchStats, Occupancy, "
    "InstructionStats, MemoryWorkloadAnalysis, SchedulerStats, WarpStateStats."
)


def _env_pair(ctx, param, values):
    del ctx, param
    pairs = []
    for value in values:
        key, separator, text = value.partition("=")
        if not separator or not key or not key.replace("_", "").isalnum():
            raise click.BadParameter(f"expected KEY=VALUE with KEY of letters/digits/_: {value!r}")
        pairs.append((key, text))
    return tuple(pairs)


@click.command("doctor")
@click.option("--vendor", type=click.Choice(("nvidia", "amd")), default="nvidia", show_default=True)
@click.option(
    "--probe/--no-probe",
    default=False,
    show_default=True,
    help="Run a small workload to verify counter access on the selected GPU.",
)
@output_option
def doctor_command(probe, json_output, vendor):
    """Check profiler availability, versions and platform capabilities.

    Exits 1 when a required tool or check fails; nothing is reported as
    available unless it was found (and, with --probe, actually worked).
    """
    from pyrite.perf.gpu_capture.tools import doctor

    result = doctor(probe=probe, **({"vendor": vendor} if vendor == "amd" else {}))
    failed = [c for c in result["checks"] if c["required"] and not c["ok"]]
    if json_output:
        emit_json(
            "pyrite.gpu-capture.doctor",
            result,
            errors=[{"check": c["check"], "message": c["detail"]} for c in failed],
        )
    else:
        for check in result["checks"]:
            status = "ok" if check["ok"] else ("FAIL" if check["required"] else "warn")
            emit_result(f"{status:4}  {check['check']}: {check['detail']}")
        for name, tool in result["tools"].items():
            if tool["ok"]:
                emit_result(f"      {name} version: {tool['version'] or 'unknown'}")
    if failed:
        raise click.exceptions.Exit(1)
    return 0


def _capture_args(options: dict, workload: tuple[str, ...]) -> list[str]:
    """Remote re-invocation flags for validated capture options."""
    if options.get("vendor") == "amd":
        args = ["--vendor", "amd"]
        if options.get("rocprof_compute"):
            args.append("--rocprof-compute")
    else:
        args = ["--nsys" if options["nsys"] else "--no-nsys"]
        args.append("--ncu" if options["ncu"] else "--no-ncu")
        args += ["--capture-range", options["capture_range"]]
    if options["nvtx_capture"]:
        args += ["--nvtx-capture", options["nvtx_capture"]]
    if options["kernel"]:
        args += ["--kernel", options["kernel"]]
    args += ["--launch-skip", str(options["launch_skip"])]
    args += ["--launch-count", str(options["launch_count"])]
    for expression in options["nvtx_include"]:
        args += ["--nvtx-include", expression]
    for section in options["section"]:
        args += ["--section", section]
    for metric in options["metric"]:
        args += ["--metric", metric]
    for flag in ("osrt", "line_info", "sass", "telemetry"):
        if options[flag]:
            args.append("--" + flag.replace("_", "-"))
    args += ["--telemetry-interval", f"{options['telemetry_interval']:g}"]
    args += ["--timeout", f"{options['timeout']:g}"]
    for key, value in options["env"]:
        args += ["--env", f"{key}={value}"]
    return [*args, "--", *workload]


def _config(name: str, options: dict, workload: tuple[str, ...]):
    from pyrite.perf.gpu_capture.capture import CaptureConfig
    from pyrite.perf.gpu_capture.ncu import SECTIONS

    config = CaptureConfig(
        benchmark_id=name,
        workload=tuple(workload),
        vendor=options["vendor"],
        rocprof_compute=options["rocprof_compute"],
        nsys=options["nsys"],
        ncu=options["ncu"],
        capture_range=options["capture_range"],
        nvtx_capture=options["nvtx_capture"],
        kernel_regex=options["kernel"],
        launch_skip=options["launch_skip"],
        launch_count=options["launch_count"],
        nvtx_include=tuple(options["nvtx_include"]),
        sections=tuple(options["section"]) or SECTIONS,
        extra_metrics=tuple(options["metric"]),
        osrt=options["osrt"],
        line_info=options["line_info"],
        sass=options["sass"],
        telemetry=options["telemetry"],
        telemetry_interval=options["telemetry_interval"],
        timeout_seconds=options["timeout"],
        env=options["env"],
    )
    try:
        config.validate()
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    return config


def _submit_remote(name, options, workload, remote_target):
    from ...remote import config as remote_config
    from ...remote.gpu_capture import start_gpu_capture

    if options["output_dir"] is not None:
        raise click.UsageError("--output-dir is local only; remote bundles go to the job")
    host = None if remote_target == "__configured__" else remote_target
    from contextlib import ExitStack

    with ExitStack() as scope:
        scope.enter_context(remote_config.override_remote_host(host))
        no_sync = options["no_sync"]
        if options["deployment"] is not None:
            from ...remote._deployments import preflight_command, use_pinned
            from ...remote.transport import _ssh_capture

            scope.enter_context(use_pinned(options["deployment"]))
            no_sync = True
            if not options["dry_run"]:
                _ssh_capture(preflight_command())
        try:
            start_gpu_capture(
                name,
                _capture_args(options, workload),
                time_limit_minutes=options["time_limit"],
                no_sync=no_sync,
                dry_run=options["dry_run"],
                **({"vendor": "amd"} if options["vendor"] == "amd" else {}),
            )
        except SystemExit as exc:
            if isinstance(exc.code, str):
                raise CLIError(exc.code) from None
            raise
    return 0


def _check_remote_only(options, remote):
    if remote:
        return
    for key, flag in (
        ("no_sync", "--no-sync"),
        ("dry_run", "--dry-run"),
        ("deployment", "--deployment"),
    ):
        if options[key]:
            raise click.UsageError(f"{flag} requires -R/--remote")
    if options["time_limit"] is not None:
        raise click.UsageError("--time-limit requires -R/--remote")


@click.command(
    "capture",
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.argument("name", callback=_profile_name)
@click.argument("workload", nargs=-1, type=click.UNPROCESSED, metavar="-- WORKLOAD...")
@click.option(
    "--vendor",
    type=click.Choice(("nvidia", "amd")),
    default="nvidia",
    show_default=True,
    help="Profiler vendor. AMD uses rocprofv3 and requires a ROCTx window and --kernel.",
)
@click.option("--nsys/--no-nsys", default=True, show_default=True, help="Nsight Systems pass.")
@click.option("--ncu/--no-ncu", default=False, show_default=True, help="Nsight Compute pass.")
@click.option(
    "--rocprof-compute",
    is_flag=True,
    help="With --vendor amd, replay the selected warm dispatches with ROCm Compute Profiler.",
)
@click.option(
    "--capture-range",
    type=click.Choice(("cudaProfilerApi", "nvtx", "none")),
    default="cudaProfilerApi",
    show_default=True,
    help="cudaProfilerApi records only the workload's cudaProfilerStart/Stop window; "
    "nvtx starts nsys at --nvtx-capture; none records the whole process.",
)
@click.option("--nvtx-capture", metavar="RANGE", help="nsys NVTX capture range name.")
@click.option(
    "--kernel",
    metavar="REGEX",
    help="Kernel-name regex: ncu filter, and the kernel both passes must see run "
    "inside the capture (else exit 1).",
)
@click.option(
    "--launch-skip",
    type=click.IntRange(min=0),
    default=0,
    show_default=True,
    help="Matching kernel launches ncu skips before profiling.",
)
@click.option(
    "--launch-count",
    type=click.IntRange(min=1),
    default=10,
    show_default=True,
    help="Maximum ncu launches, or minimum matching AMD dispatches in the ROCTx window.",
)
@click.option("--nvtx-include", multiple=True, metavar="EXPR", help="ncu NVTX filter (repeatable).")
@click.option("--section", multiple=True, metavar="NAME", help=_SECTIONS_HELP)
@click.option(
    "--metric",
    multiple=True,
    metavar="NAME",
    help="Extra ncu metric or raw ROCm counter name (repeatable). Missing values include a reason.",
)
@click.option("--osrt", is_flag=True, help="Also trace OS runtime calls in the nsys pass.")
@click.option(
    "--line-info",
    is_flag=True,
    help="Profiling-only build: NVRTC --generate-line-info in a separate kernel cache.",
)
@click.option("--sass", is_flag=True, help="With --line-info, dump cubin/SASS/PTX of the build.")
@click.option(
    "--telemetry/--no-telemetry",
    default=False,
    show_default=True,
    help="Sample GPU clocks, temperature, power, utilization and VRAM via NVML or AMD SMI.",
)
@click.option(
    "--telemetry-interval",
    type=click.FloatRange(min=0, min_open=True),
    default=1.0,
    show_default=True,
    metavar="SECONDS",
)
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    default=3600.0,
    show_default=True,
    metavar="SECONDS",
    help="Per-pass wall-clock limit.",
)
@click.option(
    "--env",
    multiple=True,
    callback=_env_pair,
    metavar="KEY=VALUE",
    help="Environment variable for the workload (repeatable), e.g. an instrumentation switch.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    default=None,
    help=f"Capture directory; default {output_label('performance')}/NAME/gpu-capture/<timestamp>.",
)
@remote_option
@click.option("--deployment", metavar="SHA12", help="With --remote, use a pinned deployment.")
@click.option("--no-sync", is_flag=True, help="With -R/--remote, skip code upload.")
@click.option("--dry-run", is_flag=True, help="With -R/--remote, print the job script only.")
@click.option(
    "--time-limit",
    type=click.IntRange(min=1),
    default=None,
    metavar="MINUTES",
    help="With -R/--remote, SLURM time limit (default 60).",
)
@output_option
def capture_command(name, workload, remote_target, json_output, **options):
    """Profile WORKLOAD under NVIDIA Nsight or AMD ROCprofiler; keep native outputs.

    WORKLOAD follows `--` and is run by Python: `-m MODULE ARGS...` or
    `SCRIPT.py ARGS...` (e.g. a frozen benchmark that brackets its warmed
    repetitions with a capture window). Exits 1 when a requested pass
    fails or the requested kernel did not run inside the capture.
    """
    if not workload:
        raise click.UsageError("missing WORKLOAD after `--` (-m MODULE ... or SCRIPT.py ...)")
    config = _config(name, options, workload)
    _check_remote_only(options, remote_target is not None)
    if remote_target is not None:
        if options["time_limit"] is None:
            options["time_limit"] = 60
        return _submit_remote(name, options, workload, remote_target)
    from pyrite.perf.gpu_capture.capture import run_capture

    run_dir = options["output_dir"] or (
        output_default("performance")
        / name
        / "gpu-capture"
        / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    emit_diagnostic(f"capturing {name} into {run_dir}")
    report = run_capture(config, Path(run_dir))
    _emit_report(report, json_output, Path(run_dir) / "report.json")
    return 0


def _emit_report(report: dict, json_output: bool, path: Path | None) -> None:
    from pyrite.perf.gpu_capture.report import render_summary

    verification = report.get("verification", {})
    errors = [{"message": reason} for reason in verification.get("reasons", [])]
    if json_output:
        emit_json("pyrite.gpu-capture.report", report, errors=errors)
    else:
        for line in render_summary(report):
            emit_result(line)
        if path is not None:
            emit_result(f"report: {path}")
    if not verification.get("ok"):
        raise click.exceptions.Exit(1)


@click.command("report")
@click.argument("path", type=click.Path(path_type=Path, exists=True))
@output_option
def report_command(path, json_output):
    """Summarize a capture: rebuild report.json from a capture directory, or read a report file.

    Exits 1 when the report's verification failed.
    """
    from pyrite.perf.gpu_capture.report import ReportError, load_report, write_report

    try:
        report = write_report(path) if path.is_dir() else load_report(path)
    except ReportError as exc:
        raise CLIError(str(exc)) from None
    _emit_report(report, json_output, path / "report.json" if path.is_dir() else path)
    return 0


@click.command("compare")
@click.argument("base", type=click.Path(path_type=Path, exists=True))
@click.argument("candidate", type=click.Path(path_type=Path, exists=True))
@output_option
def compare_command(base, candidate, json_output):
    """Compare two capture reports per kernel (candidate / base).

    Profiled durations are context, not speedup evidence.
    """
    from pyrite.perf.gpu_capture.report import (
        ReportError,
        compare_reports,
        load_report,
        render_comparison,
    )

    try:
        comparison = compare_reports(load_report(base), load_report(candidate))
    except ReportError as exc:
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json("pyrite.gpu-capture.compare", comparison)
    else:
        for line in render_comparison(comparison):
            emit_result(line)
    return 0
