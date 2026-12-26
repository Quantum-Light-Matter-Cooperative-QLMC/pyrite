"""Click wiring shared by ``pyrite run`` and ``pyrite-dev perf``."""

# Click help must not need the scan execution implementation.
__lazy_modules__ = ["pyrite.runs"]

import copy
import re
from pathlib import Path

import click

from ..._util.env import set_canonical_env
from ...console import config as _cli_config
from ...console import output as _cli_core
from ...console.outputs import output_default, output_dir, output_label
from ...runs import scan as _scan
from ...runs._case_failures import DEFAULT_MAX_CASE_FAILURES
from .. import _completion as _cli_completion
from .. import _implicit_defaults
from .._deprecations import RetiredOption, canonical_option
from .._options import remote_option
from . import _photon_aperture

_PERFORMANCE_PROFILE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _performance_profile(ctx, param, value):
    if value is None:
        return None
    if _PERFORMANCE_PROFILE_RE.fullmatch(value) is None:
        raise click.BadParameter(
            "expected letters, digits, underscores, or hyphens; must start with letter or digit",
            ctx=ctx,
            param=param,
        )
    return value


# ``--trajectories`` with no value; NUL can never be a real path.
_BARE_TRAJECTORIES = "\0"


class _TrajectoryPath(click.Path):
    def convert(self, value, param, ctx):
        if value == _BARE_TRAJECTORIES:
            return value
        return super().convert(value, param, ctx)


def _trajectories_dir(ctx, param, value):
    del param
    if value is None:
        return None
    if str(value) == _BARE_TRAJECTORIES:
        return _BARE_TRAJECTORIES
    return value


@click.command(
    "run",
    help=(
        "Run a catalog sweep, one local physical scene or an optical disk campaign.\n\n"
        "With --cherenkov FILE, omit PROFILE and -m. Run the fixed silica disk "
        "locally or in one remote CPU or NVIDIA allocation (60 min). Use --dry-run to inspect "
        "the inputs or preview submission, then pyrite checkpoint cherenkov STEM to read "
        "results. Local optical runs accept --output json. Remote runs wait and pull "
        "the full checkpoint unless you use --detach.\n\n"
        "For catalog runs, PROFILE defaults to PYRITE_PROFILE or the configured profile.current; with "
        "neither set, naming no profile is a usage error. PROFILE "
        "owns material membership, campaign ranges, and workload settings. "
        "Use -m/--material to run one profile member instead of the full resolved "
        "membership.\n\n"
        "Resumes compatible checkpoints in CHECKPOINTS. Full writes component "
        "data beneath <material>/; variants use "
        "identity-qualified stems. With --ephemeral, require -m and singleton "
        "scene/workload grids, run one pixel detector without checkpoint, cache, "
        "or observation-store I/O, and optionally export factorized arrays. "
        "Photon aperture settings select one fixed-count local scene, with a new checkpoint "
        "unless --ephemeral is given."
    ),
)
@click.argument(
    "catalog_profile",
    required=False,
    default=None,
    metavar="[PROFILE]",
    shell_complete=_cli_completion.complete_profile,
)
@click.option(
    "-m",
    "--material",
    type=_cli_completion.MATERIAL,
    default=None,
    shell_complete=_cli_completion.complete_material,
    help="Run one member of PROFILE instead of its full membership.",
)
@click.option(
    "--cherenkov",
    type=click.Path(path_type=Path, dir_okay=False),
    metavar="FILE",
    help=(
        "Opt in with JSON fields beam_energy_keV (array of 175, 230 or both), "
        "positive histories per energy, nonnegative seed (incremented in order), bunch_charge_pc and "
        "cherenkov (Cherenkov.to_record() including calibration and distance 1 or 2 µm). "
        "Optional rep_rate_hz (default 5000) sets average power. "
        "Optional parameter_sha256 pins the resolved campaign. Writes resumable checkpoints."
    ),
)
@click.option(
    "--ephemeral",
    is_flag=True,
    help="Run one local physical scene without checkpoint/cache/observation I/O; requires -m and singleton grids.",
)
@click.option(
    "--detector",
    "detector_id",
    metavar="ID",
    help="Detector ID for an ephemeral or photon aperture run.",
)
@click.option(
    "--output-file",
    type=click.Path(path_type=Path, dir_okay=False, writable=True),
    help="Export ephemeral scene or photon aperture arrays to a new compressed .npz file.",
)
@click.option(
    "--workers",
    type=_cli_core.NONNEGATIVE_INT,
    default=None,
    help="run_cases max_workers (default auto; 0 = serial, no transport pool).",
)
@click.option(
    "--execution",
    default=None,
    metavar="NAME",
    help="Select a named execution profile (built-in: local, slurm-cpu).",
)
@click.option(
    "--execution-config",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    metavar="TOML",
    help="TOML file containing [execution.NAME] scheduler settings.",
)
@click.option(
    "--execution-plan",
    is_flag=True,
    help=(
        "Inspect execution resources and task counts without running cases. "
        "Requires --execution NAME. Example: pyrite run PROFILE --execution local --execution-plan."
    ),
)
@click.option(
    "--quick",
    is_flag=True,
    help="Use a tiny smoke-test grid and write the <material>_quick/ component directory.",
)
@click.option(
    "--n-families",
    type=_cli_core.POSITIVE_INT,
    default=None,
    help="Use a positive reflection-family count instead of automatic line-yield selection.",
)
@click.option(
    "--checkpoint-dir",
    default=output_default("checkpoints"),
    show_default=output_label("checkpoints"),
    metavar="DIR",
    help="Read and write component checkpoints in DIR.",
)
@click.option(
    "--max-minutes",
    type=_cli_core.POSITIVE_FLOAT,
    default=None,
    metavar="MINUTES",
    help="Soft wall-clock budget in minutes; exit 75 if resumable work remains.",
)
@click.option(
    "--max-case-failures",
    type=click.IntRange(min=0),
    default=DEFAULT_MAX_CASE_FAILURES,
    show_default=True,
    metavar="N",
    help=(
        "Skip up to N failing cases per material and keep running the rest; the "
        "next failure aborts. Skipped cases are listed at the end (exit 1) and "
        "retried on resume. 0 aborts on the first failure. Local and remote runs "
        "only; --execution backends ignore it."
    ),
)
@click.option(
    "-p",
    "--perf",
    is_flag=True,
    help=(
        "Sample CPU pressure, RAM/swap, GPU clocks/VRAM, process-tree, phase "
        "timing, queue, case, worker, and chunk metrics for PROFILE's resolved "
        "membership into pyrite-output/performance/PROFILE/<material>.ndjson "
        "(cxr.performance.v1). Combine with -m to profile a single member. Runs "
        "without shared-cache reads or writes unless --recompute is explicit."
    ),
)
@click.option(
    "--performance-profile",
    callback=_performance_profile,
    default=None,
    metavar="NAME",
    hidden=True,
    help=(
        "Run catalog profile NAME while sampling CPU pressure, RAM/swap, GPU clocks/"
        "VRAM, process-tree, phase timing, queue, case, worker, and chunk metrics "
        "every 5 s into "
        "pyrite-output/performance/NAME/<material>.ndjson."
    ),
)
@click.option(
    "--performance-dir",
    type=click.Path(path_type=Path),
    default=None,
    hidden=True,
)
@click.option(
    "-i",
    "--perf-interval",
    "performance_interval",
    type=_cli_core.POSITIVE_FLOAT,
    default=5.0,
    show_default=True,
    metavar="SECONDS",
    help="Performance-telemetry sampling interval; requires -p/--perf.",
)
@canonical_option(
    "--cxr-chunk",
    "spec_chunk",
    type=_cli_core.POSITIVE_INT,
    default=None,
    metavar="N",
    help="Pin line-spectrum segments per GPU chunk; requires -p/--perf.",
)
@click.option(
    "--brem-chunk",
    type=_cli_core.POSITIVE_INT,
    default=None,
    metavar="N",
    help="Pin bremsstrahlung segments per GPU chunk; requires -p/--perf.",
)
@click.option(
    "--nsys",
    is_flag=True,
    help=(
        "Capture one uncached Nsight Systems CUDA/NVTX trace of the run (writes a "
        ".nsys-rep next to the perf log); defaults to the profile's full "
        "membership (-m narrows to one member). Requires -p/--perf."
    ),
)
@click.option(
    "--py-spy",
    "py_spy",
    is_flag=True,
    help=(
        "Sample the whole uncached run with py-spy (every thread and worker "
        "process, including idle waits) and write a .py-spy.json speedscope "
        "profile next to the perf log; exclusive with --nsys. Requires -p/--perf."
    ),
)
@click.option(
    "-c",
    "--cpu",
    is_flag=True,
    help=(
        "After the primary run, capture one bounded serial CPU cProfile pass; "
        "implies --perf. Requires -R/--remote."
    ),
)
@click.option(
    "--cpu-only",
    is_flag=True,
    help=(
        "Capture only the bounded serial CPU cProfile pass; starts no primary "
        "GPU/Nsight scan and implies --perf. Requires -R/--remote."
    ),
)
@click.option(
    "--allow-physics-fallback",
    is_flag=True,
    help="Allow missing BremsLib tables to select EEDL for a local sweep; record the substitution.",
)
@click.option(
    "--no-cache",
    is_flag=True,
    help=(
        "Neither read nor write the shared per-case checkpoint cache: a "
        "run that recomputes every case but still writes campaign checkpoints. "
        "Use --ephemeral for no checkpoint or observation-store I/O."
    ),
)
@click.option(
    "--recompute",
    is_flag=True,
    help=(
        "Ignore cached cases and recompute fresh, but repopulate the shared "
        "per-case cache with the results. Remote chunks resume this fresh run "
        "after its first slice."
    ),
)
@click.option(
    "--trajectories",
    type=_TrajectoryPath(file_okay=False, path_type=Path),
    default=None,
    is_flag=False,
    flag_value=_BARE_TRAJECTORIES,
    callback=_trajectories_dir,
    metavar="[DIR]",
    help=(
        "Opt in to saving each transported case's full electron-transport result "
        "as HDF5 under DIR/<stem>/ (bare flag: pyrite-output/trajectories). "
        "With --remote, DIR is on the host, relative to its checkout; captures stay "
        "remote until `pyrite remote trajectories pull`. Put PROFILE before a bare "
        "--trajectories, or use --trajectories=DIR. Files can "
        "be much larger than checkpoints; cached cases are not re-transported (use "
        "--recompute to capture them)."
    ),
)
@click.option(
    "--overwrite-trajectories",
    is_flag=True,
    help="Replace existing trajectory files for cases this run transports; requires --trajectories.",
)
@click.option(
    "--trajectory-storage",
    type=click.Choice(("compact", "throughput")),
    default=None,
    help="Capture storage: compact (default, LZF) or throughput (uncompressed); requires --trajectories.",
)
@click.option("--progress-file", type=click.Path(path_type=Path), default=None, hidden=True)
@click.option("--resume-checkpoint", is_flag=True, hidden=True)
@click.option(
    "--progress-phase",
    type=click.Choice(("primary", "cpu"), case_sensitive=True),
    default=None,
    hidden=True,
)
@click.option("--no-progress", is_flag=True, help="Disable progress bars/dashboard.")
@click.option("-v", "--verbose", count=True, help="Increase dashboard detail.")
@click.option("--no-sync", is_flag=True, help="With -R/--remote, skip code upload.")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Preview remote submission or inspect a local --cherenkov campaign without running it.",
)
@click.option(
    "--deployment",
    metavar="SHA12",
    help="With --remote, use an existing pinned deployment and skip code upload.",
)
@_photon_aperture.photon_options
@remote_option
@click.option("--wait", is_flag=True, help="Wait for remote completion and pull results.")
@click.option("--detach", is_flag=True, help="Return after remote submission.")
@click.option(
    "--chunk-minutes",
    type=_cli_core.NONNEGATIVE_FLOAT,
    default=None,
    metavar="MINUTES",
    help=(
        "With -R/--remote, self-resubmitting SLURM slice length; defaults to 60, "
        "or 0 (one unchunked allocation) for profiling captures."
    ),
)
@click.pass_context
@_cli_core.output_option(wide=True)
def _command(ctx, **options):
    """Click entry point for the staged root migration."""
    if options.get("cherenkov") is not None:
        return _run_cherenkov(ctx, options)
    overrides = _photon_aperture.photon_overrides(options)
    if overrides.get("source") == "none" and len(overrides) > 1:
        raise click.UsageError("--photon-source none cannot be combined with other photon options")
    resolved_profile = _resolve_current_profile(options["catalog_profile"])
    if _photon_aperture.selected_profile(resolved_profile.value, overrides):
        _implicit_defaults.require_explicit_profile(resolved_profile)
        return _run_photon_aperture(ctx, options, resolved_profile.value, overrides)
    _check_ordinary_run_options(options)
    if options["ephemeral"]:
        return _run_ephemeral(ctx, options)
    options["catalog_profile"] = resolved_profile.value
    _check_mode_combinations(ctx, options)
    _implicit_defaults.require_explicit_profile(resolved_profile)
    if options["remote_target"] is not None or options["nsys"]:
        _refuse_unstaged_gdf_beam(options["catalog_profile"])
    if options["remote_target"] is not None:
        return _run_remote(ctx, options)
    if resolved_profile is not None:
        _implicit_defaults.require_explicit_instrument(options["catalog_profile"])
    return _run_local(options)


def _check_ordinary_run_options(options):
    if not options["ephemeral"] and (
        options["detector_id"] is not None or options["output_file"] is not None
    ):
        raise click.UsageError("--detector/--output-file require --ephemeral")
    if options["execution_config"] is not None and options["execution"] is None:
        raise click.UsageError("--execution-config requires --execution NAME")
    if options["execution_plan"] and options["execution"] is None:
        raise click.UsageError("--execution-plan requires --execution NAME")
    if options["execution_plan"] and options["json_output"]:
        raise click.UsageError("--execution-plan has its own JSON output; omit --json")
    if options["execution"] is not None and (
        options["ephemeral"] or options["remote_target"] is not None
    ):
        raise click.UsageError(
            "--execution is for ordinary sweeps; it cannot be combined with "
            "--ephemeral or -R/--remote"
        )


# Parameter sources that count toward the singleton option allow-list.
# Other combination checks read COMMANDLINE only.
_USER_PARAMETER_SOURCES = frozenset(
    {
        click.core.ParameterSource.COMMANDLINE,
        click.core.ParameterSource.ENVIRONMENT,
        click.core.ParameterSource.DEFAULT_MAP,
    }
)
_EPHEMERAL_PARAMETER_NAMES = frozenset(
    {
        "catalog_profile",
        "material",
        "ephemeral",
        "detector_id",
        "output_file",
        "json_output",
        "no_progress",
        "verbose",
        "photon_source",
    }
)
_LOCAL_ONLY_PARAMETER_FLAGS = {
    "n_families": "--n-families",
    "checkpoint_dir": "--checkpoint-dir",
    "max_minutes": "--max-minutes",
    "performance_profile": "--performance-profile",
    "performance_dir": "--performance-dir",
    "progress_file": "--progress-file",
    "progress_phase": "--progress-phase",
    "no_progress": "--no-progress",
    "verbose": "--verbose",
}


def _explicit_flags(ctx, parameter_flags):
    """Flags in ``parameter_flags`` given on the command line, in table order."""
    return [
        flag
        for parameter, flag in parameter_flags.items()
        if ctx.get_parameter_source(parameter) is click.core.ParameterSource.COMMANDLINE
    ]


def _resolve_current_profile(catalog_profile):
    try:
        return _cli_config.resolve("profile.current", catalog_profile)
    except _cli_config.ConfigError as exc:
        raise _cli_core.CLIError(str(exc)) from exc


def _run_ephemeral(ctx, options):
    """``--ephemeral``: one local pixel scene through the simulate pipeline."""
    from ._simulation import execute_simulation, resolve_scene, simulation_usage_error

    # output_option returns a bool; Click retains the original human format
    # in its metadata so wide output can share the simulate presentation.
    output_format = (
        "json" if options["json_output"] else ctx.meta.get("pyrite.output_format", "table")
    )
    incompatible = [
        parameter.opts[0]
        for parameter in ctx.command.params
        if parameter.name not in _EPHEMERAL_PARAMETER_NAMES
        and ctx.get_parameter_source(parameter.name) in _USER_PARAMETER_SOURCES
    ]
    if incompatible:
        simulation_usage_error(
            "--ephemeral does not support option(s): " + ", ".join(incompatible), output_format
        )
    if options["material"] is None:
        simulation_usage_error("--ephemeral requires -m/--material MATERIAL", output_format)
    resolved = _resolve_current_profile(options["catalog_profile"])
    if (error := _implicit_defaults.implicit_profile_error(resolved)) is not None:
        simulation_usage_error(error, output_format)

    def resolver(document, material, profile_name, detector_id):
        return resolve_scene(
            document, material, profile_name, detector_id, command_name="run --ephemeral"
        )

    return execute_simulation(
        options["material"],
        resolved.value,
        options["detector_id"],
        output_format,
        options["output_file"],
        resolver=resolver,
        usage_errors=True,
    )


def _run_photon_aperture(ctx, options, profile, overrides):
    from ._simulation import simulation_usage_error

    output_format = "json" if options["json_output"] else "table"
    allowed = _EPHEMERAL_PARAMETER_NAMES | set(_photon_aperture._OPTION_NAMES)
    if not options["ephemeral"]:
        allowed = allowed | {"checkpoint_dir"}
    incompatible = [
        parameter.opts[0]
        for parameter in ctx.command.params
        if parameter.name not in allowed
        and ctx.get_parameter_source(parameter.name) in _USER_PARAMETER_SOURCES
    ]
    if incompatible or options.get("perf"):
        flags = ", ".join(incompatible) or "performance profiling"
        simulation_usage_error(
            f"photon transport requires a local singleton run; remove {flags}",
            output_format,
            schema=_photon_aperture.RUN_SCHEMA,
        )
    return _photon_aperture.run_aperture(options, profile, overrides, output_format)


def _run_cherenkov(ctx, options):
    from . import _cherenkov

    remote = options["remote_target"] is not None
    explicit = {
        parameter.name: parameter.opts[-1] if isinstance(parameter, click.Option) else "PROFILE"
        for parameter in ctx.command.params
        if ctx.get_parameter_source(parameter.name) in _USER_PARAMETER_SOURCES
    }
    try:
        _check_mode_combinations(ctx, options)
        _cherenkov.check_options(explicit, remote, ctx.meta.get("pyrite.output_format"))
    except click.UsageError as exc:
        _cherenkov.usage_error(exc.format_message(), options["json_output"])
    plan = _cherenkov.resolve(options["cherenkov"], options["json_output"])
    if remote:
        from subprocess import SubprocessError

        try:
            return _run_remote(ctx, options, optical=plan)
        except (OSError, RuntimeError, SubprocessError) as exc:
            raise _cli_core.CLIError(str(exc)) from None
    if str(options["trajectories"]) == _BARE_TRAJECTORIES:
        options["trajectories"] = output_dir("trajectories")
    cache = _cache_gates(options["no_cache"], options["recompute"], None)
    return _cherenkov.run_local(plan, options, cache)


def _check_remote_only_flags(options):
    remote = options["remote_target"] is not None
    if options["wait"] and options["detach"]:
        raise click.UsageError("--wait and --detach are mutually exclusive")
    if not remote and (options["wait"] or options["detach"]):
        raise click.UsageError("--wait/--detach require -R/--remote")
    if not remote and (options["no_sync"] or options["dry_run"]):
        if not options.get("cherenkov"):
            raise click.UsageError("--no-sync/--dry-run require -R/--remote")
        if options["no_sync"]:
            raise click.UsageError("--no-sync requires -R/--remote")
    if options["deployment"] is not None:
        if not remote:
            raise click.UsageError("--deployment requires -R/--remote")
        if re.fullmatch(r"[0-9a-f]{12}", options["deployment"]) is None:
            raise click.BadParameter(
                "expected 12 lowercase hexadecimal digits", param_hint="--deployment"
            )
    if not remote and (options["cpu"] or options["cpu_only"]):
        raise click.UsageError("--cpu/--cpu-only require -R/--remote")
    if not remote and options["chunk_minutes"] is not None:
        raise click.UsageError("--chunk-minutes requires -R/--remote")


def _check_mode_combinations(ctx, options):
    """Refuse option pairs invalid in every non-ephemeral mode, before any I/O."""
    _check_remote_only_flags(options)
    if options["no_cache"] and options["recompute"]:
        raise click.UsageError("--no-cache and --recompute are mutually exclusive")
    if options["resume_checkpoint"] and not options["recompute"]:
        raise click.UsageError("--resume-checkpoint requires --recompute")
    if options["py_spy"] and options["nsys"]:
        raise click.UsageError("--py-spy and --nsys are mutually exclusive")
    if options["overwrite_trajectories"] and options["trajectories"] is None:
        raise click.UsageError("--overwrite-trajectories requires --trajectories")
    if options["trajectory_storage"] is not None and options["trajectories"] is None:
        raise click.UsageError("--trajectory-storage requires --trajectories")


def _remote_host(remote_target):
    return None if remote_target == "__configured__" else remote_target


def _refuse_unstaged_gdf_beam(catalog_profile):
    from ...campaign.config import _catalog

    beam_fields = _catalog(catalog_profile).profile_beam(catalog_profile)
    if beam_fields is not None and beam_fields.get("source") == "gpt_gdf":
        raise click.UsageError(
            "gpt_gdf beams require a local run without --nsys; external GDF file staging is unsupported"
        )


_REMOTE_START_PARAMETER_NAMES = (
    "allow_physics_fallback",
    "catalog_profile",
    "material",
    "quick",
    "workers",
    "perf",
    "performance_interval",
    "spec_chunk",
    "brem_chunk",
    "nsys",
    "py_spy",
    "cpu",
    "cpu_only",
    "no_cache",
    "recompute",
    "no_sync",
    "dry_run",
)


def _run_remote(ctx, options, *, optical=None):
    """``-R/--remote``: hand the run to ``pyrite remote start`` on the target."""
    if options["json_output"]:
        raise click.UsageError("remote run does not yet support --output json")
    explicit_local = _explicit_flags(ctx, _LOCAL_ONLY_PARAMETER_FLAGS)
    if explicit_local:
        raise click.UsageError(
            f"remote run does not support local-only option(s): {', '.join(explicit_local)}"
        )
    from ...remote import config as remote_config
    from . import remote as remote_cli

    trajectories = options["trajectories"]
    if str(trajectories) == _BARE_TRAJECTORIES:
        trajectories = "pyrite-output/trajectories"
    from contextlib import ExitStack

    from ...remote._deployments import preflight_command, use_pinned
    from ...remote.transport import _ssh_capture

    with ExitStack() as scope:
        scope.enter_context(
            remote_config.override_remote_host(_remote_host(options["remote_target"]))
        )
        if options["deployment"] is not None:
            scope.enter_context(use_pinned(options["deployment"]))
            options["no_sync"] = True
            if not options["dry_run"]:
                _ssh_capture(preflight_command())
        if optical is not None:
            from ...remote.cherenkov import submit_cherenkov

            return submit_cherenkov(
                optical.request,
                optical.identity,
                no_sync=options["no_sync"],
                dry_run=options["dry_run"],
                detach=options["detach"],
                recompute=options["recompute"],
                no_cache=options["no_cache"],
                trajectories=trajectories,
                overwrite_trajectories=options["overwrite_trajectories"],
                trajectory_storage=options["trajectory_storage"],
            )
        return ctx.invoke(
            remote_cli.start_command,
            **{name: options[name] for name in _REMOTE_START_PARAMETER_NAMES},
            headless=options["detach"],
            no_pull=False,
            chunk_minutes=options["chunk_minutes"],
            trajectories=trajectories,
            overwrite_trajectories=options["overwrite_trajectories"],
            trajectory_storage=options["trajectory_storage"],
            # Forwarded only when given, so the box-side scan default applies otherwise.
            max_case_failures=(
                options["max_case_failures"]
                if ctx.get_parameter_source("max_case_failures")
                is click.core.ParameterSource.COMMANDLINE
                else None
            ),
        )


def _local_performance_profile(options):
    """Resolve -p/--perf sugar and refuse perf-only options without a profile."""
    performance_profile = options["performance_profile"]
    if options["perf"] and performance_profile is None:
        # -p is sugar for --performance-profile PROFILE: profile the positional
        # profile's full membership (or one member when -m is given).
        performance_profile = options["catalog_profile"]
    if performance_profile is not None:
        return performance_profile
    if options["performance_interval"] != 5.0:
        raise click.UsageError("--perf-interval requires -p/--perf")
    if options["spec_chunk"] is not None or options["brem_chunk"] is not None:
        raise click.UsageError("--cxr-chunk/--brem-chunk require -p/--perf")
    if options["nsys"]:
        raise click.UsageError("--nsys requires -p/--perf")
    if options["py_spy"]:
        raise click.UsageError("--py-spy requires -p/--perf")
    return None


def _cache_gates(no_cache, recompute, performance_profile):
    """Shared per-case cache gates (see run_sweep's content-addressable store).

    default -> read + write; --recompute -> skip read, still repopulate
    (write); --no-cache -> neither read nor write (ephemeral). A -p/--perf run
    defaults to --no-cache semantics so it measures real compute and never
    pollutes the shared store with a measurement run; an explicit
    --no-cache/--recompute on the same line wins (explicit beats the perf
    default).
    """
    perf_no_cache = performance_profile is not None and not (no_cache or recompute)
    cache_read = not (no_cache or recompute or perf_no_cache)
    cache_write = not (no_cache or perf_no_cache)
    return cache_read, cache_write


_PROFILER_REEXEC_PARAMETER_NAMES = (
    "catalog_profile",
    "material",
    "performance_dir",
    "performance_interval",
    "workers",
    "quick",
    "n_families",
    "max_minutes",
    "no_cache",
    "recompute",
)
_LOCAL_RUN_PARAMETER_NAMES = (
    "allow_physics_fallback",
    "material",
    "workers",
    "catalog_profile",
    "quick",
    "n_families",
    "checkpoint_dir",
    "max_minutes",
    "max_case_failures",
    "performance_dir",
    "performance_interval",
    "progress_file",
    "no_progress",
)


def _run_local(options):
    """Local sweep, optionally re-executed under Nsight Systems or py-spy."""
    if options["allow_physics_fallback"] and (options["nsys"] or options["py_spy"]):
        raise click.UsageError(
            "--allow-physics-fallback cannot be combined with --nsys/--py-spy yet"
        )
    performance_profile = _local_performance_profile(options)
    cache_read, cache_write = _cache_gates(
        options["no_cache"], options["recompute"], performance_profile
    )
    # Pin the GPU spectrum/brem chunk before the runtime import so the main
    # process and every spawned transport worker (env inherited on spawn/
    # forkserver) read it. Mirrors the remote job script's `export
    # PYRITE_MC_CXR_CHUNK` / `PYRITE_MC_BREM_CHUNK`.
    if options["spec_chunk"] is not None:
        set_canonical_env("PYRITE_MC_CXR_CHUNK", str(options["spec_chunk"]))
    if options["brem_chunk"] is not None:
        set_canonical_env("PYRITE_MC_BREM_CHUNK", str(options["brem_chunk"]))
    reexec = (
        _scan._reexec_under_nsys
        if options["nsys"]
        else _scan._reexec_under_py_spy
        if options["py_spy"]
        else None
    )
    if reexec is not None and options["execution"] is not None:
        raise click.UsageError("--execution cannot be combined with profiling re-execution")
    if reexec is not None:
        reexec(
            performance_profile=performance_profile,
            **{name: options[name] for name in _PROFILER_REEXEC_PARAMETER_NAMES},
        )
        return None  # os.execvp already replaced the process; defensive.
    trajectories = options["trajectories"]
    if str(trajectories) == _BARE_TRAJECTORIES:
        trajectories = output_dir("trajectories")
    # Trajectory capture is opt-in; ordinary runs keep their exact arguments.
    capture = (
        {}
        if trajectories is None
        else {
            "trajectories": trajectories,
            "overwrite_trajectories": options["overwrite_trajectories"],
            **(
                {"trajectory_storage": options["trajectory_storage"]}
                if options["trajectory_storage"] is not None
                else {}
            ),
        }
    )
    execution = (
        {}
        if options["execution"] is None
        else {name: options[name] for name in ("execution", "execution_config", "execution_plan")}
    )
    resolved_profile = _scan._resolve_catalog_profile(
        options["catalog_profile"], performance_profile
    )
    _scan.resolve_profile_materials(resolved_profile, options["material"])
    progress_phase = options["progress_phase"]
    run_kwargs = {
        **{name: options[name] for name in _LOCAL_RUN_PARAMETER_NAMES},
        "all": False,
        "beam_uvw": None,
        "performance_profile": performance_profile,
        "cache_read": cache_read,
        "cache_write": cache_write,
        "resume_checkpoint": any((options["resume_checkpoint"], cache_read)),
        **({"progress_phase": progress_phase} if progress_phase is not None else {}),
        **capture,
        **execution,
    }
    if options["json_output"]:
        return _cli_core.invoke_legacy(_scan._run_json, **run_kwargs)
    return _cli_core.invoke_legacy(_scan.run, verbose=options["verbose"], **run_kwargs)


_PERF_PARAMETER_NAMES = frozenset(
    {
        "perf",
        "performance_profile",
        "performance_dir",
        "performance_interval",
        "spec_chunk",
        "brem_chunk",
        "nsys",
        "py_spy",
        "cpu",
        "cpu_only",
    }
)


def _derived_command(name, *, excluded, implied, help):
    """Build a public command view over the shared run implementation."""
    params = []
    for parameter in _command.params:
        if parameter.name in excluded or (
            isinstance(parameter, RetiredOption) and parameter.canonical_dest in excluded
        ):
            continue
        cloned = copy.copy(parameter)
        if name == "perf" and isinstance(cloned, click.Option):
            if cloned.name == "dry_run":
                cloned.help = "With -R/--remote, print submission preview only."
            elif cloned.name == "performance_dir":
                cloned.hidden = False
                cloned.help = "Write local telemetry below DIR."
            elif cloned.name == "performance_interval":
                cloned.help = "Performance-telemetry sampling interval."
            elif cloned.name == "spec_chunk":
                cloned.help = "Pin line-spectrum segments per GPU chunk."
            elif cloned.name == "brem_chunk":
                cloned.help = "Pin bremsstrahlung segments per GPU chunk."
            elif cloned.name == "nsys":
                cloned.help = (
                    "Capture one uncached Nsight Systems CUDA/NVTX trace of the run "
                    "(writes a .nsys-rep next to the perf log)."
                )
            elif cloned.name == "py_spy":
                cloned.help = (
                    "Sample the whole uncached run with py-spy (every thread and "
                    "worker process, including idle waits) and write a .py-spy.json "
                    "speedscope profile next to the perf log; exclusive with --nsys."
                )
            elif cloned.name == "cpu":
                cloned.help = (
                    "After the primary run, capture one bounded serial CPU cProfile "
                    "pass; requires -R/--remote."
                )
            elif cloned.name == "cpu_only":
                cloned.help = (
                    "Capture only the bounded serial CPU cProfile pass; starts no "
                    "primary GPU/Nsight scan and requires -R/--remote."
                )
        params.append(cloned)

    command_callback = _command.callback
    assert command_callback is not None

    def callback(**kwargs):
        return command_callback(**implied, **kwargs)

    return click.Command(
        name,
        params=params,
        callback=callback,
        help=help,
        context_settings={"help_option_names": ["-h", "--help"]},
    )


command = _derived_command(
    "run",
    excluded=_PERF_PARAMETER_NAMES,
    implied={
        "perf": False,
        "performance_profile": None,
        "performance_dir": None,
        "performance_interval": 5.0,
        "spec_chunk": None,
        "brem_chunk": None,
        "nsys": False,
        "py_spy": False,
        "cpu": False,
        "cpu_only": False,
    },
    help=_command.help,
)

performance_command = _derived_command(
    "perf",
    excluded={
        "perf",
        "cherenkov",
        "performance_profile",
        "trajectories",
        "overwrite_trajectories",
        "trajectory_storage",
        "ephemeral",
        "detector_id",
        "output_file",
        *_photon_aperture._OPTION_NAMES,
    },
    implied={
        "perf": True,
        "ephemeral": False,
        "detector_id": None,
        "output_file": None,
        "trajectories": None,
        "overwrite_trajectories": False,
        "trajectory_storage": None,
        "performance_profile": None,
    },
    help=(
        "Measure a catalog profile's MC sweeps and write performance telemetry.\n\n"
        "PROFILE defaults to the current configured profile. Use -m/--material "
        "to measure one member; otherwise the full resolved membership is measured. "
        "Runs omit shared-cache reads and writes unless --recompute is explicit."
    ),
)
# `pyrite-dev perf` runs this command as its own program root, so deprecation
# lookups need the prefix the relocated root cannot infer.
performance_command.deprecation_prefix = "pyrite-dev perf"  # type: ignore[attr-defined]
