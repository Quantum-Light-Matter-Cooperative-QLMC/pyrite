"""Headless CXR scan runner (the library twin of ``src/pyrite/apps/scan_app.py``).

Runs the Monte-Carlo CXR parameter sweep for one material and writes the
per-material component checkpoint (``checkpoints/<material>/``). Use this to run sweeps
non-interactively -- in particular over SSH on the GPU box; see pyrite.remote,
which drives this and pulls the checkpoint back so interactive analysis and
static-HTML export can stay on the laptop.

    pyrite run standard               # standard profile membership
    pyrite run sub_100keV             # named profile membership
    pyrite run standard -m mose2      # one standard-profile member
    pyrite run standard -m mose2 --quick
    pyrite run standard -m mose2 --workers 0

(equivalently ``python -m pyrite._entry.scan standard -m mose2`` via the
module shim).

The ``if __name__ == "__main__"`` guard on the entry point is REQUIRED, not
stylistic: run_cases farms the electron transport out to a process pool, and the
default start method is 'spawn' on Windows and -- as of Python 3.14 --
'forkserver' on Linux. BOTH re-import the entry module in every worker, so without
the guard the sweep relaunches itself recursively (a process-spawn cascade that
surfaces as a forkserver ConnectionResetError). Inside the guard the re-import is
a harmless no-op.
"""

import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from contextlib import redirect_stderr, redirect_stdout
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

import click

from .._catalog_keys import material_keys
from .._physics_fallback import PhysicsFallbackWarning, fallback_cases
from .._progress import (  # noqa: F401  (re-exported: progress helpers' historical scan import path)
    _SWEEP_LOG,
    _ProgressTimer,
    _write_progress_record,
    sweep_message,
)
from .._util.env import GENERATED_INVOCATION_ENV, set_canonical_env
from ..console import dashboard as _dashboard
from ..console import json as cli_json
from ..console import output as _cli_core
from ..console.outputs import output_dir
from ._case_failures import CaseFailuresError
from ._material_progress import MaterialProgress, start_performance_logger

# Lazy runtime bindings keep help fast while preserving monkeypatchable module
# seams used by focused driver tests.
default_settings = None
format_penetration_watchdog_summary = None
gate_cases_by_penetration = None
material_sweep = None
run_sweep = None
build_cases = None
case_cost = None


def _load_runtime() -> None:
    global default_settings
    global format_penetration_watchdog_summary
    global gate_cases_by_penetration
    global material_sweep
    global run_sweep
    global build_cases
    global case_cost

    from .. import api as api_module
    from ..campaign import config as config_module
    from ..campaign import sweep as sweep_module
    from . import run as run_module

    default_settings = default_settings or config_module.default_settings
    format_penetration_watchdog_summary = (
        format_penetration_watchdog_summary or config_module.format_penetration_watchdog_summary
    )
    gate_cases_by_penetration = gate_cases_by_penetration or config_module.gate_cases_by_penetration
    material_sweep = material_sweep or config_module.material_sweep
    run_sweep = run_sweep or run_module.run_sweep
    build_cases = build_cases or api_module.build_configured_cases
    case_cost = case_cost or sweep_module.case_cost


def _local_probe():
    fields = []
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                parts = out.split("\n")[0].split(",")
                if len(parts) == 3:
                    gpu = float(parts[0])
                    vram_used = float(parts[1])
                    vram_total = float(parts[2])
                    vram_pct = 100.0 * vram_used / vram_total if vram_total > 0 else 0.0
                    fields.extend(
                        [
                            f"gpu_percent={gpu:.1f}",
                            f"vram_used_mib={vram_used:.0f}",
                            f"vram_total_mib={vram_total:.0f}",
                            f"vram_percent={vram_pct:.1f}",
                        ]
                    )
        except Exception:
            pass
    return "|".join(fields)


def _local_snapshot(record):
    """Advance the displayed clock without sampling unfinished work for ETA."""
    snapshot = record.copy()
    sampled_at = snapshot.pop("_sampled_at", None)
    if sampled_at is not None and snapshot["state"] == "running":
        snapshot["active_compute_seconds"] += max(0.0, time.monotonic() - sampled_at)
    return json.dumps(snapshot)


def _build_sections(args, materials, job_records, detail):
    quick = bool(getattr(args, "quick", False))
    meta = [
        f"kind: {'quick' if quick else 'material-sweep'}",
        f"quick: {quick}",
        f"materials: {' '.join(materials)}",
        "job: local",
    ]
    if getattr(args, "workers", None) is not None:
        meta.append(f"workers: {args.workers}")
    if getattr(args, "max_minutes", None) is not None:
        meta.append(f"slice_minutes: {args.max_minutes}")
    if getattr(args, "catalog_profile", None) is not None:
        meta.append(f"profile: {args.catalog_profile}")
    if getattr(args, "execution", None) is not None:
        meta.append(f"execution: {args.execution}")

    slurm_job = os.environ.get("SLURM_JOB_ID")
    if slurm_job:
        meta.append(f"slurm_job_id: {slurm_job}")

    sections = {"META": "\n".join(meta), "STATE": "running"}
    if detail >= 2:
        sections["RESOURCES"] = _local_probe()
        sections["LOG"] = "\n".join(tuple(getattr(args, "_sweep_log", ())))

    if slurm_job and shutil.which("squeue"):
        try:
            sq = subprocess.check_output(
                ["squeue", "-j", slurm_job, "-o", "%i|%T|%P|%M|%L|%D|%r", "--noheader"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
            if sq:
                parts = sq.split("|")
                if len(parts) >= 7:
                    sections["SQUEUE"] = (
                        f"job_id={parts[0]}|state={parts[1]}|partition={parts[2]}|elapsed={parts[3]}|left={parts[4]}|nodes={parts[5]}|reason={parts[6]}"
                    )
        except Exception:
            pass

    if job_records:
        sections["PROGRESS"] = "\n".join(map(_local_snapshot, tuple(job_records.values())))

    return sections


def _dashboard_loop(args, materials, job_records, detail, stop):
    keys = _dashboard.KeyListener()
    view = _dashboard.LiveView()
    frozen = False
    try:
        while not stop.is_set():
            was_frozen = frozen
            for key in keys.poll():
                key = key.lower()
                if key == "f":
                    frozen = not frozen
                elif not frozen:
                    view.key(key)
                    if key == "v":
                        detail = (detail + 1) % 3
            if not frozen or not was_frozen:
                sections = _build_sections(args, materials, job_records, detail)
                hint = "Ctrl+C interrupts"
                if keys.active:
                    controls = (
                        "DISPLAY FROZEN · f resumes" if frozen else "v detail · f freeze/copy"
                    )
                    hint = f"{controls} · {hint}"
                frame = view.frame(
                    sections,
                    detail,
                    hint,
                    keys_active=keys.active,
                    role="warning" if frozen else "inactive",
                )
                _dashboard.render_frame(frame, tty=True)
            stop.wait(1.0)
    finally:
        keys.stop()


def validate_materials(materials: list[str]) -> None:
    """Reject runnable selections that are absent from the material catalog."""
    valid_materials = material_keys()
    unknown = [material for material in materials if material not in valid_materials]
    if unknown:
        raise SystemExit(f"unknown material(s): {', '.join(unknown)}")


def _profiled_child_command(
    *,
    catalog_profile,
    material,
    performance_profile,
    performance_dir,
    performance_interval,
    workers,
    quick,
    n_families,
    max_minutes=None,
    no_cache=False,
    recompute=False,
    checkpoint_subdir="nsys-checkpoints",
):
    """The ``python -m pyrite._dev perf`` child a local profiler wraps, and its
    output stem.

    The child re-runs this same command WITHOUT the profiler flag (so it cannot
    recurse), against an isolated, always-uncached checkpoint dir so the capture
    covers real work rather than a fast checkpoint resume. ``material`` is
    optional: when omitted the capture covers the profile's full membership and
    the output/checkpoint stem falls back to the profile name."""
    perf_root = Path(performance_dir) if performance_dir is not None else output_dir("performance")
    stem = material if material is not None else performance_profile
    trace_base = perf_root / performance_profile / stem
    checkpoint_root = (
        perf_root if performance_dir is not None else output_dir("checkpoints") / "performance"
    )
    checkpoint_dir = checkpoint_root / performance_profile / checkpoint_subdir / stem
    child = [
        sys.executable,
        "-m",
        "pyrite._dev",
        "perf",
        catalog_profile,
    ]
    if material is not None:
        child += ["-m", material]
    if performance_dir is not None:
        child += ["--performance-dir", str(performance_dir)]
    if performance_interval != 5.0:
        child += ["--perf-interval", f"{performance_interval:g}"]
    if workers is not None:
        child += ["--workers", str(workers)]
    if quick:
        child += ["--quick"]
    if n_families is not None:
        child += ["--n-families", str(n_families)]
    if max_minutes is not None:
        child += ["--max-minutes", f"{max_minutes:g}"]
    if no_cache:
        child += ["--no-cache"]
    elif recompute:
        child += ["--recompute"]
    child += ["--checkpoint-dir", str(checkpoint_dir)]
    return child, trace_base


def _nsys_reexec_command(
    *,
    catalog_profile,
    material,
    performance_profile,
    performance_dir,
    performance_interval,
    workers,
    quick,
    n_families,
    max_minutes=None,
    no_cache=False,
    recompute=False,
):
    """Build the ``nsys profile ... python -m pyrite._dev perf`` argv and the
    trace-output stem for a local ``--nsys`` capture.

    Pure (no side effects) so the argv/trace contract is unit-testable. The
    child is :func:`_profiled_child_command` under PYRITE_MC_NSYS=1, mirroring
    the remote job script's nsys launcher (:mod:`pyrite.remote.scripts`)."""
    child, trace_base = _profiled_child_command(
        catalog_profile=catalog_profile,
        material=material,
        performance_profile=performance_profile,
        performance_dir=performance_dir,
        performance_interval=performance_interval,
        workers=workers,
        quick=quick,
        n_families=n_families,
        max_minutes=max_minutes,
        no_cache=no_cache,
        recompute=recompute,
    )
    nsys_cmd = [
        "nsys",
        "profile",
        "--trace=cuda,nvtx,osrt",
        "--sample=process-tree",
        "--cpuctxsw=process-tree",
        "--wait=all",
        "--force-overwrite=true",
        f"--output={trace_base}",
    ]
    return [*nsys_cmd, *child], trace_base


def _reexec_under_nsys(**kwargs):
    """Replace this process with the :func:`_nsys_reexec_command` launcher so
    Nsight Systems captures one uncached CUDA/NVTX trace of the run. Sets
    PYRITE_MC_NSYS=1 so the runner emits NVTX ranges in the child. Does not
    return on success (``os.execvp``)."""
    if shutil.which("nsys") is None:
        raise click.UsageError("--nsys requested but the nsys executable is not on PATH")
    argv, trace_base = _nsys_reexec_command(**kwargs)
    trace_base.parent.mkdir(parents=True, exist_ok=True)
    set_canonical_env("PYRITE_MC_NSYS", "1")
    # The parent already warned about any deprecated option it forwards.
    set_canonical_env(GENERATED_INVOCATION_ENV, "1")
    os.execvp(argv[0], argv)


def _py_spy_reexec_command(launcher, **kwargs):
    """Build the ``py-spy record ... -- python -m pyrite._dev perf`` argv, the
    profile output path, and the exit-status file for a local ``--py-spy``
    capture.

    Pure (no side effects) so the argv contract is unit-testable; ``launcher``
    is the py-spy executable argv (:func:`pyrite.perf.py_spy.py_spy_launcher`).
    The child runs through :func:`pyrite.perf.py_spy.main`, which records the
    exit status ``py-spy record --subprocesses`` would otherwise discard."""
    from ..perf.py_spy import (
        PY_SPY_STATUS_SUFFIX,
        PY_SPY_SUFFIX,
        py_spy_record_args,
        status_wrapped,
    )

    child, trace_base = _profiled_child_command(**kwargs, checkpoint_subdir="py-spy-checkpoints")
    output = Path(f"{trace_base}{PY_SPY_SUFFIX}")
    status = Path(f"{trace_base}{PY_SPY_STATUS_SUFFIX}")
    argv = [*launcher, *py_spy_record_args(str(output)), *status_wrapped(str(status), child)]
    return argv, output, status


def _reexec_under_py_spy(**kwargs):
    """Run py-spy sampling a :func:`_profiled_child_command` run, writing a
    speedscope profile next to the perf log, and exit with the child's status."""
    from ..perf.py_spy import py_spy_launcher, read_status

    launcher = py_spy_launcher()
    if launcher is None:
        raise click.UsageError("--py-spy requested but neither py-spy nor pixi is on PATH")
    argv, output, status = _py_spy_reexec_command(launcher, **kwargs)
    output.parent.mkdir(parents=True, exist_ok=True)
    status.unlink(missing_ok=True)
    # The parent already warned about any deprecated option it forwards.
    set_canonical_env(GENERATED_INVOCATION_ENV, "1")
    subprocess.run(argv, check=False)  # noqa: S603 -- argv built above
    raise SystemExit(read_status(status))


def _resolve_catalog_profile(catalog_profile: str, performance_profile: str | None) -> str:
    """Reconcile ``--profile``/``--performance-profile`` into one catalog
    profile name -- the same rule the command's early validation, material
    selection (``_selected``), and per-material settings resolution
    (``_resolved_run``) all need to agree on."""
    if performance_profile is not None:
        if catalog_profile not in ("standard", performance_profile):
            raise click.UsageError(
                "--performance-profile and --profile must name the same catalog profile"
            )
        catalog_profile = performance_profile
    return catalog_profile


def _effective_catalog_profile(args) -> str:
    """``args``-based wrapper around :func:`_resolve_catalog_profile`."""
    return _resolve_catalog_profile(
        getattr(args, "catalog_profile", "standard"),
        getattr(args, "performance_profile", None),
    )


def validate_catalog_profile(
    catalog_profile: str, materials: list[str], *, intersect: bool
) -> list[str]:
    """Validate ``--profile`` (catalog campaign name) against the material
    catalog and reconcile it with an already-selected material list.

    Unknown profile names are always a usage error listing what's available.
    With ``intersect=True`` (``--all``/``-A``), a profile's explicit
    ``materials`` membership list silently narrows the selection -- absent
    membership means every candidate stays. With ``intersect=False`` (an
    explicit MATERIAL/material list), any member outside the profile is a
    hard usage error instead: the user named it, so silently dropping it
    would be a surprise, not a convenience.
    """
    from ..materials import CATALOG

    if catalog_profile not in CATALOG.profile_names:
        available = ", ".join(sorted(CATALOG.profile_names)) or "(none defined)"
        raise click.UsageError(f"unknown profile {catalog_profile!r}; available: {available}")
    membership = CATALOG.profile_materials(catalog_profile)
    if membership is None:
        return materials
    allowed = set(membership)
    if intersect:
        narrowed = [m for m in materials if m in allowed]
        if not narrowed:
            raise click.UsageError(
                f"profile {catalog_profile!r} shares no materials with this selection "
                f"(members: {', '.join(membership)})"
            )
        return narrowed
    non_members = [m for m in materials if m not in allowed]
    if non_members:
        raise click.UsageError(
            f"profile {catalog_profile!r} does not include {', '.join(non_members)} "
            f"(members: {', '.join(membership)})"
        )
    return materials


def resolve_profile_materials(catalog_profile: str, material: str | None = None) -> list[str]:
    """Resolve one run selection from a profile and optional material override.

    Shared boundary contract for local and remote ``pyrite run``: ``-m``
    selects one profile member; omitting it selects the profile's explicit
    ``materials`` membership. A custom profile without an explicit membership
    selects the full catalog; every shipped profile is explicit.
    """
    from ..materials import CATALOG

    validate_catalog_profile(catalog_profile, [], intersect=False)
    if material is not None:
        validate_materials([material])
        materials = validate_catalog_profile(catalog_profile, [material], intersect=False)
    else:
        membership = CATALOG.profile_materials(catalog_profile)
        materials = list(membership) if membership is not None else list(CATALOG.material_keys)
    validate_materials(materials)
    return materials


def _selected(args):
    """Resolve profile-owned membership plus an optional one-material override."""
    catalog_profile = _effective_catalog_profile(args)
    args.high_energy_floor_map = {}
    return resolve_profile_materials(catalog_profile, getattr(args, "material", None))


def run(args):
    materials = _selected(args)
    deadline = None
    if getattr(args, "max_minutes", None) is not None:
        deadline = time.monotonic() + args.max_minutes * 60.0

    job_records = {}
    use_dashboard = (
        not getattr(args, "no_progress", False)
        and not getattr(args, "execution_plan", False)
        and _dashboard.interactive()
    )

    if use_dashboard:
        args._job_records = job_records
        args._phase_summaries = []
        args._result_messages = []
        args._sweep_log = deque(maxlen=12)
        previous = os.environ.get("PYRITE_LOCAL_DASHBOARD")
        set_canonical_env("PYRITE_LOCAL_DASHBOARD", "1")
        detail = getattr(args, "verbose", 0)
        stop = threading.Event()
        # The Click color policy is scoped to the command's context.
        t = threading.Thread(
            target=copy_context().run,
            args=(_dashboard_loop, args, materials, job_records, detail, stop),
            daemon=True,
        )
        t.start()
        log_token = _SWEEP_LOG.set(args._sweep_log)

    state = "failed"
    try:
        incomplete = False
        case_failures = []
        from ..materials import CATALOG, load_material_catalog

        profile = _effective_catalog_profile(args)
        catalog = CATALOG if profile == "standard" else load_material_catalog(profile=profile)
        detector_ids = tuple(catalog.profile_detector_set(profile))
        for material in materials:
            for detector_id in detector_ids:
                args.detector_id = detector_id
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    complete = _run_material(args, material, max_seconds=remaining)
                except CaseFailuresError as error:
                    # Finished cases are saved; carry on with the next material.
                    case_failures.append(f"{material} [{detector_id}]: {error}")
                    continue
                except Exception as error:
                    from ..checkpoints.persistence import _CheckpointIdentityError
                    from ..montecarlo.case import AxialAdmissionError
                    from ..montecarlo.trajectories import TrajectoryArtifactError
                    from ..xsgen._errors import TableNotFoundError

                    if not isinstance(
                        error,
                        (
                            _CheckpointIdentityError,
                            AxialAdmissionError,
                            TrajectoryArtifactError,
                            TableNotFoundError,
                            PhysicsFallbackWarning,
                        ),
                    ):
                        raise
                    raise SystemExit(str(error)) from None
                if not complete:
                    incomplete = True
        if case_failures:
            raise SystemExit("\n".join(case_failures))
        if incomplete:
            state = "paused"
            raise SystemExit(75)  # EX_TEMPFAIL: budget hit, work remains
        state = "done"
    except KeyboardInterrupt:
        state = "cancelled"
        raise
    finally:
        if hasattr(args, "detector_id"):
            del args.detector_id
        if use_dashboard:
            _SWEEP_LOG.reset(log_token)
            stop.set()
            t.join(timeout=2.0)
            if previous is None:
                os.environ.pop("PYRITE_LOCAL_DASHBOARD", None)
            else:
                set_canonical_env("PYRITE_LOCAL_DASHBOARD", previous)
            _print_final_report(args, materials, state)


def _print_final_report(args, materials, state):
    """Leave one full, scrollable report after keyboard polling has stopped."""
    detail = getattr(args, "verbose", 0)
    sections = _build_sections(args, materials, args._job_records, detail)
    sections["STATE"] = state
    frame = _dashboard.style_states(_dashboard.format_job_status(sections, detail))
    _dashboard.render_frame(frame, tty=True)
    for line in args._result_messages:
        print(line)
    for line in args._phase_summaries:
        print(line, file=sys.stderr)


def _run_json(args):
    """Run batch with machine-only output and retain partial material results."""
    materials = _selected(args)
    started = time.monotonic()
    deadline = (
        None if getattr(args, "max_minutes", None) is None else started + args.max_minutes * 60.0
    )
    completed = []
    failed = []
    errors = {}
    resumable = False
    args.no_progress = True
    from ..materials import CATALOG, load_material_catalog

    profile = _effective_catalog_profile(args)
    catalog = CATALOG if profile == "standard" else load_material_catalog(profile=profile)
    detector_ids = tuple(catalog.profile_detector_set(profile))
    checkpoints = []
    try:
        for material in materials:
            material_errors = []
            for detector_id in detector_ids:
                args.detector_id = detector_id
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        complete = _run_material(args, material, max_seconds=remaining)
                    checkpoints.append(
                        os.path.join(args.checkpoint_dir, _checkpoint_stem(args, material))
                    )
                except (Exception, SystemExit) as exc:
                    material_errors.append(f"{detector_id}: {str(exc) or type(exc).__name__}")
                    continue
                if not complete:
                    material_errors.append(f"{detector_id}: resumable work remains")
                    resumable = True
            if material_errors:
                failed.append(material)
                errors[material] = "; ".join(material_errors)
            else:
                completed.append(material)
    finally:
        if hasattr(args, "detector_id"):
            del args.detector_id
    result = cli_json.operation_summary(
        "run",
        materials,
        completed,
        failed_materials=failed,
        checkpoints=checkpoints,
        elapsed_seconds=time.monotonic() - started,
        resumable=resumable,
        material_errors=errors,
    )
    _cli_core.emit_json_result(
        result,
        failure_exit=75
        if resumable and all("resumable work remains" in message for message in errors.values())
        else 1,
    )


def _select_quick_energies(by_energy, e_grid_cxr, *, nominal=(30, 50), count=2):
    """Bounded, deterministic quick beam energies with valid line grids.

    ``--quick`` needs a small representative beam-energy subset whose line grids
    the effective profile/material actually configures, so ``build_cases`` never
    requests an absent per-energy grid. Policy:

    * A fixed ``E_grid_line`` or an absent ``E_grid_line_by_energy`` mapping means
      every beam energy resolves the same grid; keep the historical ``[30, 50]``
      (int literals -- preserves the standard profile's checkpoint identity
      bit-for-bit).
    * Otherwise the valid energies are the mapping's keys. Preserve the nominal
      ``30``/``50`` literals where they are valid, then fill any remaining slots
      with the valid energies nearest the unmet nominal targets (ties break low)
      to keep energy diversity. A profile exposing fewer than ``count`` valid
      energies runs exactly those; an empty mapping falls through to the nominal
      pair so the strict missing-grid error still fires downstream.
    """
    if by_energy is None or e_grid_cxr is not None:
        return list(nominal)
    valid = sorted(float(key) for key in by_energy)
    if not valid:
        return list(nominal)
    valid_set = set(valid)
    chosen = [energy for energy in nominal if float(energy) in valid_set]
    chosen_values = {float(energy) for energy in chosen}
    remaining = [energy for energy in valid if energy not in chosen_values]
    for target in (energy for energy in nominal if float(energy) not in valid_set):
        if len(chosen) >= count or not remaining:
            break
        nearest = min(remaining, key=lambda energy: (abs(energy - target), energy))
        chosen.append(nearest)
        remaining.remove(nearest)
    for energy in remaining:
        if len(chosen) >= count:
            break
        chosen.append(energy)
    return chosen[:count]


def _physics_fallback_identity(requested, resolved, elements, radiative_fallbacks=()):
    """Descriptive provenance for continuum and radiative model fallbacks.

    Case/dataset physics identity is already keyed by the executed models.
    Segment energies and their affected fraction are not known during
    preflight, so they are reported as ``None`` rather than invented.
    """
    events = [{**event, "elements": sorted(set(elements))} for event in radiative_fallbacks]
    if requested not in ("auto", "bremslib") or resolved != "eedl":
        return {"physics_fallbacks": events} if events else {}
    return {
        "physics_fallbacks": [
            {
                "model_requested": "auto (BremsLib)" if requested == "auto" else "bremslib",
                "model_used": "eedl",
                "elements": sorted(set(elements)),
                "energy_span_keV": None,
                "fraction_segments_affected": None,
                "scope": "entire continuum source",
                "reason": "BremsLib tables unavailable",
            },
            *events,
        ]
    }


def _resolved_run(args, material):
    """Resolve settings, sweep, identity, and collision-free checkpoint stem."""
    import numpy as np

    _load_runtime()
    assert default_settings is not None
    assert material_sweep is not None

    catalog_profile = _effective_catalog_profile(args)
    settings = default_settings()
    # Emission (incoherent/coherent/both) is PROFILE-owned -- there is no CLI
    # override flag. A catalog_profile emission key (set via `pyrite profile
    # set/add/remove --emission/--coherent/--incoherent`) overrides the
    # default incoherent emission. settings.emission drives the dataset_identity divergence key and
    # the canonical_full collision guard below, so a coherent/both run never
    # shares the plain incoherent <material> stem.
    from .._config_presets import identity_labels
    from ..materials import CATALOG

    detector_id = getattr(args, "detector_id", None)

    from ..campaign.profiles import profile_run_settings
    from ..quantum._admission import refuse_unverified_axial_settings

    settings = profile_run_settings(settings, catalog_profile, CATALOG)
    settings = replace(
        settings,
        allow_fallback=any(
            (settings.allow_fallback, getattr(args, "allow_physics_fallback", False))
        ),
    )
    refuse_unverified_axial_settings(settings.channeling_model, settings.channeling_axial)
    overrides = {}
    if getattr(args, "quick", False):
        # Resolve quick beam energies from the effective profile/material line
        # grids instead of forcing a fixed [30, 50]: a named profile may own an
        # E_grid_line_by_energy mapping without 50 keV, and build_cases rejects a
        # beam energy with no configured line grid before compute. The probe
        # sweep (same catalog_profile, no beam/tilt overrides) exposes
        # the valid line-grid energies; _select_quick_energies keeps the standard
        # profile's [30, 50] bit-for-bit where both are valid.
        probe = material_sweep(material, catalog_profile=catalog_profile, detector_id=detector_id)
        overrides.update(
            # Start at 5 deg, not 0: tilt=0 is a banned emission geometry
            # (issue_notes.md #1), and build_cases rejects it.
            tilt_deg=np.linspace(5.0, 85.0, 5),
            tilt_azim_deg=np.array([10.0, 30.0]),
            energy_keV=_select_quick_energies(
                probe.energy_bins.cxr_by_energy,
                probe.energy_bins.cxr,
            ),
        )
    if getattr(args, "n_families", None) is not None:
        overrides["n_families"] = args.n_families
    if getattr(args, "beam_uvw", None) is not None:
        overrides["beam_uvw"] = tuple(args.beam_uvw)
    # Beam source and distribution settings are profile-owned.
    sweep = material_sweep(
        material,
        catalog_profile=catalog_profile,
        detector_id=detector_id,
        **overrides,
    )

    # Legacy remote records may carry a high-energy floor. Preserve that private
    # compatibility path while new runs express their energy range through the
    # catalog profile, where it participates directly in dataset identity.
    floor = getattr(args, "high_energy_floor_map", None) or {}
    floor = floor.get(material)
    if floor is not None and not getattr(args, "quick", False):
        from ..campaign.sweep import beam_replace

        energies = np.asarray(sweep.beam.energy_keV, dtype=float)
        kept = energies[energies >= floor]
        if kept.size == 0:
            raise SystemExit(
                f"{material}: no energies >= {floor} keV in its grid (high-energy "
                "floor); lower --high-energy-min-kev or drop this material"
            )
        # Also record in `overrides` (not just apply via `replace` below) so the
        # canonical_full check further down treats a floored grid as a variant,
        # not the plain canonical stem -- otherwise a floored tise2 checkpoint
        # would collide with an unfiltered tise2 full-grid checkpoint.
        overrides["energy_keV"] = kept
        sweep = replace(sweep, beam=beam_replace(sweep.beam, energy_keV=kept))

    from ..campaign.profiles import profile_precision_source

    # The electron-count policy also depends on the material's sweep (count
    # overrides, a GDF beam, a grooved face), so it settles once the sweep does.
    settings = replace(
        settings,
        precision=profile_precision_source(settings, catalog_profile, CATALOG, sweep=sweep)[0],
    )
    from ..campaign.geometry import Stack
    from ..campaign.profiles import (
        canonical_settings,
        dataset_identity,
        detector_variant,
        variant_stem,
    )
    from ..xsgen.sbethe import resolve_catalog_table
    from ..xsgen.store import identity_markers

    target = sweep.target
    assert target is not None
    table_keys = (
        [layer.material for layer in target.layers]
        if isinstance(target, Stack)
        else [target.material]
    )
    tables = [resolve_catalog_table(key) for key in table_keys]
    if settings.elastic_model == "elsepa":
        from ..xsgen.elsepa.catalog import resolve_catalog_tables

        tables.extend(table for key in table_keys for table in resolve_catalog_tables(key))
    from ..xsgen.bremslib.tables import load_bremsstrahlung_tables
    from ..xsgen.elsepa.catalog import catalog_composition

    elements = [element for key in table_keys for element, _ in catalog_composition(key)]
    # Resolve "auto" once, before any transport or checkpoint I/O. Opting in
    # to fallback selects EEDL for the entire run, not per element.
    requested_brem_model = settings.bremsstrahlung_model
    from ..campaign.bremsstrahlung_cases import resolve_run_models

    settings, radiative_fallbacks = resolve_run_models(settings, elements)
    resolved_brem_model = settings.bremsstrahlung_model
    xsgen_tables = identity_markers(tables)
    if settings.bremsstrahlung_model == "bremslib":
        xsgen_tables |= {
            table.key: table.digest for table in load_bremsstrahlung_tables(elements).values()
        }

    if detector_id is None:
        detector_id = next(iter(CATALOG.profile_detector_set(catalog_profile)))
    variant = detector_variant(
        catalog_profile, detector_id, quick=bool(getattr(args, "quick", False))
    )
    named_variant = variant is not None and variant != "quick"
    identity = dataset_identity(
        material,
        settings,
        sweep,
        variant=variant,
        catalog_profile=catalog_profile,
        xsgen_tables=xsgen_tables,
    )
    if named_variant:
        identity["detector_id"] = detector_id
    # Unhashed label: names and definition digests of the resolved presets.
    identity.update(identity_labels(CATALOG, catalog_profile))
    identity.update(
        _physics_fallback_identity(
            requested_brem_model, resolved_brem_model, elements, radiative_fallbacks
        )
    )
    canonical_full = (
        not overrides
        and not getattr(args, "quick", False)
        and not named_variant
        and catalog_profile == "standard"
        and canonical_settings(settings)
    )
    stem = variant_stem(identity, canonical_full=canonical_full)
    if getattr(args, "quick", False) and named_variant:
        stem = f"{material}_quick_{detector_id}"
    return settings, sweep, identity, stem


def _sweep_observation(args, identity, settings, stem, content_key_fn):
    """The profile's counting observation for this sweep, or ``None``.

    Observations for ``<checkpoint_dir>/<stem>`` live in the sibling
    ``observations/<stem>`` store, so a custom checkpoint root keeps both
    together and neither participates in the other's lifecycle.
    """
    from ..campaign.observation import resolve_profile_observation
    from ..materials import CATALOG, load_material_catalog

    profile = str(identity.get("catalog_profile", "standard"))
    catalog = CATALOG if profile == "standard" else load_material_catalog(profile=profile)
    detector_id = getattr(args, "detector_id", None)
    observation = resolve_profile_observation(catalog, profile, detector_id=detector_id)
    if observation is None:
        return None
    from ..api import run_provenance
    from ..montecarlo.runner import cached_case_table_markers
    from ..observations import ObservationStore, SweepObservation

    table_markers = cached_case_table_markers()
    return SweepObservation(
        observation=observation,
        store=ObservationStore(stem, Path(args.checkpoint_dir).resolve().parent / "observations"),
        content_key_fn=content_key_fn,
        emission=settings.emission,
        provenance_fn=lambda case: {
            **run_provenance(case, table_markers(case)),
            **({"detector_id": detector_id} if detector_id is not None else {}),
        },
    )


def _checkpoint_stem(args, material):
    return _resolved_run(args, material)[3]


def _run_material(args, material, max_seconds=None):
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    _load_runtime()
    assert format_penetration_watchdog_summary is not None
    assert gate_cases_by_penetration is not None
    assert run_sweep is not None
    assert build_cases is not None

    settings, sweep, identity, stem = _resolved_run(args, material)

    cases = fallback_cases(
        build_cases(sweep, settings),
        allow=settings.allow_fallback,
        events=identity.get("physics_fallbacks", ()),
    )
    cases, dropped = gate_cases_by_penetration(cases)
    summary = format_penetration_watchdog_summary(dropped, material=material)
    if summary is not None:
        _report_result(args, summary)
    _print_sweep_header(args, material, cases, settings, identity)
    _print_axial_notice(cases)
    if getattr(args, "execution_plan", False):
        from ..execution.inspection import inspect_execution
        from ..execution.profiles import resolve_execution_profile

        selected = resolve_execution_profile(
            args.execution, config_path=getattr(args, "execution_config", None)
        )
        print(json.dumps(inspect_execution(selected, len(cases)), indent=2, sort_keys=True))
        return True  # No checkpoint, manifest, CAS, or worker job is created.

    # Always pass an explicit path named for the catalog material key: run_sweep's
    # default derives the name from the film crystal, which would make a named
    # stack (e.g. mos2-on-sio2-si) clobber/resume the plain film's checkpoint.
    # A --quick smoke test writes to its OWN checkpoint (<material>_quick/), so
    # its coarse off-grid points never contaminate the real per-material sweep.
    ckpt = os.path.join(args.checkpoint_dir, stem)
    results = {}
    progress = MaterialProgress(args, material, len(cases))
    progress.set_checkpoint_stem(stem, args.checkpoint_dir)
    progress.write_started()
    performance_logger = start_performance_logger(
        args,
        material,
        identity=identity,
        stem=stem,
        cases=cases,
        sweep=sweep,
        context=progress.performance_context,
    )
    # Fresh recompute/no-cache/perf invocations skip checkpoint and CAS reads.
    # A later remote recompute slice resumes only this chain's checkpoint;
    # shared-cache reads remain disabled for every slice.
    cache_read = getattr(args, "cache_read", True)
    cache_write = getattr(args, "cache_write", True)
    # Opt-in transport artifacts (issue #159): absent unless --trajectories.
    capture_kw = {}
    if getattr(args, "trajectories", None) is not None:
        from ._trajectory_capture import scan_trajectory_capture

        capture_kw["trajectory_capture"] = scan_trajectory_capture(args, identity, stem, material)
    from ..api import source_content_key_fn
    from ..montecarlo.runner.timing import summary_timing

    content_key_fn = source_content_key_fn()
    try:
        if progress.timer is not None:
            progress.timer.start()
        observation = _sweep_observation(args, identity, settings, stem, content_key_fn)
        execution_kwargs = {}
        selected_execution = getattr(args, "execution", None)
        if selected_execution is not None:
            from ..execution.profiles import build_executor, resolve_execution_profile

            selected = resolve_execution_profile(
                selected_execution, config_path=getattr(args, "execution_config", None)
            )
            if selected.backend in ("slurm", "dask"):
                if deadline is not None:
                    raise ValueError("distributed execution does not support --max-minutes yet")
                if capture_kw:
                    raise ValueError("distributed execution does not support --trajectories yet")
                if performance_logger is not None:
                    raise ValueError(
                        "distributed execution does not support performance profiling yet"
                    )
            executor, artifact_store = build_executor(
                selected,
                case_key=content_key_fn,
                artifact_root=Path(args.checkpoint_dir).resolve(),
            )
            execution_kwargs["executor"] = executor
            if artifact_store is not None:
                execution_kwargs["artifact_store"] = artifact_store
        with progress.log_activity(), summary_timing(performance_logger is None):
            result = run_sweep(
                cases,
                results,
                checkpoint_dir=args.checkpoint_dir,
                checkpoint_path=ckpt,
                max_workers=args.workers,
                resume=getattr(args, "resume_checkpoint", cache_read),
                content_key_fn=content_key_fn,
                cache_read=cache_read,
                cache_write=cache_write,
                progress=progress.show_bars,
                **progress.sweep_callbacks(
                    logged=performance_logger is not None,
                    case_cost_fn=case_cost,
                ),
                deadline=deadline,
                max_seconds=(None if deadline is None else max(0.0, deadline - time.monotonic())),
                dataset_identity=identity,
                metadata_only_complete=True,
                **capture_kw,
                **execution_kwargs,
                observation=observation,
                max_case_failures=_max_case_failures(args, execution_kwargs),
            )
        # run_sweep returns a bool (complete?). Only a bare None -- test doubles
        # that predate the budget feature and don't bother returning anything --
        # is read as complete; every other falsy return fails loud as incomplete.
        complete = True if result is None else bool(result)
        if complete:
            _write_campaign_lock(ckpt, material, identity)
    except BaseException:
        progress.set_state("failed")
        progress.write_failed()
        if performance_logger is not None:
            performance_logger.close("failed")
        raise
    state = "done" if complete else "paused"
    progress.set_state(state)
    if performance_logger is not None:
        performance_logger.close(state)
    progress.finish(state)
    # A complete metadata proof can leave results unloaded. Quiet mode also
    # skips count callbacks, so use run_sweep's completion guarantee.
    n = max(
        len(cases) if complete else 0,
        sum(len(v) for v in results.values()),
        progress.latest_progress["cached_cases"] + progress.latest_progress["completed_new_cases"],
    )
    _report_checkpoint(args, stem, n, complete)
    return complete


def _report_checkpoint(args, stem, count, complete):
    """Keep the result path on stdout after the dashboard's final repaint."""
    status = (
        _cli_core.paint("done", "done")
        if complete
        else _cli_core.paint("paused", "warning") + " (budget)"
    )
    unit = "record" if count == 1 else "records"
    _report_result(args, f"{status} -> {args.checkpoint_dir}/{stem}/ ({count} {unit})")


def _report_result(args, message):
    if hasattr(args, "_result_messages"):
        args._result_messages.append(message)
    else:
        print(message)


def _max_case_failures(args, execution_kwargs):
    """The run's case-failure budget; distributed executors keep their own policy."""
    return 0 if execution_kwargs else getattr(args, "max_case_failures", 0)


def _print_sweep_header(args, material, cases, settings, identity):
    sweep_message(
        f"{material} [{getattr(args, 'detector_id', 'default')}]: {len(cases)} cases across "
        f"{len({c['name'] for c in cases})} configs "
        f"[profile={identity.get('catalog_profile', 'standard')}, "
        f"parameters={identity['parameter_sha256'][:12]}]"
        + (" (quick grid)" if args.quick else "")
        + ("" if settings.emission == "incoherent" else f" ({settings.emission})")
    )
    # read the RESOLVED orientation off the first case, not the Sweep request:
    # HOPG/h-BN hand-pin hkl_list and bypass dominant_reflections entirely, so
    # echoing sweep.n_families would claim a knob that's actually inert for them.
    sweep_message(
        f"crystal orientation: beam_uvw={cases[0]['beam_uvw']} "
        f"hkl_list ({len(cases[0]['hkl_list'])} reflections)={cases[0]['hkl_list']}"
    )


def _print_axial_notice(cases):
    """Warn on stderr that an axial fibre run uses the experimental selector (#994)."""
    keys = sorted(
        {
            str(record.get("case_key"))
            for case in cases
            if isinstance(record := case.get("channeling"), Mapping)
            and record.get("model") == "axial"
        }
    )
    if keys:
        print(
            f"{_cli_core.paint('warning', 'warning')}: experimental axial fibre channeling "
            f"({', '.join(keys)}): on-axis point-source density with the calibrated depth "
            "budget recorded in each case, not detected counts (#994)",
            file=sys.stderr,
        )


def _write_campaign_lock(ckpt, material, identity):
    from ..checkpoints.campaign_lock import write_lock
    from ..materials import CATALOG

    catalog_profile = str(identity.get("catalog_profile", "standard"))
    write_lock(
        ckpt,
        profile=catalog_profile,
        material=material,
        dataset_identity=identity,
        energy_grid_digest=CATALOG.profile_energy_grid_ref(catalog_profile, material),
    )
