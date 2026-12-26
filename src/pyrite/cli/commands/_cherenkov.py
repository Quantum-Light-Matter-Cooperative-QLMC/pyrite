"""CLI boundary for a calibrated, checkpointed optical disk campaign."""

import json
import os
import sys
from collections.abc import Callable
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import click

from ...console import json as cli_json
from ...console.output import CLIError, emit_json, emit_json_result, emit_result, output_option

_RUN = "cxr.run.cherenkov"
_CHECKPOINT = "cxr.checkpoint.cherenkov"
_COMMON = {
    "cherenkov",
    "dry_run",
    "json_output",
    "no_cache",
    "recompute",
    "trajectories",
    "overwrite_trajectories",
    "trajectory_storage",
}
_REMOTE = {"remote_target", "target", "no_sync", "deployment", "wait", "detach"}


def check_options(explicit, remote, output_format):
    allowed = _COMMON | (_REMOTE if remote else {"checkpoint_dir", "progress_file"})
    incompatible = [flag for name, flag in explicit.items() if name not in allowed]
    if incompatible:
        raise click.UsageError("--cherenkov does not support " + ", ".join(incompatible))
    if output_format == "wide" or (remote and output_format == "json"):
        raise click.UsageError(
            "use --output table for remote --cherenkov and table or json for local runs"
        )


def usage_error(message, json_output):
    from ._simulation import simulation_usage_error

    simulation_usage_error(message, "json" if json_output else "table", schema=_RUN)


def _fail(schema, error, json_output):
    if json_output:
        emit_json_result(cli_json.failure(schema, {}, str(error)))
    raise CLIError(str(error)) from None


def _unique_object(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError(f"duplicate JSON key {key!r}")
        row[key] = value
    return row


@dataclass(frozen=True)
class _Campaign:
    request: dict
    cases: list
    content_key: Callable
    identity: dict
    stem: str


def resolve(path, json_output):
    """Resolve the exact request once, before any checkpoint or remote activity."""
    from ...api import source_content_key_fn
    from ...campaign.cherenkov_run import cherenkov_cases, cherenkov_identity
    from ...campaign.profiles import variant_stem

    try:
        with redirect_stdout(sys.stderr):
            request = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
            cases = cherenkov_cases(request)
            key = source_content_key_fn()
            identity = cherenkov_identity(request, cases, key)
            return _Campaign(request, cases, key, identity, variant_stem(identity))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        usage_error(f"--cherenkov {path}: {exc}", json_output)
    except (OSError, RuntimeError) as exc:
        _fail(_RUN, exc, json_output)


def _capture(plan, options):
    from ...montecarlo.trajectories import TrajectoryCapture

    if options["trajectories"] is None:
        return None
    root = Path(options["trajectories"]) / plan.stem
    if os.environ.get("PYRITE_TRAJECTORY_SIZE_REPORT") == "1":
        home = os.environ.get("PYRITE_HOME")
        if not home or not root.resolve().is_relative_to(Path(home).resolve()):
            raise ValueError("trajectory root escapes the remote checkout through a symlink")
    return TrajectoryCapture(
        root=str(root),
        overwrite=options["overwrite_trajectories"],
        storage_policy=options["trajectory_storage"] or "compact",
        provenance={
            "material": "sio2",
            "checkpoint_stem": plan.stem,
            "parameter_sha256": plan.identity["parameter_sha256"],
            "dataset_identity": plan.identity,
        },
    )


def _case_row(case):
    return dict(
        beam_energy_keV=case["E0_keV"],
        seed=case["seed"],
        histories=case["Ne"],
        bunch_charge_pc=case.get("bunch_charge_pc", 1.0),
        rep_rate_hz=case.get("rep_rate_hz"),
    )


def _readout(results):
    from ..._cherenkov_config import Cherenkov
    from ...results import records
    from ...results._optical import validate_optical

    rows: list[dict] = []
    config = None
    for record in records(results):
        case, score = record["case"], record.get("optical")
        validate_optical(case, score, components=record)
        if score is None:
            raise ValueError("checkpoint does not contain an optical measurement")
        if config is None:
            config = Cherenkov.from_record(case["cherenkov"]).to_record()
        elif case["cherenkov"] != config:
            raise ValueError("checkpoint contains different optical configurations")
        optical = {k: v.tolist() if hasattr(v, "tolist") else v for k, v in score.items()}
        rows.append({**_case_row(case), "optical": optical})
    if not rows:
        raise ValueError("checkpoint has no optical records")
    # HDF5 iteration need not preserve the requested energy order.
    return dict(cherenkov=config, records=sorted(rows, key=lambda row: int(row["seed"])))


def _execute(plan, checkpoint, capture, cache, progress_file):
    from ..._backend import BACKEND
    from ...montecarlo.transport.precision import precision_provenance
    from ...runs._material_progress import MaterialProgress
    from ...runs.run import run_sweep

    meter = MaterialProgress(
        SimpleNamespace(progress_file=progress_file, no_progress=True), "sio2", len(plan.cases)
    )
    meter.set_checkpoint_stem(plan.stem, checkpoint.parent)
    computed = 0

    def count(_case):
        nonlocal computed
        computed += 1
        if progress_file is not None:
            meter.note_case(_case)

    results = {}
    read, write = cache
    if capture is not None and not read:
        from ...montecarlo.trajectories import preflight_capture

        # A fresh run restarts the checkpoint before the usual todo check.
        # Refuse a conflicting capture before discarding any existing result.
        preflight_capture(capture, plan.cases, plan.cases)
    meter.write_started()
    try:
        complete = run_sweep(
            plan.cases,
            results,
            checkpoint_path=checkpoint,
            dataset_identity=plan.identity,
            max_workers=0,
            progress=False,
            resume=read,
            cache_read=read,
            cache_write=write,
            content_key_fn=plan.content_key,
            on_case=count,
            on_progress=meter.record_progress,
            on_activity=meter.record_activity if progress_file is not None else None,
            trajectory_capture=capture,
        )
        if not complete:
            raise RuntimeError(f"incomplete optical campaign at {checkpoint}")
        output = dict(
            backend=BACKEND.name,
            transport_precision=precision_provenance(BACKEND.name),
            computed=computed,
            **_readout(results),
        )
    except Exception:
        meter.write_failed()
        raise
    meter.finish("done")
    return output


def run_local(plan, options, cache):
    checkpoint = Path(options["checkpoint_dir"]) / plan.stem
    payload = dict(
        stem=plan.stem,
        checkpoint=str(checkpoint),
        parameter_sha256=plan.identity["parameter_sha256"],
        dry_run=options["dry_run"],
        resume=cache[0],
        cache_write=cache[1],
    )
    try:
        with redirect_stdout(sys.stderr):
            capture = _capture(plan, options)
            if capture is not None:
                payload["trajectories"] = capture.root
                payload["trajectory_storage"] = capture.storage_policy
                payload["overwrite_trajectories"] = capture.overwrite
            if options["dry_run"]:
                payload.update(
                    cherenkov=plan.request["cherenkov"],
                    records=[_case_row(case) for case in plan.cases],
                )
            else:
                payload.update(_execute(plan, checkpoint, capture, cache, options["progress_file"]))
    except (OSError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        _fail(_RUN, exc, options["json_output"])
    _show(_RUN, payload, options["json_output"])


def _show(schema, payload, json_output):
    if json_output:
        emit_json(schema, payload)
        return
    import numpy as np

    config = payload["cherenkov"]
    if payload.get("dry_run"):
        emit_result("Dry run · no transport or checkpoint writes")
    emit_result(f"Checkpoint {payload['checkpoint']}")
    if "parameter_sha256" in payload:
        emit_result(f"Campaign SHA-256 {payload['parameter_sha256']}")
    if "trajectories" in payload:
        emit_result(f"Trajectories {payload['trajectories']} · {payload['trajectory_storage']}")
    emit_result(
        f"{config['model']} · lossless silica · 1.5–3 eV · "
        f"2 × 4 µm window at {config['distance_um']:g} µm beyond exit"
    )
    detector = config["detector"]
    emit_result(
        f"Calibration {detector['calibration_id']!r} · {detector['pulse_gain_v_per_j']:g} V/J"
    )
    for row in payload["records"]:
        emit_result(
            f"{row['beam_energy_keV']:g} keV · histories {row['histories']} · "
            f"seed {row['seed']} · {row['bunch_charge_pc']:g} pC"
        )
        if row["rep_rate_hz"] is not None:
            emit_result(f"  Repetition rate  {row['rep_rate_hz']:g} Hz")
        if "optical" in row:
            score = row["optical"]
            for name, domain in (
                ("cherenkov_internal", "bulk diagnostic"),
                ("optical_joint", score["optical_joint_domain"]),
                ("collected", "window"),
            ):
                photons = np.trapezoid(score[name], score["energy_eV"])
                emit_result(f"  {name}  {photons:.6g} photons per incident primary ({domain})")
            reading = score["optical_detected"]
            state = " (saturated)" if reading["saturated"] else ""
            emit_result(f"  optical_detected  {reading['reported_voltage_v']:.6g} V/pulse{state}")


@click.command("cherenkov")
@click.argument("stem")
@click.option(
    "--checkpoint-dir",
    type=click.Path(path_type=Path, file_okay=False),
    metavar="DIR",
    help="Directory containing STEM (default workspace checkpoints).",
)
@output_option
def checkpoint_cherenkov(stem, checkpoint_dir, json_output):
    """Read optical results for STEM without running transport.

    Table output integrates each spectrum separately. JSON includes the
    calibrated optical configuration, per-primary spectra per eV, finite
    window collection and pulse readings.
    """
    from ...checkpoints.persistence import default_checkpoint_dir, load_checkpoint

    root = checkpoint_dir or Path(default_checkpoint_dir())
    try:
        if Path(stem).name != stem or stem in {"", ".", ".."}:
            raise ValueError("pass a checkpoint stem and use --checkpoint-dir for its directory")
        with redirect_stdout(sys.stderr):
            data = load_checkpoint(stem, root)
            if not data:
                raise ValueError(f"missing or empty checkpoint {root / stem}")
            payload = dict(stem=stem, checkpoint=str(root / stem), **_readout(data))
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        _fail(_CHECKPOINT, exc, json_output)
    _show(_CHECKPOINT, payload, json_output)
