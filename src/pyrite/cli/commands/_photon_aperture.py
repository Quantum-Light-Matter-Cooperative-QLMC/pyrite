"""Singleton photon aperture runs and checked checkpoint readback."""

import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

import click

from ...console import json as cli_json
from ...console.output import CLIError, emit_json_result, emit_result, output_option
from .. import _catalog_io

RUN_SCHEMA = "cxr.run.photon_aperture"

_OPTIONS = (
    (
        "source",
        click.Choice(["brem", "characteristic", "annihilation", "none"]),
        "Select a photon source. 'none' disables the profile selection.",
    ),
    ("edges_eV", str, "Comma-separated, increasing photon histogram edges in eV."),
    ("n_samples", click.IntRange(min=1), "Number of brem proposals. Omit for event sources."),
    ("seed", click.IntRange(min=0, max=2**64 - 1), "Photon RNG seed. Defaults to the Case seed."),
    ("photon_cutoff_eV", float, "Photon transport cutoff in eV (default 1000)."),
    ("electron_cutoff_eV", float, "Electron cutoff in eV (default 1000)."),
    ("source_ceiling_eV", float, "Upper brem proposal energy in eV (default 1000000)."),
)
_OPTION_NAMES = tuple(f"photon_{key.lower()}" for key, _, _ in _OPTIONS) + (
    "photon_charged_feedback",
)


def photon_options(function):
    function = click.option(
        "--photon-charged-feedback/--no-photon-charged-feedback",
        default=None,
        help="Enable or disable charged feedback for the photon aperture.",
    )(function)
    for key, kind, help_text in reversed(_OPTIONS):
        name = f"photon_{key.lower()}"
        flag = "--photon-" + key.removeprefix("photon_").lower().replace("_", "-")
        function = click.option(flag, name, type=kind, help=help_text)(function)
    return function


def photon_overrides(options):
    return {
        key: options[name]
        for key, name in zip(
            (*[key for key, _, _ in _OPTIONS], "charged_feedback"), _OPTION_NAMES, strict=True
        )
        if options.get(name) is not None
    }


def selected_profile(profile, overrides):
    """Detect the opt-in without initiating physics or remote execution."""
    if "source" in overrides:
        return overrides["source"] != "none"
    if overrides:
        return True
    from ..._catalog_layout import CatalogLayoutError, read_raw

    try:
        document = read_raw(_catalog_io.active_catalog_path())
    except (OSError, CatalogLayoutError):
        # Let the existing catalog validation path report malformed catalogs.
        return False
    profiles = document.get("profiles", {})
    row = profiles.get(profile, {}) if isinstance(profiles, dict) else {}
    return isinstance(row, dict) and "photon_transport" in row


def resolve_selector(catalog, profile_name, overrides):
    from ..._photon_config import PhotonTransport

    base = catalog.profile_photon_transports.get(profile_name)
    fields = {} if base is None else asdict(base)
    fields.update(overrides)
    if fields.get("source") == "none":
        if len(overrides) > 1:
            raise ValueError("--photon-source none cannot be combined with other photon options")
        return None
    if isinstance(fields.get("edges_eV"), str):
        try:
            fields["edges_eV"] = tuple(float(value) for value in fields["edges_eV"].split(","))
        except ValueError:
            raise ValueError("--photon-edges-ev requires comma-separated numbers in eV") from None
    # A different physical source owns its own proposal count.
    if base is not None and base.source == "brem" and fields.get("source") != "brem":
        if "n_samples" not in overrides:
            fields.pop("n_samples", None)
    try:
        return PhotonTransport(**fields)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid photon aperture settings: {exc}") from None


def _payload(tally, source):
    return {
        "source": source,
        "observation_identity_digest": tally.observation_identity_digest,
        "edges_eV": tally.edges_eV.tolist(),
        "direct_per_electron_eV": tally.direct_per_primary_eV.tolist(),
        "redistributed_per_electron_eV": tally.redistributed_per_primary_eV.tolist(),
        "total_per_electron_eV": tally.total_per_primary_eV.tolist(),
        "detected_per_electron": tally.detected_per_primary,
        "unbinned_detected_per_electron": tally.unbinned_detected_per_primary,
    }


def _show(payload):
    emit_result(
        f"  Photon aperture · {payload['source']} · "
        f"{payload['detected_per_electron']:.6g} photons per incident electron"
    )
    emit_result(
        "  Energy bin (eV)           Direct      Redistributed     Total [photons/(electron eV)]"
    )
    edges = payload["edges_eV"]
    for low, high, direct, redistributed, total in zip(
        edges[:-1],
        edges[1:],
        payload["direct_per_electron_eV"],
        payload["redistributed_per_electron_eV"],
        payload["total_per_electron_eV"],
        strict=True,
    ):
        emit_result(
            f"  {low:10g} .. {high:<10g} {direct:12.6g} {redistributed:16.6g} {total:12.6g}"
        )


def _resolved_case(configured):
    from ...api import _source_case
    from ...campaign.resolution import resolve_simulation

    request = resolve_simulation(
        configured.scene,
        numerics=configured.numerics,
        physics=configured.physics,
        require_detector=True,
    )
    case, tables = _source_case(request)
    return request, case, tables


def _run_case(request, case, tables, checkpoint):
    from ...api import _execute_planar, _simulate_planar

    if checkpoint is None:
        return _simulate_planar(request, case, tables)
    from ...results import store_result

    records = {}

    def directional(directions):
        output = _execute_planar(request, case, tables, directions)
        raw = {
            key.removesuffix("_by_direction"): value[0]
            for key, value in output.items()
            if key.endswith("_by_direction")
        }
        store_result(records, case, {**output, **raw})
        return output

    result = _simulate_planar(request, case, tables, directional=directional)
    _save_checkpoint(checkpoint, records)
    return result


def _save_checkpoint(path, records):
    from tempfile import TemporaryDirectory

    from ...checkpoints import _checkpoint_store
    from ...checkpoints.persistence import _manifest_save

    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        root = Path(temporary)
        _checkpoint_store.save(path.name, root, records)
        staged = root / path.name
        _manifest_save(staged, records)
        # The final directory becomes visible only after every component is ready.
        staged.rename(path)


def _checkpoint_path(material, checkpoint_dir, case, tables):
    from ...campaign.profiles import case_content_key, variant_stem
    from ...checkpoints._checkpoint_store import checkpoint_exists

    stem = variant_stem(
        {
            "material": material,
            "variant": "photon",
            "parameter_sha256": case_content_key(case, xsgen_tables=tables),
        }
    )
    path = Path(checkpoint_dir) / stem
    if path.exists() or checkpoint_exists(stem, path.parent):
        raise ValueError(
            f"checkpoint already exists: {path}; use 'pyrite checkpoint aperture {stem}'"
        )
    return path


def run_aperture(options, profile, overrides, output_format):
    from ...checkpoints.persistence import default_checkpoint_dir
    from ._simulation import resolve_scene, simulation_usage_error

    material = options["material"]
    if material is None:
        simulation_usage_error(
            "photon transport requires -m/--material MATERIAL", output_format, schema=RUN_SCHEMA
        )
    output_file = options["output_file"]
    try:
        with redirect_stdout(sys.stderr):
            _text, document = _catalog_io.catalog_text()
            configured = resolve_scene(
                document,
                material,
                profile,
                options["detector_id"],
                command_name="photon transport",
                photon_overrides=overrides,
            )
            request, case, tables = _resolved_case(configured)
            checkpoint = (
                None
                if options["ephemeral"]
                else _checkpoint_path(
                    material, options["checkpoint_dir"] or default_checkpoint_dir(), case, tables
                )
            )
            if output_file is not None and output_file.exists():
                raise ValueError(f"output file already exists: {output_file}")
            result = _run_case(request, case, tables, checkpoint)
            aperture = _payload(result.aperture, configured.physics.photon_transport.source)
            if output_file is not None:
                import numpy as np

                with output_file.open("xb") as stream:
                    np.savez_compressed(stream, **aperture)
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        if output_format == "json":
            emit_json_result(cli_json.failure(RUN_SCHEMA, {}, str(exc)), failure_exit=1)
        raise CLIError(str(exc)) from None
    payload = {
        "material": material,
        "profile": profile,
        "detector_id": configured.detector_id,
        "photon_aperture": aperture,
    }
    if checkpoint is not None:
        payload["checkpoint"] = str(checkpoint)
    if output_file is not None:
        payload["output_file"] = str(output_file)
    if output_format == "json":
        emit_json_result(cli_json.JsonResult(RUN_SCHEMA, payload))
    else:
        _show(aperture)
        if checkpoint is not None:
            emit_result(f"  Checkpoint {checkpoint}")
        if output_file is not None:
            emit_result(f"  Full aperture arrays {output_file}")
    return 0


@click.command("aperture")
@click.argument("stem")
@click.option(
    "--checkpoint-dir",
    type=click.Path(path_type=Path, file_okay=False),
    metavar="DIR",
    help="Directory containing the checkpoint (default workspace checkpoints).",
)
@output_option
def checkpoint_aperture(stem, checkpoint_dir, json_output):
    """Read checked photon aperture histograms by checkpoint STEM."""
    from ...checkpoints._checkpoint_store import checkpoint_exists
    from ...checkpoints.persistence import default_checkpoint_dir, load_checkpoint
    from ...results import records
    from ...results.aperture import aperture_from_record

    schema = "cxr.checkpoint.aperture"
    root = checkpoint_dir or Path(default_checkpoint_dir())
    try:
        if Path(stem).name != stem or stem in {"", ".", ".."}:
            raise ValueError("pass a checkpoint stem, and use --checkpoint-dir for its directory")
        if not checkpoint_exists(stem, root):
            raise ValueError(f"checkpoint does not exist: {root / stem}")
        with redirect_stdout(sys.stderr):
            checkpoint = load_checkpoint(stem, root)
        rows = []
        for record in records(checkpoint):
            case = record["case"]
            tally = aperture_from_record(record)
            if tally is not None:
                rows.append(
                    {
                        "case": case["name"],
                        "beam_energy_keV": case["E0_keV"],
                        "photon_aperture": _payload(
                            tally, case["photon_transport"]["selection"]["source"]
                        ),
                    }
                )
        if not rows:
            raise ValueError(f"checkpoint {stem!r} has no photon aperture observations")
    except (OSError, ValueError, RuntimeError) as exc:
        if json_output:
            emit_json_result(cli_json.failure(schema, {}, str(exc)), failure_exit=1)
        raise CLIError(str(exc)) from None
    if json_output:
        emit_json_result(cli_json.JsonResult(schema, {"stem": stem, "records": rows}))
    else:
        for row in rows:
            emit_result(f"{row['case']} · {row['beam_energy_keV']:g} keV")
            _show(row["photon_aperture"])
