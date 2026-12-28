"""A reviewed, immutable handoff to the ordinary foreground sweep driver."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from pathlib import Path

import click

from pyrite._catalog_layout import selected_catalog
from pyrite._compute import BACKEND_REQUESTS
from pyrite.campaign.configuration_editor import ConfigurationEditor, run_command
from pyrite.catalog_edit import CatalogDraft, CatalogRevision
from pyrite.cli._implicit_defaults import check_instrument
from pyrite.cli._local_run import launch_local
from pyrite.console import config, outputs
from pyrite.console.output import NONNEGATIVE_INT, POSITIVE_FLOAT, emit_diagnostic

from ._validation import FormError, convert_field
from .profiles import profile_summary


def profile_members(editor: ConfigurationEditor) -> tuple[str, ...]:
    """Omitted membership selects every material. An explicit empty list selects none."""
    return tuple(editor.row.get("materials", editor.draft.document["materials"]))


def _directory(value: str) -> Path:
    try:
        path = Path(value).expanduser().resolve()
    except RuntimeError as exc:
        raise ValueError(f"Invalid directory {value!r}: {exc}") from None
    for parent in (path, *path.parents):
        if parent.exists():
            if not parent.is_dir():
                raise ValueError(f"Expected a directory, found a file at {parent}")
            break
    return path


def _backend() -> str:
    backend = config.resolve("backend.default").value.strip().lower()
    if backend not in BACKEND_REQUESTS:
        raise ValueError(f"Unknown backend {backend!r}. Choose {', '.join(BACKEND_REQUESTS)}.")
    return backend


def _checkpoints() -> Path:
    # output_dir() can migrate legacy data, which is inappropriate for a preview.
    return outputs.output_workspace() / outputs.output_label("checkpoints")


def workspace_info(draft: CatalogDraft) -> str:
    """Inspect effective settings without selecting a device or moving legacy outputs."""
    request = config.resolve("backend.default")
    workspace = config.resolve("workspace.root")
    profile = config.resolve("profile.current")
    current = "unset" if profile.source == "built-in default" else profile.value
    return "\n".join(
        (
            f"Catalog             {draft.path}",
            f"Writable location   {draft.destination}",
            f"Profile default     {current} ({profile.source})",
            f"Backend request     {request.value} ({request.source})",
            f"Workspace           {outputs.output_workspace()} ({workspace.source})",
            f"Checkpoints         {_checkpoints()}",
            "",
            "The highlighted profile applies to this session. Saving does not change defaults.",
            "Use pyrite config explain KEY to inspect a setting or pyrite config set KEY VALUE to change it.",
            "Keys: profile.current, backend.default, workspace.root, catalog.path, catalog.user",
        )
    )


def _grid_size(catalog, members) -> str:
    """Count only the four sweep axes, before history variants or cache checks."""
    points = 0
    for name in members:
        scan = catalog.material(name).scan
        axes = (scan.energy_keV, scan.thickness_ang, scan.tilt_deg, scan.tilt_azim_deg)
        points += prod(len(axis) for axis in axes)
    unit = "point" if points == 1 else "points"
    return (
        f"Sweep        {points:,} grid {unit} per detector (energy × thickness × polar × azimuth)"
    )


def _axis(values) -> str:
    if len(values) <= 4:
        return ", ".join(f"{item:g}" for item in values)
    return f"{len(values)} values ({min(values):g} to {max(values):g})"


def _adaptive_limits(policy):
    return (
        f"target RSE {policy.target_rse:g}, "
        f"{policy.min_histories:,}–{policy.max_histories:,} histories"
    )


def _sampling_summary(sweep, settings, precision, source, capture, counting):
    if precision is not None:
        if capture:
            raise FormError(
                "Trajectory capture requires fixed counts. Clear the directory or use F4 "
                "in the profile editor to set fixed counts. Try trajectory_demo for capture.",
                {"trajectories": "requires fixed counts"},
            )
        if counting:
            raise ValueError(
                "Counting detectors require fixed counts. Use F4 in the profile editor "
                "to set CXR and bremsstrahlung history counts."
            )
        lines = [f"Adaptive ({source})", f"CXR   {_adaptive_limits(precision)}"]
        if precision.brem_target_rse is not None:
            lines.append(f"Brem   {_adaptive_limits(precision.brem_policy())}")
        else:
            lines.append("Brem follows the CXR history count")
        return "\n  ".join(lines)
    lines = ["Fixed counts"]
    if sweep.n_electrons is None and sweep.n_electrons_brem is None:
        lines[0] += f" ({source.removeprefix('fixed: ')})"
    for label, key in (("CXR", "n_electrons"), ("Brem", "n_electrons_brem")):
        values = getattr(sweep, key)
        counts = _axis(values) if values is not None else str(getattr(settings, key))
        lines.append(f"{label} histories   {counts}")
    return "\n  ".join(lines)


def _material_summary(editor, catalog, members, capture):
    from pyrite.campaign.config import _catalog_sweep, default_settings
    from pyrite.campaign.profiles import profile_precision_source, profile_run_settings

    profile = editor.profile
    settings = profile_run_settings(default_settings(), profile, catalog)
    detectors = catalog.profile_detector_set(profile)
    counting = any("acquisition" in row for row in detectors.values())
    for name in members:
        sweep = _catalog_sweep(catalog, profile, name)
        precision, source = profile_precision_source(settings, profile, catalog, sweep=sweep)
        scan = catalog.material(name).scan
        yield f"{name}   {_axis(scan.energy_keV)} keV   /   {_axis(scan.thickness_ang)} Å"
        if target := editor.row.get("targets", {}).get(name):
            yield f"  Named target   {target}"
        yield f"  Polar {_axis(scan.tilt_deg)}°   /   azimuth {_axis(scan.tilt_azim_deg)}°"
        yield "  " + _sampling_summary(sweep, settings, precision, source, capture, counting)


@dataclass(frozen=True)
class RunPlan:
    """The UI returns only a confirmed plan. No shell or nested terminal session."""

    revision: CatalogRevision
    profile: str
    material: str | None
    workers: int | None
    max_minutes: float | None
    checkpoints: Path
    default_output: bool
    trajectories: Path | None
    backend: str
    command: str
    summary: str

    @classmethod
    def prepare(
        cls,
        editor: ConfigurationEditor,
        *,
        material: str | None = None,
        workers: str = "",
        max_minutes: str = "",
        checkpoints: str = "",
        trajectories: str = "",
    ) -> RunPlan:
        """Resolve the exact material and instrument selection without writing or running."""
        editor.draft.require_current()
        if editor.draft.diff():
            raise ValueError("Save or cancel your changes before running.")
        if "photon_transport" in editor.row:
            raise ValueError("Photon aperture profiles use a separate runner. Use pyrite run.")
        catalog = editor.validate()
        profile = editor.profile
        check_instrument(profile, catalog, editor.draft.path)
        members = profile_members(editor)
        if not members:
            raise ValueError("No materials in this profile. Edit its membership before running.")
        if material is not None:
            if material not in members:
                raise ValueError(f"{material} is not a member of {profile}.")
            members = (material,)
        count = (
            convert_field("workers", "Workers", NONNEGATIVE_INT, workers.strip())
            if workers.strip()
            else None
        )
        minutes = (
            convert_field("max_minutes", "Time budget [min]", POSITIVE_FLOAT, max_minutes.strip())
            if max_minutes.strip()
            else None
        )
        custom = checkpoints.strip()
        directory = _directory(custom or str(_checkpoints()))
        capture = _directory(trajectories.strip()) if trajectories.strip() else None
        backend = _backend()
        command = run_command(
            editor,
            material=material,
            workers=count,
            max_minutes=minutes,
            checkpoint_dir=str(directory) if custom else "",
            trajectories=capture is not None,
            trajectory_dir=str(capture or ""),
        )
        scope = members[0] if len(members) == 1 else f"{len(members)} materials"
        lines = [
            f"Profile      {profile}   /   {scope}",
            _grid_size(catalog, members),
            profile_summary(editor, run=True),
            "",
            f"Backend request   {backend}   /   workers   {count if count is not None else 'auto'}"
            + (f"   /   budget   {minutes:g} min" if minutes else "   /   no time limit"),
            f"Checkpoints   {directory}",
            "Compatible work resumes. New results write checkpoints and may populate the cache.",
        ]
        if not custom:
            lines.append("Using the workspace default may move legacy outputs into pyrite-output/.")
        if capture:
            lines.append(f"Trajectories   {capture} (new transports only, no overwrite)")
        lines.extend(("", "Equivalent command", command, "", "Resolved material grids"))
        lines.extend(_material_summary(editor, catalog, members, capture))
        return cls(
            editor.draft.revision(),
            profile,
            material,
            count,
            minutes,
            directory,
            not custom,
            capture,
            backend,
            command,
            "\n".join(lines),
        )

    def require_current(self) -> None:
        if selected_catalog().resolve() != self.revision.path.resolve():
            raise ValueError("Catalog selection changed. Reopen the editor.")
        self.revision.require_current()
        if self.default_output and _checkpoints().resolve() != self.checkpoints:
            raise ValueError("Output workspace changed. Review the run again.")
        if _backend() != self.backend:
            raise ValueError("Compute backend changed. Review the run again.")
        for path in (self.checkpoints, self.trajectories):
            if path is not None and _directory(str(path)) != path:
                raise ValueError("Output directory changed. Review the run again.")

    def launch(self):
        """After Textual restores the terminal, give the runner its usual dashboard and exits."""
        from pyrite.materials import CATALOG, load_material_catalog
        from pyrite.materials.catalog import _refresh_default_catalog

        self.require_current()
        # Catalog imports may predate a Save in this session. Refresh all cached
        # bindings for the run, then restore the caller's snapshot for embedded use.
        current = load_material_catalog(self.revision.path)
        check_instrument(self.profile, current, self.revision.path)
        emit_diagnostic(
            f"Starting {self.profile} · Ctrl+C to interrupt · checkpoints at {self.checkpoints}"
        )
        _refresh_default_catalog(current)
        try:
            if self.default_output:
                outputs.enable_legacy_migration()
                outputs.output_dir("checkpoints")
            return launch_local(
                catalog_profile=self.profile,
                material=self.material,
                workers=self.workers,
                max_minutes=self.max_minutes,
                checkpoint_dir=str(self.checkpoints),
                **(
                    {
                        "trajectories": self.trajectories,
                        "overwrite_trajectories": False,
                        "trajectory_storage": "compact",
                    }
                    if self.trajectories
                    else {}
                ),
            )
        except click.exceptions.Exit as exc:
            if exc.exit_code == 75:
                emit_diagnostic(
                    "Paused at the time budget. Resume with the same command. "
                    "Increase --max-minutes if needed.\n" + self.command
                )
            raise
        except KeyboardInterrupt:
            emit_diagnostic(f"Interrupted {self.profile}. Checkpoints at {self.checkpoints}")
            raise
        finally:
            _refresh_default_catalog(CATALOG)
