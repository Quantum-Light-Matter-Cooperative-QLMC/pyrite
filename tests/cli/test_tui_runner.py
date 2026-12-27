"""No simulation in the editor. The reviewed handoff uses the normal CLI driver."""

import shlex
from pathlib import Path

import click
import pytest

from pyrite import materials
from pyrite.campaign.configuration_editor import ConfigurationEditor
from pyrite.cli import command
from pyrite.cli.tui._validation import FormError
from pyrite.cli.tui.runner import RunPlan
from pyrite.console import outputs
from pyrite.console.output import CLIError
from pyrite.runs import scan
from tests.helpers.cli import assert_clean_result, invoke
from tests.helpers.user_catalog import copy_full_catalog


@pytest.fixture
def editor():
    return ConfigurationEditor.open(profile="quickstart")


@pytest.mark.parametrize("custom", [False, True])
def test_preview_matches_click_dispatch_and_checkpoint_behavior(
    editor, tmp_path, monkeypatch, capsys, custom
):
    received = []
    monkeypatch.setattr(scan, "run", lambda args: received.append(vars(args)))
    monkeypatch.setenv("PYRITE_MC_BACKEND", "cpu")
    if custom:
        editor = ConfigurationEditor.open(profile="trajectory_demo")
    legacy = tmp_path / "checkpoints"
    legacy.mkdir()
    (legacy / "record").write_text("keep")
    kwargs = {
        "workers": "0",
        "max_minutes": "1.5",
        "material": "hopg",
        "checkpoints": str(tmp_path / "checkpoint path's") if custom else "",
        "trajectories": str(tmp_path / "capture's path") if custom else "",
    }
    plan = RunPlan.prepare(editor, **kwargs)
    assert editor.profile in plan.summary and "hopg" in plan.summary
    assert "1 grid point per detector" in plan.summary
    assert "reference" in plan.summary and editor.row["beam"] in plan.summary
    assert "30 keV" in plan.summary and "20000 Å" in plan.summary
    assert "workers   0" in plan.summary and "1.5 min" in plan.summary
    if not custom:
        assert "CXR   target RSE" in plan.summary and "Brem   target RSE" in plan.summary
    assert str(plan.checkpoints) in plan.summary
    assert ("--checkpoint-dir" in plan.command) is custom
    assert not received and not (tmp_path / "pyrite-output").exists()
    assert legacy.is_dir() and not outputs._migration_enabled

    plan.launch()
    assert f"Starting {editor.profile}" in capsys.readouterr().err
    assert len(received) == 1
    if custom:
        assert legacy.is_dir()
        assert received[0]["trajectories"] == Path(kwargs["trajectories"])
        assert received[0]["overwrite_trajectories"] is False
    else:
        assert not legacy.exists()
        assert (plan.checkpoints / "record").read_text() == "keep"
    argv = shlex.split(plan.command)
    assert argv[0] == "pyrite"
    assert_clean_result(invoke(command, argv[1:]))
    assert len(received) == 2 and received[0] == received[1]


@pytest.mark.parametrize("complete", [True, False])
def test_run_picks_up_saved_profile_and_preserves_pause_status(
    editor, monkeypatch, tmp_path, capsys, complete
):
    original = materials.CATALOG
    before = editor.create("fresh", "quickstart").save()
    plan = RunPlan.prepare(before, max_minutes="1", workers="0")
    before.profile = "standard"  # a later selection must not retarget the review
    calls = []

    def run_material(args, material, *, max_seconds):
        calls.append((args.catalog_profile, args.detector_id, material, args.workers))
        assert 0 < max_seconds <= 60
        assert "fresh" in materials.CATALOG.profile_names
        return complete

    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(scan, "_run_material", run_material)
    if complete:
        assert plan.launch() is None
    else:
        with pytest.raises(click.exceptions.Exit) as stopped:
            plan.launch()
        assert stopped.value.exit_code == 75
        message = capsys.readouterr().err
        assert "Paused" in message and plan.command in message
    assert calls == [("fresh", "default", "hopg", 0)]
    assert materials.CATALOG is original
    assert not (tmp_path / "pyrite-output").exists()


def test_capture_and_counting_detectors_require_effective_fixed_counts(editor, tmp_path):
    destination = tmp_path / "trajectories"
    with pytest.raises(FormError, match="Trajectory capture requires fixed counts") as error:
        RunPlan.prepare(editor, trajectories=str(destination))
    assert "trajectories" in error.value.fields
    assert not destination.exists()
    counting = (
        editor.create("counting", "quickstart")
        .detector("default", values="pixelated_reference")
        .save()
    )
    with pytest.raises(ValueError, match="Counting detectors require fixed counts"):
        RunPlan.prepare(counting)
    fixed = counting.patch({"n_electrons": {"values": [10]}}).save()
    assert "Fixed counts" in RunPlan.prepare(fixed).summary


def test_geometry_without_acquisition_allows_default_sampling(tmp_path, monkeypatch):
    root = copy_full_catalog(tmp_path / "catalog")
    (root / "detectors/plane.toml").write_text("distance_mm = 15\n")
    monkeypatch.setenv("PYRITE_CATALOG", str(root))
    profile = ConfigurationEditor.open(profile="quickstart").detector("default", values="plane")
    plan = RunPlan.prepare(profile.save())
    assert "plane (pixel)" in plan.summary and "Adaptive (default)" in plan.summary


def test_material_sampling_and_capture_follow_resolved_overrides(editor, tmp_path):
    mixed = (
        editor.create("mixed", "quickstart")
        .patch(
            {
                "materials": ["hopg", "hbn"],
                "overrides": {"hopg": {"n_electrons": {"values": [500]}}},
            }
        )
        .save()
    )
    summary = RunPlan.prepare(mixed).summary
    assert "Adaptive (default)" in summary and "Fixed counts" in summary
    target = str(tmp_path / "capture")
    hopg = RunPlan.prepare(mixed, material="hopg", trajectories=target)
    assert "CXR histories   500" in hopg.summary and "Adaptive" not in hopg.summary
    with pytest.raises(FormError, match="fixed counts"):
        RunPlan.prepare(mixed, trajectories=target)


def test_named_target_takes_precedence_in_the_review():
    editor = ConfigurationEditor.open(profile="hopg_mosaic_linewidth")
    plan = RunPlan.prepare(editor)
    assert "Named target   hopg-linewidth" in plan.summary
    assert "10000 Å" in plan.summary and "50000 Å" not in plan.summary


def test_scope_counts_only_the_selected_material_grids(editor):
    multi = (
        editor.create("pair", "quickstart")
        .patch({"materials": ["hopg", "hbn"], "energy_keV": {"values": [30, 45]}})
        .save()
    )
    assert "4 grid points per detector" in RunPlan.prepare(multi).summary
    subset = RunPlan.prepare(multi, material="hbn")
    assert "2 grid points per detector" in subset.summary
    assert "hopg" not in subset.summary


def test_interrupt_during_run_releases_catalog(editor, monkeypatch, capsys):
    original = materials.CATALOG
    plan = RunPlan.prepare(editor)

    def stop(_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(scan, "run", stop)
    with pytest.raises(KeyboardInterrupt):
        plan.launch()
    assert "Interrupted quickstart" in capsys.readouterr().err
    assert materials.CATALOG is original


def test_runner_failure_keeps_diagnostic_and_restores_caller(editor, monkeypatch):
    original = materials.CATALOG
    plan = RunPlan.prepare(editor)

    def fail(_args):
        raise SystemExit("bad checkpoint")

    monkeypatch.setattr(scan, "run", fail)
    with pytest.raises(CLIError, match="bad checkpoint"):
        plan.launch()
    assert materials.CATALOG is original


@pytest.mark.parametrize(
    ("field", "value"),
    [("workers", "-1"), ("workers", "2.1"), ("max_minutes", "0"), ("max_minutes", "inf")],
)
def test_invalid_run_numbers_are_rejected(editor, field, value):
    with pytest.raises(FormError) as error:
        RunPlan.prepare(editor, **{field: value})
    assert field in error.value.fields


def test_preview_requires_saved_materials_and_an_ordinary_profile(editor, tmp_path):
    draft = editor.create("empty", "quickstart").patch({"materials": []})
    with pytest.raises(ValueError, match="Save or cancel"):
        RunPlan.prepare(draft)
    with pytest.raises(ValueError, match="No materials"):
        RunPlan.prepare(draft.save())
    with pytest.raises(ValueError, match="not a member"):
        RunPlan.prepare(ConfigurationEditor.open(profile="quickstart"), material="hbn")
    assert not (tmp_path / "pyrite-output").exists()


def test_directory_is_checked_before_and_after_review(editor, tmp_path):
    path = tmp_path / "file"
    plan = RunPlan.prepare(editor, checkpoints=str(path / "checkpoints"))
    path.write_text("keep")
    with pytest.raises(ValueError, match="Expected a directory"):
        plan.launch()
    with pytest.raises(ValueError, match="Expected a directory"):
        RunPlan.prepare(editor, trajectories=str(path))
    assert path.read_text() == "keep"


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ("PYRITE_HOME", "workspace changed"),
        ("PYRITE_CATALOG", "selection changed"),
        ("PYRITE_MC_BACKEND", "backend changed"),
    ],
)
def test_changed_execution_context_starts_nothing(editor, monkeypatch, tmp_path, setting, message):
    monkeypatch.setenv("PYRITE_MC_BACKEND", "auto")
    plan = RunPlan.prepare(editor)
    monkeypatch.setenv(
        setting, "cpu" if setting == "PYRITE_MC_BACKEND" else str(tmp_path / "other")
    )
    monkeypatch.setattr(scan, "run", lambda _: pytest.fail("started a different run"))
    with pytest.raises(ValueError, match=message):
        plan.launch()
    assert not outputs._migration_enabled


def test_external_catalog_revalidates_source_and_instrument(tmp_path, monkeypatch):
    path = copy_full_catalog(tmp_path / "external")
    monkeypatch.setenv("PYRITE_CATALOG", str(path))
    editor = ConfigurationEditor.open(profile="quickstart")
    plan = RunPlan.prepare(editor)
    assert str(path) in plan.command
    other = editor.patch({"beam": None}).save()
    with pytest.raises(click.UsageError, match="names no beam"):
        RunPlan.prepare(other)
    with pytest.raises(ValueError, match="changed while editing"):
        plan.launch()
    assert not outputs._migration_enabled


def test_invalid_backend_rejected_without_loading_hardware(editor, monkeypatch):
    monkeypatch.setenv("PYRITE_MC_BACKEND", "made-up")
    with pytest.raises(ValueError, match="backend"):
        RunPlan.prepare(editor)
