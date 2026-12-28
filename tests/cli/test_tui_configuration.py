"""Profile and beam edits share CLI syntax, resolution and catalog transactions."""

import pytest

from pyrite._catalog_layout import bundled_catalog, read_raw
from pyrite.campaign.configuration_editor import ConfigurationEditor
from pyrite.catalog_edit import CatalogDraft
from pyrite.cli import command
from pyrite.cli.tui.beams import beam_fields, stage_beam
from pyrite.cli.tui.profiles import ProfileEdit, profile_summary
from tests.helpers.cli import assert_clean_result, invoke
from tests.helpers.user_catalog import copy_full_catalog


@pytest.fixture
def quickstart():
    return ConfigurationEditor.open(profile="quickstart")


def test_clone_summary_warns_when_a_named_target_overrides_the_sweep():
    source = ConfigurationEditor.open(profile="hopg_mosaic_linewidth")
    staged = ProfileEdit(source, "clone").stage("linewidth", {"thickness": "20000"}, ["hopg"])
    summary = profile_summary(staged)
    assert "Named targets override thickness and both tilts" in summary
    assert "hopg → hopg-linewidth" in summary


@pytest.mark.parametrize("action", ["clone", "new"])
def test_create_matches_cli_and_leaves_source_alone(quickstart, _isolate_user_catalog, action):
    source = quickstart.draft.serialize()
    model = ProfileEdit(quickstart, action)
    staged = model.stage(
        "workspace",
        {
            "energy": "30 keV:50 keV:10 keV",
            "thickness": "1 um,2 um",
            "polar": "45",
            "azimuth": "0,360",
            "sampling": "fixed",
            "ne_line": "10,20",
            "ne_brem": "5",
            "beam": "example",
            "detector-0": "reference_135",
        },
        ["hopg"],
    )
    user_file = _isolate_user_catalog / "profiles/workspace.toml"
    assert not user_file.exists()
    assert quickstart.draft.serialize() == source
    assert "cxr_histories" in staged.draft.diff() and "n_electrons" not in staged.draft.diff()
    assert staged.draft.destination == _isolate_user_catalog
    saved = staged.save()
    assert user_file.is_file()
    assert not saved.draft.diff()
    args = [
        "profile",
        "create",
        "batch",
        *(["--from", "quickstart"] if action == "clone" else []),
        "--material",
        "hopg",
        "--beam",
        "example",
        "--detector",
        "reference_135",
        "--energy",
        "30 keV:50 keV:10 keV",
        "--thickness",
        "1 um,2 um",
        "--polar",
        "45",
        "--azimuth",
        "0,360",
        "--cxr-histories",
        "10,20",
        "--brem-histories",
        "5",
    ]
    assert_clean_result(invoke(command, args))
    profiles = read_raw(bundled_catalog())["profiles"]
    assert profiles["batch"] == profiles["workspace"]


def test_new_open_membership_keeps_standard_material_overrides(quickstart):
    model = ProfileEdit(quickstart, "new")
    staged = model.stage("all_members", {}, None)
    assert "materials" not in staged.row
    assert "mos2-on-sapphire" in staged.row["overrides"]
    assert "All catalog materials" in profile_summary(staged)
    assert not quickstart.draft.diff()


def test_multiple_detector_ids_remain_stable_with_presets_and_inline_edits():
    model = ProfileEdit(ConfigurationEditor.open(profile="two_detector_demo"), "clone")
    assert list(model.detectors) == ["at_90", "at_135"]
    staged = model.stage(
        "multiview",
        {
            "detector-0": "forward",
            "physics": "electron-standard",
            "numerics": "default",
            "energy_model": "midpoint",
            "straggling": "False",
        },
        model.members,
    )
    assert staged.row["detectors"] == {"at_90": "forward", "at_135": "reference_135"}
    assert "detector" not in staged.row
    assert staged.row["straggling"] is False
    summary = profile_summary(staged)
    assert "at_90 → forward" in summary and "at_135 → reference_135" in summary
    assert "electron-standard" in summary


def test_fixed_adaptive_and_inherited_changes_are_explicit(quickstart):
    fixed = (
        ProfileEdit(quickstart, "clone")
        .stage("sample", {"sampling": "fixed", "ne_line": "30", "ne_brem": "40"}, ["hopg"])
        .save()
    )
    adaptive = ProfileEdit(fixed, "edit").stage(
        "sample", {"sampling": "adaptive", "target_rse": "0.05"}, ["hopg"]
    )
    assert "n_electrons" not in adaptive.row and "n_electrons_brem" not in adaptive.row
    assert adaptive.row["precision"]["target_rse"] == 0.05
    assert "adaptive_sampling" in adaptive.draft.diff()
    assert "Fixed" in profile_summary(fixed)
    saved = adaptive.save()
    assert "Adaptive (profile)" in profile_summary(saved)
    inherited = ProfileEdit(saved, "edit").stage("sample", {"sampling": "inherit"}, ["hopg"])
    assert "precision" not in inherited.row
    assert "Adaptive (default)" in profile_summary(inherited)


@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"polar": "90"}, "Polar tilt"),
        ({"azimuth": "361"}, "Azimuth"),
        ({"energy": "5 mm"}, "energy"),
        ({"sampling": "fixed", "ne_line": "3.2", "ne_brem": "4"}, "CXR"),
        ({"sampling": "fixed", "ne_line": "2"}, "Bremsstrahlung"),
        ({"sampling": "adaptive", "target_rse": "1", "emission": "both"}, "incoherent-only"),
    ],
)
def test_bad_inputs_do_not_stage_partial_changes(quickstart, updates, match):
    with pytest.raises(ValueError, match=match):
        ProfileEdit(quickstart, "clone").stage("bad", updates, ["hopg"])
    assert not quickstart.draft.diff()


def test_edit_rejects_bundled_objects_and_empty_selection(quickstart):
    with pytest.raises(ValueError, match="bundled"):
        ProfileEdit(quickstart, "edit").stage("quickstart", {"polar": "40"}, ["hopg"])
    with pytest.raises(ValueError, match="MATERIAL"):
        ProfileEdit(quickstart, "clone").stage("empty", {}, [])
    assert not quickstart.draft.diff()


def test_external_unit_grids_and_detector_geometry_keep_their_storage(tmp_path):
    root = copy_full_catalog(tmp_path / "catalog")
    external = root / "profiles/custom.toml"
    external.write_text("""
# user-owned inputs
materials = ["hopg"]
beam = "example"
thickness_ang = "2 um"
energy_keV = {values=["30 keV", "0.04 MeV"]}
tilt_deg = {linspace={start=5,stop=15,num=3}}
tilt_azim_deg = 0
[detectors]
aperture = {observation_angle_deg="90 deg", polar_acceptance_deg="2 deg", solid_angle_sr="1 sr"}
sensor = {distance_mm="10 cm", pitch_mm=["55 um", "0.1 mm"], shape=[8,10]}
""")
    initial = ConfigurationEditor.open(root, "custom")
    text = profile_summary(initial)
    assert "30, 40 keV" in text and "5, 10, 15 deg" in text and "20000 Å" in text
    model = ProfileEdit(initial, "edit")
    assert model.values["azimuth"] == "0" and model.values["polar"] == ""
    staged = model.stage("custom", {"azimuth": "25"}, model.members)
    staged.save()
    assert "# user-owned inputs" in external.read_text()
    row = read_raw(root)["profiles"]["custom"]
    assert row["energy_keV"]["values"] == ["30 keV", "0.04 MeV"]
    assert "linspace" in row["tilt_deg"]
    assert row["detectors"]["sensor"]["distance_mm"] == "10 cm"
    assert row["tilt_azim_deg"]["values"] == [25]
    assert_clean_result(invoke(command, ["--catalog", str(root), "profile", "show", "custom"]))


@pytest.mark.parametrize("action", ["new", "clone"])
def test_analytic_beam_serializes_as_cli(action, _isolate_user_catalog):
    base = CatalogDraft.open(bundled_catalog())
    values = {"rep_rate_hz": "5 kHz", "bunch_charge_pc": "2 pC", "label": "Trial"}
    staged = stage_beam(base, "lab", values, action=action, source="example")
    assert not base.diff()
    assert not (_isolate_user_catalog / "beams/lab.toml").exists()
    staged.save()
    args = [
        "beam",
        "create",
        "batch",
        *(["--from", "example"] if action == "clone" else []),
        "--rep-rate-hz",
        "5 kHz",
        "--bunch-charge-pc",
        "2 pC",
        "--label",
        "Trial",
    ]
    assert_clean_result(invoke(command, args))
    beams = read_raw(bundled_catalog())["beams"]
    assert beams["lab"] == beams["batch"]
    edited = stage_beam(
        CatalogDraft.open(bundled_catalog()),
        "lab",
        {"rep_rate_hz": "7 kHz"},
        action="edit",
        source="lab",
    )
    assert edited.document["beams"]["lab"]["rep_rate_hz"] == 7000.0
    assert beams["lab"]["rep_rate_hz"] == 5000.0


def test_nested_sources_remain_protected(quickstart):
    assert "transverse_fwhm_mm" not in beam_fields({"transverse": {"kind": "twiss"}})
    with pytest.raises(ValueError, match="Particle-file"):
        beam_fields({"source": "gpt_gdf"})
    with pytest.raises(ValueError, match="bundled"):
        stage_beam(
            quickstart.draft, "example", {"rep_rate_hz": "30"}, action="edit", source="example"
        )
    assert not quickstart.draft.diff()
