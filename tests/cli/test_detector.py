import json
import re

from pyrite.cli import _catalog_io
from pyrite.cli.commands import detector
from tests.helpers.cli import assert_clean_result, assert_row, invoke

_CATALOG = """[profiles.standard]
detector = "standard_90"
thickness_ang = { values = [1000.0] }
energy_keV = { values = [30.0] }
tilt_deg = { values = [5.0] }
tilt_azim_deg = { values = [95.0] }

[profiles.attached]
detector = "eds"
thickness_ang = { values = [500.0] }
energy_keV = { values = [40.0] }
tilt_deg = { values = [10.0] }
tilt_azim_deg = { values = [45.0] }

[detectors.standard_90]
label = "Standard geometry"
observation_angle_deg = 90.0

[detectors.eds]
observation_angle_deg = 119.0
polar_acceptance_deg = 16.6
solid_angle_sr = 0.066

[materials.hopg]
"""


def _catalog(tmp_path, monkeypatch, text=_CATALOG):
    path = tmp_path / "materials.toml"
    path.write_text(text)
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", path)
    monkeypatch.setattr(_catalog_io, "validate", lambda *_args: None)
    return path


def test_list_and_show_text_and_json(tmp_path, monkeypatch):
    _catalog(tmp_path, monkeypatch)

    listed = invoke(detector.command, ["list"])
    shown = invoke(detector.command, ["show", "eds"])
    machine = invoke(detector.command, ["show", "eds", "-o", "json"])

    assert_clean_result(listed)
    assert re.search(r"^standard_90 +\w+ +1 +Standard geometry$", listed.stdout, re.MULTILINE)
    assert re.search(r"^eds +\w+ +1$", listed.stdout, re.MULTILINE)
    assert_clean_result(shown)
    assert_row(shown.stdout, "observation angle", "119 deg")
    assert_row(shown.stdout, "polar acceptance (full span)", "16.6 deg")
    assert_row(shown.stdout, "solid angle", "0.066 sr")
    assert_clean_result(machine)
    assert json.loads(machine.stdout)["payload"] == {
        "name": "eds",
        "observation_angle_deg": 119.0,
        "polar_acceptance_deg": 16.6,
        "solid_angle_sr": 0.066,
    }


def test_unknown_name_suggests_and_points_to_create(tmp_path, monkeypatch):
    _catalog(tmp_path, monkeypatch)

    result = invoke(detector.command, ["show", "standard_9"])

    assert result.exit_code == 1
    assert "Did you mean: standard_90" in result.stderr
    assert "pyrite detector create scalar standard_9" in result.stderr


def test_create_set_and_dry_run(tmp_path, monkeypatch):
    path = _catalog(tmp_path, monkeypatch)

    created = invoke(
        detector.command,
        [
            "create",
            "scalar",
            "custom",
            "--label",
            "Custom EDS",
            "--observation-angle",
            "100",
            "--dry-run",
        ],
    )
    assert_clean_result(created)
    assert "+[detectors.custom]" in created.stdout.replace(" ", "")
    assert "[detectors.custom]" not in path.read_text()

    created = invoke(
        detector.command,
        ["create", "scalar", "custom", "--observation-angle", "100"],
    )
    assert_clean_result(created, stdout="created detector custom\n")

    updated = invoke(
        detector.command,
        ["set", "custom", "--solid-angle", "0.02"],
    )
    assert_clean_result(updated, stdout="updated detector custom\n")
    assert "solid_angle_sr = 0.02" in path.read_text()


def test_scalar_options_validate_domains(tmp_path, monkeypatch):
    _catalog(tmp_path, monkeypatch)

    bad_acceptance = invoke(
        detector.command,
        ["set", "eds", "--polar-acceptance", "0"],
    )
    bad_solid_angle = invoke(
        detector.command,
        ["create", "scalar", "bad", "--solid-angle", "13"],
    )

    assert bad_acceptance.exit_code == 2
    assert "0<x<=180" in bad_acceptance.stderr
    assert bad_solid_angle.exit_code == 2
    assert "12.566" in bad_solid_angle.stderr


def test_create_and_set_validate_names_fields_and_overwrites(tmp_path, monkeypatch):
    path = _catalog(tmp_path, monkeypatch)
    original = path.read_text()

    empty = invoke(detector.command, ["create", "scalar", "empty", "--label", "Only label"])
    invalid = invoke(
        detector.command, ["create", "scalar", "bad name", "--observation-angle", "90"]
    )
    declined = invoke(
        detector.command,
        ["set", "eds", "--observation-angle", "100"],
        input="n\n",
    )

    assert empty.exit_code == 2
    assert "at least one detector-geometry option" in empty.stderr
    assert invalid.exit_code == 2
    assert "invalid detector name" in invalid.stderr
    assert declined.exit_code == 1
    assert "overwrite observation_angle_deg on detector eds" in declined.stderr
    assert path.read_text() == original


def test_preview_omits_unchanged_grid_aliases(_isolate_user_catalog):
    result = invoke(
        detector.command, ["create", "clone", "camera", "--from", "reference", "--dry-run"]
    )
    assert result.exit_code == 0
    assert "+[detectors.camera]" in result.stdout
    assert "-E_grid_line" not in result.stdout and "+E_grid_cxr" not in result.stdout
    assert not (_isolate_user_catalog / "detectors" / "camera.toml").exists()


def test_pixel_overwrite_confirms_and_dry_run_matches_change(tmp_path, monkeypatch):
    text = (
        _CATALOG
        + """
[detectors.camera]
distance_mm = 400.0
[detectors.camera.response]
kind = "timepix3"
bias_V = 10
"""
    )
    path = _catalog(tmp_path, monkeypatch, text)
    args = ["set", "camera", "--distance-mm", "0.5 m", "--response", "ideal"]
    declined = invoke(detector.command, args, input="n\n")
    assert declined.exit_code == 1
    assert "overwrite distance_mm, response on detector camera" in declined.stderr
    assert path.read_text() == text
    dry_run = invoke(detector.command, [*args, "--dry-run"])
    assert dry_run.exit_code == 0
    assert "+distance_mm = 500" in dry_run.stdout
    assert path.read_text() == text
    assert_clean_result(
        invoke(detector.command, [*args, "--yes"]), stdout="updated detector camera\n"
    )
    assert "distance_mm = 500" in path.read_text() and "bias_V" not in path.read_text()


def test_pixel_addition_only_prompts_when_it_replaces_stored_keys(tmp_path, monkeypatch):
    path = _catalog(
        tmp_path,
        monkeypatch,
        _CATALOG
        + """
[detectors.camera]
distance_mm = 400.0
[detectors.camera.acquisition]
hit_threshold_eV = 5.0
reporting_bins = "native"
""",
    )
    added = invoke(detector.command, ["set", "camera", "--exposure-s", "2"])
    assert_clean_result(added, stdout="updated detector camera\n")
    before = path.read_text()
    assert "exposure_s = 2" in before
    replace = invoke(
        detector.command, ["set", "camera", "--measured-edges-ev", "0,50,100"], input="n\n"
    )
    assert replace.exit_code == 1
    assert "overwrite acquisition on detector camera" in replace.stderr
    assert path.read_text() == before


def test_rename_updates_all_references_atomically(tmp_path, monkeypatch):
    path = _catalog(tmp_path, monkeypatch)

    renamed = invoke(detector.command, ["rename", "eds", "lab_eds"])

    assert_clean_result(renamed, stdout="renamed detector eds to lab_eds\n")
    text = path.read_text()
    assert "[detectors.eds]" not in text
    assert "[detectors.lab_eds]" in text
    attached = text.split("[profiles.attached]", 1)[1].split("\n[", 1)[0]
    assert 'detector = "lab_eds"' in attached


def test_delete_refuses_referenced_and_removes_orphan(tmp_path, monkeypatch):
    text = _CATALOG + "\n[detectors.orphan]\nobservation_angle_deg = 80.0\n"
    path = _catalog(tmp_path, monkeypatch, text)

    blocked = invoke(detector.command, ["delete", "eds", "-y"])
    preview = invoke(detector.command, ["delete", "orphan"])
    deleted = invoke(detector.command, ["delete", "orphan", "-o", "json", "-y"])

    assert blocked.exit_code == 1
    assert "still referenced by profiles: attached" in blocked.stderr
    assert_clean_result(preview)
    assert "-[detectors.orphan]" in preview.stdout.replace(" ", "")
    assert_clean_result(deleted)
    assert json.loads(deleted.stdout)["payload"] == {"deleted": "orphan"}
    assert "[detectors.orphan]" not in path.read_text()


def test_negative_measured_edge_is_a_usage_error_not_a_traceback():
    result = invoke(
        detector.command,
        ["create", "planar", "chip", "--distance-mm", "1", "--measured-edges-ev", "-1,5"],
    )

    assert result.exit_code == 2
    assert "measured edges values must be finite and nonnegative" in result.stderr


def test_set_point_replaces_acceptance_and_refuses_it_after(tmp_path, monkeypatch):
    """#624: --point stores kind = "point" and removes the acceptance fields."""
    import tomlkit

    path = _catalog(tmp_path, monkeypatch)
    result = invoke(detector.command, ["set", "eds", "--point", "--observation-angle", "0", "-y"])
    assert_clean_result(result)
    row = tomlkit.parse(path.read_text())["detectors"]["eds"]
    assert row.unwrap() == {"observation_angle_deg": 0.0, "kind": "point"}
    shown = invoke(detector.command, ["show", "eds"])
    assert_row(shown.stdout, "kind", "point (zero angular acceptance)")
    refused = invoke(detector.command, ["set", "eds", "--polar-acceptance", "1"])
    assert refused.exit_code == 2
    assert "point detector with no angular acceptance" in refused.stderr
    assert tomlkit.parse(path.read_text())["detectors"]["eds"].unwrap() == row.unwrap()


def test_point_excludes_acceptance_options(tmp_path, monkeypatch):
    path = _catalog(tmp_path, monkeypatch)
    before = path.read_text()
    result = invoke(detector.command, ["set", "eds", "--point", "--solid-angle", "0.1"])
    assert result.exit_code == 2
    assert "--point has no angular acceptance" in result.stderr
    assert path.read_text() == before
