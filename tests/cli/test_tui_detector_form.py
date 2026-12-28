"""UI-independent detector editor parsing, staging, parity and no-write paths."""

import shutil

import click
import pytest

from pyrite._catalog_layout import bundled_catalog, read_raw
from pyrite.cli import command
from pyrite.cli._unit_params import canonical_unit
from pyrite.cli.commands.detector import typed_create
from pyrite.cli.tui.detector_form import (
    BY_KEY,
    FIELDS,
    DetectorSession,
    FormError,
    fields_for,
    form_values,
    parse_field,
)
from tests.helpers.cli import assert_clean_result, invoke


def snapshot(path):
    return {
        str(file.relative_to(path)): file.read_bytes() for file in path.rglob("*") if file.is_file()
    }


def test_fields_mirror_typed_cli_options():
    group = typed_create
    for kind in ("scalar", "planar"):
        options = {
            param.name: param
            for param in group.commands[kind].params
            if param.name not in ("name", "source", "label", "dry_run")
        }
        specs = {spec.key: spec for spec in fields_for(kind)}
        assert set(specs) == set(options)
        for key, spec in specs.items():
            assert spec.flag in options[key].opts
            converter = options[key].type
            item = converter.types[0] if isinstance(converter, click.Tuple) else converter
            assert spec.unit == (canonical_unit(item) or "")
            if key != "pitch_mm":  # the CLI checks positivity in a callback
                assert spec.type.to_info_dict() == converter.to_info_dict()


def test_stored_rows_round_trip_through_editor_text():
    rows = read_raw(bundled_catalog())["detectors"]
    for name, row in rows.items():
        values = form_values(row)
        for spec in FIELDS:
            if spec.key in values:
                assert parse_field(spec.key, values[spec.key]) is not None, (name, spec.key)


@pytest.mark.parametrize(
    ("key", "text", "message"),
    [
        ("observation_angle_deg", "181", "180"),
        ("observation_angle_deg", "nan", "finite"),
        ("observation_angle_deg", "1 sr", "expected an angle"),
        ("solid_angle_sr", "0", "0"),
        ("solid_angle_sr", "1 rad", "solid angle"),
        ("shape", "256", "2 numbers"),
        ("pitch_mm", "50 um", "2 numbers"),
        ("pitch_mm", "0.5, 1 keV", "expected length"),
        ("pitch_mm", "0.05 nan", "finite"),
        ("offset_mm", "1,,2", "2 numbers"),
        ("measured_edges_ev", "-1,5", "nonnegative"),
        ("measured_edges_ev", "1,2 keV", "mixes bare numbers"),
        ("timepix_samples", "1.5", "integer"),
    ],
)
def test_field_errors_name_the_field_and_domain(key, text, message):
    with pytest.raises(FormError, match=message) as info:
        parse_field(key, text)
    assert key in info.value.fields


def test_blank_is_unset_and_pairs_accept_commas():
    assert parse_field("distance_mm", "  ") is None
    assert parse_field("offset_mm", "1, -2") == (1.0, -2.0)
    assert parse_field("offset_mm", "1 cm, -2 mm") == (10.0, -2.0)
    assert parse_field("pitch_mm", "55 um 0.1 mm") == pytest.approx((0.055, 0.1))
    assert parse_field("measured_range_ev", "0, 1 keV") == (0.0, 1000.0)
    assert parse_field("measured_edges_ev", "0,100 eV,2 keV") == [0.0, 100.0, 2000.0]
    mixed = form_values({"acquisition": {"measured_edges_eV": [0, 100, "2 keV"]}})
    assert parse_field("measured_edges_ev", mixed["measured_edges_ev"]) == [0.0, 100.0, 2000.0]


def test_field_errors_collect_without_staging():
    session = DetectorSession(bundled_catalog())
    with pytest.raises(FormError) as info:
        session.stage("create", "bad", {"distance_mm": "-1", "shape": "3"}, kind="planar")
    assert set(info.value.fields) == {"distance_mm", "shape"}
    with pytest.raises(FormError, match="timepix3"):
        session.stage(
            "create",
            "bad",
            {"distance_mm": "10", "response": "ideal", "timepix_bias_v": "50"},
            kind="planar",
        )


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"measured_edges_ev": "0"}, "at least two edges"),
        ({"measured_edges_ev": "1,1"}, "strictly increasing"),
        ({"measured_range_ev": "0 10"}, "go together"),
        ({"measured_bin_width_ev": "1", "measured_edges_ev": "0,2"}, "not both"),
        ({"reporting_bins": "native", "measured_edges_ev": "0,2"}, "conflicts"),
        ({"realization": "expected", "realization_seed": "0"}, "only to"),
    ],
)
def test_acquisition_validation_matches_cli(_isolate_user_catalog, values, message):
    before = snapshot(_isolate_user_catalog)
    session = DetectorSession(bundled_catalog())
    with pytest.raises(FormError, match=message) as error:
        session.stage("create", "bad", {"distance_mm": "10", **values}, kind="planar")
    args = ["detector", "create", "planar", "bad", "--distance-mm", "10"]
    for key, value in values.items():
        args.extend([BY_KEY[key].flag, *value.split()])
    result = invoke(command, args)
    assert result.exit_code == 2
    assert str(error.value) in result.stderr
    assert snapshot(_isolate_user_catalog) == before


def _replay_as(staged, name):
    """Run the staged edit's CLI equivalent on ``name``; return both stored rows."""
    for args in staged.cli_commands():
        assert_clean_result(invoke(command, [name if arg == staged.name else arg for arg in args]))
    rows = read_raw(bundled_catalog())["detectors"]
    return rows[staged.name], rows[name]


@pytest.mark.parametrize(
    ("mode", "kind", "values"),
    [
        ("create", "scalar", {"observation_angle_deg": "91 deg", "solid_angle_sr": "0.01 sr"}),
        (
            "create",
            "planar",
            {
                "label": "lab chip",
                "distance_mm": "25 cm",
                "polar_deg": "45 deg",
                "offset_mm": "-0.5 cm, 2 mm",
                "shape": "256 512",
                "pitch_mm": "110 um, 0.11 mm",
                "angular_shape": "2 2",
                "reconstruction": "bilinear_tile",
                "response": "timepix3",
                "timepix_bias_v": "100 V",
                "timepix_input_bin_ev": "0.1 keV",
                "timepix_output_bin_ev": "50 eV",
                "timepix_samples": "100",
                "timepix_seed": "0",
                "measured_edges_ev": "1 keV,2 keV,4 keV",
                "realization": "poisson",
                "exposure_s": "2000 ms",
                "realization_seed": "7",
            },
        ),
    ],
)
def test_create_serializes_like_cli(_isolate_user_catalog, mode, kind, values):
    session = DetectorSession(bundled_catalog())
    staged = session.stage(mode, "editor", values, kind=kind)
    session.save(staged)
    editor, batch = _replay_as(staged, f"batch_{staged.mode}")
    assert editor == batch
    directory = _isolate_user_catalog / "detectors"
    assert (directory / "editor.toml").read_bytes() == (
        directory / "batch_create.toml"
    ).read_bytes()


def test_clone_and_edit_patch_only_changed_fields_like_cli(_isolate_user_catalog):
    session = DetectorSession(bundled_catalog())
    initial = session.form("pixelated_reference")
    changed = {**initial, "distance_mm": "500", "measured_bin_width_ev": "50"}
    staged = session.stage(
        "clone", "editor", changed, source="pixelated_reference", initial=initial
    )
    assert "--measured-range-ev" in staged.cli_commands()[1]
    session.save(staged)
    editor, batch = _replay_as(staged, f"batch_{staged.mode}")
    assert editor == batch
    assert editor["distance_mm"] == 500
    assert editor["shape"] == [256, 256]

    session.reload()  # the CLI replay changed the catalog after this session read it
    initial = session.form("editor")
    staged = session.stage(
        "edit",
        "editor",
        {**initial, "realization": "poisson", "realization_seed": "3"},
        initial=initial,
    )
    session.save(staged)
    editor, batch = _replay_as(staged, "batch_clone")
    assert editor == batch
    assert editor["acquisition"]["seed"] == 3


def test_typing_validation_failure_cancel_and_readonly_never_write(_isolate_user_catalog):
    before = snapshot(_isolate_user_catalog)
    session = DetectorSession(bundled_catalog())
    staged = session.stage("create", "unsaved", {"observation_angle_deg": "90"}, kind="scalar")
    assert "+[detectors.unsaved]" in staged.diff().replace(" ", "")
    assert "E_grid_line" not in staged.diff()  # canonical vocabulary, no legacy noise
    initial = session.form("reference")
    with pytest.raises(FormError, match="read-only"):
        session.stage("edit", "reference", {**initial, "label": "x"}, initial=initial)
    with pytest.raises(FormError, match="no changes"):
        session.stage(
            "edit", "reference", session.form("reference"), initial=session.form("reference")
        )
    with pytest.raises(FormError, match="already exists"):
        session.stage("create", "Reference", {"observation_angle_deg": "1"}, kind="scalar")
    assert snapshot(_isolate_user_catalog) == before


def test_clearing_a_field_points_to_reset(_isolate_user_catalog):
    session = DetectorSession(bundled_catalog())
    session.save(session.stage("clone", "mine", {}, source="pixelated_reference"))
    initial = session.form("mine")
    with pytest.raises(FormError, match="detector reset") as info:
        session.stage("edit", "mine", {**initial, "exposure_s": ""}, initial=initial)
    assert info.value.fields == {"exposure_s": "clearing is not supported"}


def test_stale_draft_is_rejected_and_keeps_newer_catalog(_isolate_user_catalog):
    session = DetectorSession(bundled_catalog())
    staged = session.stage("create", "stale", {"observation_angle_deg": "90"}, kind="scalar")
    assert_clean_result(
        invoke(command, ["detector", "create", "scalar", "newer", "--observation-angle", "1"])
    )
    newer = snapshot(_isolate_user_catalog)
    with pytest.raises(FormError, match="changed while editing"):
        session.save(staged)
    assert snapshot(_isolate_user_catalog) == newer


def test_external_catalog_is_edited_in_place(tmp_path):
    from tests.helpers.user_catalog import copy_full_catalog

    selected = copy_full_catalog(tmp_path / "catalog")
    session = DetectorSession(selected)
    assert {entry.source for entry in session.entries()} == {"catalog"}
    initial = session.form("reference")
    staged = session.stage(
        "edit", "reference", {**initial, "solid_angle_sr": "0.002"}, initial=initial
    )
    assert staged.cli_commands()[0][:3] == ["--catalog", str(selected), "detector"]
    session.save(staged)
    assert read_raw(selected)["detectors"]["reference"]["solid_angle_sr"] == 0.002


def test_point_observer_exposes_only_its_angle_and_retains_kind(_isolate_user_catalog):
    session = DetectorSession(bundled_catalog())
    point = next(entry for entry in session.entries() if entry.name == "point")
    assert point.kind == "point"
    assert not point.writable
    assert [spec.key for spec in fields_for(point.kind)] == ["observation_angle_deg"]
    initial = session.form(point.name)
    staged = session.stage(
        "clone", "observer", {**initial, "label": "test point"}, source=point.name, initial=initial
    )
    session.save(staged)
    assert _replay_as(staged, "batch_point")[0]["kind"] == "point"
    session.reload()
    initial = session.form("observer")
    with pytest.raises(FormError, match="no angular acceptance"):
        session.stage("edit", "observer", {**initial, "solid_angle_sr": "0.1"}, initial=initial)
    staged = session.stage(
        "edit", "observer", {**initial, "observation_angle_deg": "12 deg"}, initial=initial
    )
    session.save(staged)
    editor, batch = _replay_as(staged, "batch_point")
    assert (
        editor == batch == {"label": "test point", "kind": "point", "observation_angle_deg": 12.0}
    )


def test_preserve_unsupported_response_fields_and_stored_units(_isolate_user_catalog):
    directory = _isolate_user_catalog / "detectors"
    directory.mkdir(exist_ok=True)
    original = directory / "nested.toml"
    original.write_text(
        'distance_mm = "10 cm"\npitch_mm = ["55 um", "0.1 mm"]\n'
        '[response]\nkind = "timepix3"\n[response.numerics]\nn_mc = 100\nseed = 0\n'
    )
    before = snapshot(directory)
    session = DetectorSession(bundled_catalog())
    initial = session.form("nested")
    assert parse_field("pitch_mm", initial["pitch_mm"]) == pytest.approx((0.055, 0.1))
    with pytest.raises(FormError, match="remove settings"):
        session.stage("edit", "nested", {**initial, "response": "ideal"}, initial=initial)
    staged = session.stage(
        "clone", "copy", {**initial, "timepix_bias_v": "50 V"}, source="nested", initial=initial
    )
    assert snapshot(directory) == before
    assert session.form("nested") == initial
    session.save(staged)
    editor, batch = _replay_as(staged, "batch_copy")
    assert editor == batch
    assert editor["response"] == {
        "kind": "timepix3",
        "bias_v": 50,
        "numerics": {"n_mc": 100, "seed": 0},
    }
    assert editor["distance_mm"] == "10 cm"
    assert editor["pitch_mm"] == ["55 um", "0.1 mm"]
    assert original.read_bytes() == before["nested.toml"]


def test_changed_layer_before_review_never_retargets_draft(
    _isolate_user_catalog, tmp_path, monkeypatch
):
    before = snapshot(_isolate_user_catalog)
    session = DetectorSession(bundled_catalog())
    staged = session.stage("clone", "pending", {}, source="reference")
    other = shutil.copytree(_isolate_user_catalog, tmp_path / "other")
    monkeypatch.setenv("PYRITE_USER_CATALOG", str(other))
    with pytest.raises(FormError, match="changed while editing"):
        session.stage("clone", "mine", {}, source="reference")
    with pytest.raises(FormError, match="changed while editing"):
        session.save(staged)
    assert snapshot(_isolate_user_catalog) == snapshot(other) == before


def test_first_use_review_does_not_create_layer(tmp_path, monkeypatch):
    other = tmp_path / "absent"
    monkeypatch.setenv("PYRITE_USER_CATALOG", str(other))
    session = DetectorSession(bundled_catalog())
    staged = session.stage("clone", "first", {}, source="reference")
    assert "+[detectors.first]" in staged.diff().replace(" ", "")
    assert not other.exists()


def test_invalid_stored_values_do_not_crash_browsing_or_write(_isolate_user_catalog):
    directory = _isolate_user_catalog / "detectors"
    directory.mkdir(exist_ok=True)
    (directory / "bad.toml").write_text(
        'distance_mm = 10.0\nresponse = "malformed"\n[acquisition]\nmeasured_edges_eV = 4\n'
    )
    before = snapshot(directory)
    session = DetectorSession(bundled_catalog())
    assert session.form("bad")["measured_edges_ev"] == "4"
    with pytest.raises(FormError, match="response must be a TOML table"):
        session.stage("edit", "bad", {"response": "ideal"})
    with pytest.raises(FormError, match="unknown detector"):
        session.stage("clone", "mine", {}, source="unknown")
    assert snapshot(directory) == before
