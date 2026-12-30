"""Named numerics presets, run provenance and remote/worker parity (#663, ADR-0021)."""

import json
import pickle
from argparse import Namespace
from dataclasses import replace

import pytest

import pyrite
from pyrite._catalog_layout import bundled_catalog, read_raw
from pyrite._cxr_vocabulary import catalog_key
from pyrite._precision import DEFAULT_PRECISION
from pyrite.cli import command
from pyrite.materials import MaterialConfigError, load_material_catalog
from pyrite.materials.catalog import _refresh_default_catalog
from tests.helpers.cli import assert_clean_result, assert_table_row, invoke


def member(profile):
    catalog = load_material_catalog(profile=profile)
    return (catalog.profile_materials(profile) or catalog.material_keys)[0]


def ok(*args):
    result = invoke(command, list(args))
    assert result.exit_code == 0, result.stderr
    assert_clean_result(result)
    return result


def payload(*args):
    return json.loads(ok(*args, "-o", "json").stdout)["payload"]


def profile_row(name):
    return read_raw(bundled_catalog())["profiles"][name]


def resolved(profile):
    from pyrite.runs.scan import _resolved_run

    _refresh_default_catalog(load_material_catalog())
    material = member(profile)
    args = Namespace(
        quick=False,
        catalog_profile=profile,
        detector_id=None,
        high_energy_floor_map={},
    )
    return _resolved_run(args, material)[2]


def write_preset(layer, table, name, text):
    (layer / table).mkdir(exist_ok=True)
    (layer / table / f"{name}.toml").write_text(text)


def test_bundled_numerics_reference_restates_built_ins():
    assert pyrite.config.load_numerics("default") == pyrite.Numerics()
    refused = invoke(command, ["numerics", "set", "default", "--mosaic-nodes", "7"])
    assert refused.exit_code == 1
    assert "pyrite numerics create NAME --from default" in refused.stderr


def test_unit_bearing_physics_preset_resolves_to_canonical_values(_isolate_user_catalog):
    write_preset(
        _isolate_user_catalog,
        "physics",
        "unit-inputs",
        'inelastic_cutoff_eV = "0.05 keV"\n',
    )

    physics = pyrite.config.load_physics("unit-inputs", catalog=load_material_catalog())
    assert physics.inelastic_cutoff_eV == 50.0


def test_unit_bearing_physics_preset_rejects_wrong_dimensions(_isolate_user_catalog):
    write_preset(
        _isolate_user_catalog,
        "physics",
        "bad-units",
        'inelastic_cutoff_eV = "2 nm"\n',
    )

    with pytest.raises(MaterialConfigError, match=r"physics\.inelastic_cutoff_eV.*energy"):
        load_material_catalog()


def test_presets_have_no_channeling_section(_isolate_user_catalog):
    # Channeling is the profile-only [channeling] table (#1017).
    write_preset(_isolate_user_catalog, "numerics", "zone", "channeling_dz_ang = 100.0\n")
    with pytest.raises(MaterialConfigError, match="channeling_dz_ang"):
        load_material_catalog()
    refused = invoke(command, ["numerics", "create", "z", "--channeling-dz-ang", "100"])
    assert refused.exit_code == 2
    assert "pyrite profile numerics set PROFILE --channeling-dz-ang" in refused.stderr


def test_numerics_preset_resolves_into_profiles_with_provenance(_isolate_user_catalog):
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("numerics", "create", "fast", "--cxr-histories", "200", "--mosaic-nodes", "7")
    ok("profile", "set", "campaign", "--numerics", "fast")

    catalog = load_material_catalog(profile="campaign")
    material = member("campaign")
    assert catalog.material(material).scan.n_electrons == (200,)
    shown = payload("profile", "numerics", "show", "campaign")
    sources = {row["key"]: row["source"] for group in shown["groups"] for row in group["fields"]}
    assert shown["preset"] == "fast"
    assert sources["n_electrons"] == "preset fast"
    assert sources["mosaic_nodes"] == "preset fast"
    assert sources["n_electrons_brem"] == "default"
    summary = payload("profile", "show", "campaign")
    assert summary["presets"] == {"physics": None, "numerics": "fast"}

    numerics = pyrite.config.load_numerics("fast", catalog=load_material_catalog())
    expected = replace(
        pyrite.Numerics(),
        sampling=pyrite.config.FixedSampling(cxr_histories=200),
        radiation=replace(
            pyrite.Numerics().radiation,
            cxr_reflections=pyrite.config.CxrReflections(mosaic_nodes=7),
        ),
    )
    assert numerics == expected
    assert pickle.loads(pickle.dumps(numerics)) == numerics


def test_profile_sampling_policy_replaces_the_presets_whole_group(_isolate_user_catalog):
    write_preset(
        _isolate_user_catalog,
        "numerics",
        "adaptive",
        "mosaic_nodes = 7\n[adaptive_sampling]\n" + _precision_toml(),
    )
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("profile", "set", "campaign", "--numerics", "adaptive")
    summary = payload("profile", "show", "campaign")
    assert summary["adaptive_sampling"]["source"] == "preset adaptive"

    ok("profile", "numerics", "set", "campaign", "--cxr-histories", "300")
    catalog = load_material_catalog(profile="campaign")
    assert catalog.profile_precision("campaign") is None
    assert catalog.profile_numerics("campaign")["mosaic_nodes"] == 7
    assert payload("profile", "show", "campaign")["adaptive_sampling"]["source"] != (
        "preset adaptive"
    )


def test_numerics_cli_switches_sampling_in_both_directions(_isolate_user_catalog):
    ok(
        "numerics",
        "create",
        "budget",
        "--cxr-histories",
        "200",
        "--brem-histories",
        "60",
        "--mosaic-nodes",
        "7",
    )
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("profile", "set", "campaign", "--numerics", "budget")
    path = _isolate_user_catalog / "numerics" / "budget.toml"
    before = path.read_text()

    preview = ok("numerics", "set", "budget", "--sampling", "adaptive", "--dry-run")
    assert "adaptive_sampling" in preview.stdout
    assert path.read_text() == before
    conflict = invoke(
        command, ["numerics", "set", "budget", "--target-rse", "0.1", "--cxr-histories", "500"]
    )
    assert conflict.exit_code == 2
    assert path.read_text() == before

    ok("numerics", "set", "budget", "--sampling", "adaptive", "--target-rse", "0.03")
    row = read_raw(bundled_catalog())["numerics"]["budget"]
    assert "cxr_histories" not in row and "brem_histories" not in row
    assert row["adaptive_sampling"]["target_rse"] == 0.03
    assert row["mosaic_nodes"] == 7
    shown = ok("numerics", "show", "budget").stdout
    assert "adaptive" in shown and "target_rse" in shown
    fields = payload("numerics", "show", "budget")["fields"]
    assert {"n_electrons", "n_electrons_brem"}.isdisjoint(row["key"] for row in fields)
    assert payload("profile", "show", "campaign")["adaptive_sampling"]["source"] == "preset budget"

    ok("numerics", "set", "budget", "--observable", "cxr")
    sampling = pyrite.config.load_numerics("budget", catalog=load_material_catalog()).sampling
    assert isinstance(sampling, pyrite.config.AdaptiveSampling)
    assert sampling.target_rse == 0.03 and sampling.observables == ("cxr",)

    ok("numerics", "create", "fixed-copy", "--from", "budget", "--brem-histories", "80")
    sampling = pyrite.config.load_numerics("fixed-copy", catalog=load_material_catalog()).sampling
    assert sampling == pyrite.config.FixedSampling(brem_histories=80)
    ok("numerics", "set", "budget", "--sampling", "fixed")
    row = read_raw(bundled_catalog())["numerics"]["budget"]
    assert "adaptive_sampling" not in row
    assert row["cxr_histories"] == 450 and row["brem_histories"] == 100
    assert row["mosaic_nodes"] == 7
    assert payload("profile", "show", "campaign")["adaptive_sampling"]["effective"] is None


def _precision_toml():
    values = DEFAULT_PRECISION.to_dict()
    lines = []
    for key, value in values.items():
        key = catalog_key(key)
        if value is None:
            continue
        if isinstance(value, str):
            lines.append(f'{key} = "{value}"')
        elif isinstance(value, bool):
            lines.append(f"{key} = {str(value).lower()}")
        elif isinstance(value, list | tuple):
            lines.append(f"{key} = {json.dumps(list(value))}")
        else:
            lines.append(f"{key} = {value}")
    return "\n".join(lines) + "\n"


def test_adoption_keeps_identity_and_records_preset_provenance(_isolate_user_catalog):
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("profile", "physics", "set", "campaign", "--straggling")
    ok("profile", "numerics", "set", "campaign", "--mosaic-nodes", "7")
    before = resolved("campaign")
    assert "presets" not in before

    ok("physics", "adopt", "campaign", "my-physics")
    ok("numerics", "adopt", "campaign", "my-numerics")
    row = profile_row("campaign")
    assert row["physics"] == "my-physics" and row["numerics"] == "my-numerics"
    assert "straggling" not in row and "mosaic_nodes" not in row

    adopted = resolved("campaign")
    assert adopted["parameter_sha256"] == before["parameter_sha256"]
    labels = adopted["presets"]
    assert labels["physics"]["name"] == "my-physics"
    assert labels["numerics"]["name"] == "my-numerics"

    ok("numerics", "rename", "my-numerics", "shared")
    renamed = resolved("campaign")
    assert renamed["parameter_sha256"] == before["parameter_sha256"]
    assert renamed["presets"]["numerics"] == {
        "name": "shared",
        "sha256": labels["numerics"]["sha256"],
    }

    ok("numerics", "set", "shared", "--mosaic-nodes", "9")
    edited = resolved("campaign")
    assert edited["parameter_sha256"] != before["parameter_sha256"]
    assert edited["presets"]["numerics"]["sha256"] != labels["numerics"]["sha256"]


def test_adopt_keeps_multi_value_trial_grids_on_the_profile(_isolate_user_catalog):
    ok("profile", "create", "campaign", "--from", "quickstart")
    profile = _isolate_user_catalog / "profiles" / "campaign.toml"
    # Root keys must precede the profile's sub-tables.
    profile.write_text(
        "cxr_histories = {values = [100, 200]}\nmosaic_nodes = 7\n" + profile.read_text()
    )
    ok("numerics", "adopt", "campaign", "mine")
    # On disk, electron counts use the canonical ``cxr_histories`` spelling.
    row = profile_row("campaign")
    assert row["cxr_histories"] == {"values": [100, 200]}
    assert "mosaic_nodes" not in row
    preset = read_raw(bundled_catalog())["numerics"]["mine"]
    assert "cxr_histories" not in preset and preset["mosaic_nodes"] == 7


def test_user_presets_ship_to_remote_jobs(_isolate_user_catalog):
    from pyrite.remote.transport import _user_catalog_entries

    write_preset(_isolate_user_catalog, "physics", "mine", "straggling = true\n")
    write_preset(_isolate_user_catalog, "numerics", "mine", "mosaic_nodes = 7\n")
    shipped = {name for name, _path in _user_catalog_entries()}
    assert any(name.endswith("physics/mine.toml") for name in shipped)
    assert any(name.endswith("numerics/mine.toml") for name in shipped)


def test_loaded_physics_survives_worker_serialization():
    physics = pyrite.config.load_physics("electron-standard")
    assert pickle.loads(pickle.dumps(physics)) == physics


@pytest.mark.parametrize("flag", ["--cxr-electrons", "--cxr-trials", "--brem-electrons"])
def test_numerics_preset_removed_budget_flags_name_histories(_isolate_user_catalog, flag):
    result = invoke(command, ["numerics", "create", "fast", flag, "200"])
    assert result.exit_code == 2
    assert f"{flag} was removed; use --{flag.split('-')[2]}-histories" in result.stderr


def test_math_mode_preset_and_profile_key(_isolate_user_catalog):
    """``math`` (#1468) is a numerics preset/profile key that lowers to KernelTuning."""
    ok("numerics", "create", "fastmath", "--math", "fast")
    numerics = pyrite.config.load_numerics("fastmath", catalog=load_material_catalog())
    assert numerics.execution.math == "fast"
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("profile", "set", "campaign", "--numerics", "fastmath")
    catalog = load_material_catalog(profile="campaign")
    assert catalog.profile_numerics("campaign")["math"] == "fast"
    from pyrite.campaign.config import default_settings
    from pyrite.campaign.profiles import profile_run_settings

    assert profile_run_settings(default_settings(), "campaign", catalog).math == "fast"
    ok("profile", "numerics", "set", "campaign", "--math", "reproducible")
    catalog = load_material_catalog(profile="campaign")
    assert catalog.profile_numerics("campaign")["math"] == "reproducible"
    refused = invoke(command, ["profile", "numerics", "set", "campaign", "--math", "exact"])
    assert refused.exit_code == 2


def test_math_mode_inspection_tracks_preset_override_and_reset(monkeypatch):
    monkeypatch.setenv("PYRITE_MATH", "reproducible")
    ok("numerics", "create", "accelerated", "--math", "fast")
    ok("profile", "create", "campaign", "--from", "quickstart")
    ok("profile", "set", "campaign", "--numerics", "accelerated")

    def profile_math():
        groups = payload("profile", "numerics", "show", "campaign")["groups"]
        execution = next(group for group in groups if group["name"] == "execution")
        return next(row for row in execution["fields"] if row["key"] == "math")

    fields = payload("numerics", "show", "accelerated")["fields"]
    preset = next(row for row in fields if row["key"] == "math")
    assert preset["effective"] == "fast"
    assert preset["source"] == "preset accelerated"
    assert_table_row(
        ok("numerics", "show", "accelerated").stdout, "math mode", "fast preset:accelerated"
    )
    assert profile_math() == preset
    ok("profile", "numerics", "set", "campaign", "--math", "reproducible")
    override = {"explicit": "reproducible", "effective": "reproducible", "source": "profile"}
    assert profile_math() == {**preset, **override}
    assert payload("profile", "show", "campaign")["math"] == override
    assert_table_row(ok("profile", "show", "campaign").stdout, "math", "reproducible profile")
    assert all(
        row["key"] != "math" for row in payload("profile", "physics", "show", "campaign")["fields"]
    )
    ok("profile", "numerics", "reset", "campaign", "math")
    assert profile_math() == preset
    assert_table_row(
        ok("profile", "numerics", "show", "campaign").stdout, "math mode", "fast preset:accelerated"
    )


def test_unpinned_math_preview_follows_local_defaults_without_pinning(monkeypatch):
    from pyrite.console import config

    monkeypatch.delenv("PYRITE_MATH", raising=False)
    assert_table_row(ok("numerics", "show", "default").stdout, "math mode", "reproducible default")
    config.set_stored("numerics.math", "fast")
    assert_table_row(
        ok("profile", "numerics", "show", "quickstart").stdout, "math mode", "fast config"
    )
    monkeypatch.setenv("PYRITE_MATH", "reproducible")
    assert payload("profile", "show", "quickstart")["math"] == {
        "explicit": None,
        "effective": "reproducible",
        "source": "PYRITE_MATH",
    }
    assert pyrite.config.load_numerics("default").execution.math is None


def test_invalid_local_math_only_affects_views_that_need_it(monkeypatch):
    ok("numerics", "create", "pinned", "--math", "fast")
    monkeypatch.setenv("PYRITE_MATH", "invalid")
    shown = invoke(command, ["profile", "numerics", "show", "quickstart", "-o", "json"])
    assert_clean_result(shown, exit_code=1)
    failure = json.loads(shown.stdout)
    assert failure["schema"] == "cxr.profile.numerics.show"
    assert "PYRITE_MATH" in failure["errors"][0]["message"]
    assert_table_row(ok("numerics", "show", "pinned").stdout, "math mode", "fast preset:pinned")
    ok("profile", "physics", "show", "quickstart")
    ok("physics", "show", "electron-standard")


@pytest.mark.parametrize(
    ("override", "environment", "expected"),
    [(None, "reproducible", "fast"), ("reproducible", "fast", "reproducible")],
)
def test_pixel_profile_and_python_lower_the_same_math_mode(
    monkeypatch, override, environment, expected
):
    from pyrite import api
    from pyrite.campaign.profiles import case_content_key
    from pyrite.cli import _catalog_io
    from pyrite.cli.commands._simulation import resolve_scene

    monkeypatch.setenv("PYRITE_MATH", environment)
    ok("numerics", "create", "accelerated", "--math", "fast")
    ok("profile", "create", "camera", "--from", "pixelated_detector_demo")
    ok("profile", "set", "camera", "--numerics", "accelerated")
    if override:
        ok("profile", "numerics", "set", "camera", "--math", override)
    _, document = _catalog_io.catalog_text()
    configured = resolve_scene(document, "hopg", "camera")

    def lower(numerics):
        return api.build_case(
            configured.scene,
            physics=configured.physics,
            numerics=numerics,
            observation=configured.observation,
        )

    preset = pyrite.config.load_numerics("accelerated", catalog=load_material_catalog())
    tuning = preset.execution if override is None else pyrite.config.KernelTuning(math=override)
    direct = lower(replace(configured.numerics, execution=tuning))
    actual = lower(configured.numerics)
    assert actual.get("math", "reproducible") == expected
    assert case_content_key(actual, xsgen_tables={}) == case_content_key(direct, xsgen_tables={})
    assert api.run_provenance(actual, {})["math"]["mode"] == expected
