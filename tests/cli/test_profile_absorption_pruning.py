"""``pyrite profile numerics absorption-pruning`` and the profile key (#1568)."""

import json
from dataclasses import replace

import pytest

from pyrite._absorption_pruning import AbsorptionPruning
from pyrite.api import build_configured_cases
from pyrite.campaign.config import default_settings, material_sweep
from pyrite.campaign.legacy import numerics_from_legacy
from pyrite.campaign.profiles import canonical_settings, dataset_identity, profile_run_settings
from pyrite.cli import _catalog_io
from pyrite.cli import command as root_command
from pyrite.materials._schema import MaterialConfigError
from pyrite.materials.catalog import load_material_catalog
from tests.helpers.cli import assert_clean_result, invoke
from tests.helpers.user_catalog import copy_full_catalog

_PROFILE = """materials = ["hbn"]
thickness_ang = {values = [10000.0]}
energy_keV = {values = [300.0]}
tilt_deg = {values = [45.0]}
tilt_azim_deg = {values = [180.0]}
cxr_histories = {values = [20]}
brem_histories = {values = [20]}
"""


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    root = tmp_path / "catalog"
    copy_full_catalog(root)
    (root / "profiles" / "prune.toml").write_text(_PROFILE)
    monkeypatch.setattr(_catalog_io, "_CATALOG_PATH", root)
    monkeypatch.setenv("PYRITE_CATALOG", str(root))
    load_material_catalog.cache_clear()
    yield root
    load_material_catalog.cache_clear()


def _prune(*args):
    return invoke(root_command, ["profile", "numerics", "absorption-pruning", *args])


def _file(catalog, name="prune"):
    return (catalog / "profiles" / f"{name}.toml").read_text()


def _stored(catalog, name="prune"):
    load_material_catalog.cache_clear()
    return load_material_catalog(catalog, profile=name).profile_absorption_pruning(name)


def _show(name="prune"):
    result = _prune("show", name, "-o", "json")
    assert_clean_result(result)
    envelope = json.loads(result.stdout)
    assert envelope["schema"] == "pyrite.profile.numerics.absorption-pruning.show"
    return envelope["payload"]


def test_help_names_the_threshold_its_default_and_the_bound():
    result = _prune("set", "--help")
    assert_clean_result(result)
    flat = " ".join(result.stdout.split())
    assert "--threshold T" in flat
    assert "Default 1e-08." in flat
    assert "omitted unattenuated source" in flat
    group = " ".join(invoke(root_command, ["profile", "numerics", "--help"]).stdout.split())
    assert "absorption-pruning" in group


def test_enable_set_show_reset_disable_round_trip(catalog):
    assert _stored(catalog) is None
    payload = _show()
    assert payload["enabled"] is False
    assert payload["model"] == AbsorptionPruning().model

    assert_clean_result(_prune("enable", "prune"), stdout=None)
    assert "absorption_pruning = true" in _file(catalog)
    assert _stored(catalog) == AbsorptionPruning()
    assert _prune("enable", "prune").stdout.startswith("profile prune: absorption pruning")

    assert_clean_result(_prune("set", "prune", "--threshold", "1e-10"))
    assert _stored(catalog) == AbsorptionPruning(threshold=1e-10)
    assert _show()["fields"] == [
        {"key": "threshold", "explicit": 1e-10, "effective": 1e-10, "source": "profile"},
        {"key": "lines", "explicit": None, "effective": False, "source": "built-in default"},
    ]
    assert_clean_result(_prune("set", "prune", "--lines"))
    assert _stored(catalog) == AbsorptionPruning(threshold=1e-10, lines=True)
    assert _show()["lines_model"] == AbsorptionPruning(lines=True).lines_model
    assert AbsorptionPruning(lines=True).lines_model in _prune("show", "prune").stdout
    assert_clean_result(_prune("reset", "prune", "lines"))
    assert _stored(catalog) == AbsorptionPruning(threshold=1e-10)
    assert "lines_model" not in _show()

    assert_clean_result(_prune("reset", "prune"))
    assert _stored(catalog) == AbsorptionPruning()  # reset never turns pruning off
    assert_clean_result(_prune("disable", "prune"))
    assert "absorption_pruning" not in _file(catalog)
    assert _stored(catalog) is None


def test_set_and_reset_need_an_enabled_profile(catalog):
    before = _file(catalog)
    refused = _prune("set", "prune", "--threshold", "1e-9")
    assert refused.exit_code == 2
    assert "pyrite profile numerics absorption-pruning enable prune" in refused.stderr
    assert _prune("reset", "prune").exit_code == 2
    assert _prune("set", "prune").exit_code == 2
    assert _file(catalog) == before


@pytest.mark.parametrize("command", ["enable", "set"])
@pytest.mark.parametrize("value", ["0", "1", "-1e-8", "nan", "inf", "tiny"])
def test_invalid_thresholds_are_usage_errors(catalog, value, command):
    if command == "set":
        assert_clean_result(_prune("enable", "prune"))
    before = _file(catalog)
    result = _prune(command, "prune", "--threshold", value)
    assert result.exit_code == 2
    assert "--threshold" in result.stderr
    assert _file(catalog) == before


def test_channeling_profile_is_refused_without_writing(catalog):
    path = catalog / "profiles" / "channeling_demo.toml"
    before = path.read_text()
    result = _prune("enable", "channeling_demo")
    assert result.exit_code == 1
    assert "absorption pruning does not support channeling" in result.stderr
    assert "Traceback" not in result.output
    assert path.read_text() == before


def test_hand_written_key_is_validated_at_catalog_load(catalog):
    profile = catalog / "profiles" / "prune.toml"
    for value, message in (
        ("{ threshold = 1e-8, factor = 2 }", "unknown field(s) ['factor']"),
        ('{ model = "other" }', "unknown field(s) ['model']"),
        ("false", "must be true (the qualified threshold) or a table"),
        ("{ threshold = 1.0 }", "threshold must lie in (0, 1)"),
        ('{ lines = "yes" }', "lines must be a bool"),
    ):
        profile.write_text(f"{_PROFILE}absorption_pruning = {value}\n")
        load_material_catalog.cache_clear()
        with pytest.raises(MaterialConfigError, match=r"profiles.prune.absorption_pruning") as err:
            load_material_catalog(catalog, profile="prune")
        assert message in str(err.value)


def _cases_and_identity(catalog):
    load_material_catalog.cache_clear()
    loaded = load_material_catalog(catalog, profile="prune")
    sweep = material_sweep("hbn", catalog_profile="prune")
    settings = profile_run_settings(default_settings(), "prune", loaded, sweep=sweep)
    cases = build_configured_cases(sweep, settings)
    identity = dataset_identity("hbn", settings, sweep, catalog_profile="prune")
    return settings, sweep, cases, identity


def test_profile_key_reaches_cases_and_identity_only_when_present(catalog):
    analog_settings, _sweep, analog_cases, analog_identity = _cases_and_identity(catalog)
    assert analog_settings.absorption_pruning is None
    assert all("absorption_pruning" not in case for case in analog_cases)
    # Absent key: nothing joins the payload, so pinned identities stay put.
    assert "absorption_pruning" not in json.dumps(analog_identity["resolved_parameters"])

    assert_clean_result(_prune("enable", "prune", "--threshold", "1e-9"))
    settings, sweep, cases, identity = _cases_and_identity(catalog)
    policy = AbsorptionPruning(threshold=1e-9)
    record = policy.to_dict()
    # Same payload as Numerics(absorption_pruning=...) on the Python route.
    assert cases == [replace(case, absorption_pruning=record) for case in analog_cases]
    assert numerics_from_legacy(sweep, settings).variance_reduction.absorption_pruning == policy
    assert identity["parameter_sha256"] != analog_identity["parameter_sha256"]
    assert identity["resolved_parameters"]["absorption_pruning"] == record
    assert "absorption_pruning" not in identity["resolved_parameters"]["settings"]
    assert not canonical_settings(settings)


def test_profile_without_the_key_keeps_an_incoming_policy(catalog):
    load_material_catalog.cache_clear()
    loaded = load_material_catalog(catalog, profile="prune")
    incoming = replace(default_settings(), absorption_pruning=AbsorptionPruning(threshold=1e-9))
    resolved = profile_run_settings(incoming, "prune", loaded)
    assert resolved.absorption_pruning == incoming.absorption_pruning
