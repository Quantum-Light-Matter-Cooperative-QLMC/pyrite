"""Regression tests for the profile-owned emission policy on ``pyrite run``.

The former ``--coherent/--incoherent`` CLI flags are gone: emission
(``incoherent``/``coherent``/``both``) is resolved from the profile onto
``Settings.emission`` and drives both the ``dataset_identity`` divergence key
and the canonical-stem collision guard. These tests inject the emission a
profile would resolve (via ``default_settings``) and assert the resulting stem
and digest, plus the absence of the removed flags."""

from dataclasses import replace

from click.testing import CliRunner

from pyrite import materials
from pyrite.cli.commands import scan as scan_cli
from pyrite.runs import scan


def _resolved_run(monkeypatch, argv, emission=None):
    """Invoke ``pyrite run`` and capture ``_resolved_run``'s output. When
    ``emission`` is given, wrap ``default_settings`` so the resolved profile
    reports that emission mode -- the profile-owned path that replaces the
    removed CLI flags."""
    captured = {}

    def capture(args):
        captured["run"] = scan._resolved_run(args, "hopg")

    monkeypatch.setattr(scan, "run", capture)
    if emission is not None:
        scan._load_runtime()
        base = scan.default_settings
        monkeypatch.setattr(
            scan,
            "default_settings",
            lambda *a, **k: replace(base(*a, **k), emission=emission),
        )
    result = CliRunner().invoke(
        scan_cli.command, ["standard", "-m", "hopg", *argv], catch_exceptions=False
    )
    assert result.exit_code == 0, result.output
    return captured["run"]


def test_default_run_is_incoherent_and_adaptive_with_a_hashed_stem(monkeypatch):
    from pyrite._precision import DEFAULT_PRECISION

    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [])

    assert settings.emission == "incoherent"
    assert settings.coherent_emission is False
    assert "emission" not in identity["resolved_parameters"]
    # standard runs adaptive counts by default (#361), so it is a hashed variant.
    assert settings.precision == DEFAULT_PRECISION
    assert stem.startswith("hopg@full-")


def test_coherent_profile_gets_qualified_stem_and_divergent_digest(monkeypatch):
    _s_def, _sw, id_def, _stem_def = _resolved_run(monkeypatch, [])
    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [], emission="coherent")

    assert settings.emission == "coherent"
    assert settings.coherent_emission is True
    # coherent joins the hash (divergence-only rule) and forces off canonical <material>
    assert identity["resolved_parameters"].get("emission") == "coherent"
    assert stem != "hopg"
    assert stem.startswith("hopg@full-")
    assert identity["parameter_sha256"] != id_def["parameter_sha256"]


def test_catalog_profile_transport_numerics_reach_run_identity(monkeypatch):
    _s_default, _sw_default, id_default, _stem_default = _resolved_run(monkeypatch, [])
    catalog = materials.CATALOG
    straggled_catalog = replace(
        catalog,
        profile_transport_numerics={
            **catalog.profile_transport_numerics,
            "standard": {
                "straggling": True,
                "energy_model": "midpoint",
                "max_dE_frac": 0.02,
            },
        },
    )
    monkeypatch.setattr(materials, "CATALOG", straggled_catalog)

    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [])

    assert settings.straggling is True
    assert settings.energy_model == "midpoint"
    assert settings.max_dE_frac == 0.02
    assert identity["resolved_parameters"]["transport_numerics"] == {
        "straggling": True,
        "energy_model": "midpoint",
        "max_dE_frac": 0.02,
        "inelastic_model": "shell-soft-hard",
        "inelastic_cutoff_eV": 50.0,
        "hard_loss_sampling_model": "safeguarded-newton-v1",
        "elastic_model": "elsepa",
        "elsepa_sampling_model": "geometric-quantile-v1",
        "atomic_electron_deflection": "kawrakow",
        "radiative_model": "bremslib-soft-hard",
        "hard_radiative_completion_model": "fp64-device-polar-v2",
        "radiative_moment_model": "radiative-moments-v1/positive-linear-log-energy-v1/rtol2e-4",
        "radiative_cutoff_eV": 1000.0,
    }
    assert stem.startswith("hopg@full-")
    assert identity["parameter_sha256"] != id_default["parameter_sha256"]


def test_both_profile_gets_qualified_stem_and_divergent_digest(monkeypatch):
    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [], emission="both")

    assert settings.emission == "both"
    assert settings.coherent_emission is True
    assert identity["resolved_parameters"].get("emission") == "both"
    assert stem != "hopg"
    assert stem.startswith("hopg@full-")


def test_three_emission_modes_never_collide(monkeypatch):
    _s_i, _sw_i, id_i, stem_i = _resolved_run(monkeypatch, [])
    _s_c, _sw_c, id_c, stem_c = _resolved_run(monkeypatch, [], emission="coherent")
    _s_b, _sw_b, id_b, stem_b = _resolved_run(monkeypatch, [], emission="both")

    stems = {stem_i, stem_c, stem_b}
    digests = {
        id_i["parameter_sha256"],
        id_c["parameter_sha256"],
        id_b["parameter_sha256"],
    }
    assert len(stems) == 3
    assert len(digests) == 3
    assert stem_i.startswith("hopg@full-")  # adaptive by default (#361)
    # Coherent and both keep fixed counts; only the incoherent run is adaptive.
    assert _s_i.precision is not None
    assert _s_c.precision is None and _s_b.precision is None


def test_coherent_incoherent_flags_are_removed():
    # The policy flags no longer exist -- Click rejects them as unknown options.
    for flag in ("--coherent", "--incoherent"):
        result = CliRunner().invoke(scan_cli.command, ["standard", "-m", "hopg", flag])
        assert result.exit_code == 2, result.output
        assert "no such option" in result.output.lower()


def test_help_no_longer_lists_coherent_incoherent():
    result = CliRunner().invoke(scan_cli.command, ["--help"])

    assert result.exit_code == 0
    assert "--coherent" not in result.output
    assert "--incoherent" not in result.output


def test_catalog_profile_emission_key_reaches_resolved_settings(monkeypatch):
    """End-to-end wiring check for ``CATALOG.profile_emission`` (set via ``pyrite
    profile set/add/remove --emission/--coherent/--incoherent``), as opposed to
    the other tests in this module which inject the emission by monkeypatching
    ``default_settings`` directly and never exercise the catalog lookup in
    ``scan._resolved_run``."""
    catalog = materials.CATALOG
    coherent_catalog = replace(
        catalog, profile_emissions={**catalog.profile_emissions, "standard": "coherent"}
    )
    monkeypatch.setattr(materials, "CATALOG", coherent_catalog)

    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [])

    assert settings.emission == "coherent"
    assert settings.coherent_emission is True
    assert identity["resolved_parameters"].get("emission") == "coherent"
    assert stem != "hopg"
    assert stem.startswith("hopg@full-")


def test_quick_run_is_incoherent_quick_stem(monkeypatch):
    # --quick resolves to the digest-free <material>_quick stem; emission stays
    # the profile default (incoherent). No coherent-quick collision to reject now
    # that emission is profile-owned rather than a transient flag.
    settings, _sweep, _identity, stem = _resolved_run(monkeypatch, ["--quick"])

    assert settings.emission == "incoherent"
    assert stem == "hopg_quick"


def test_temporal_profile_opt_in_is_divergence_only(monkeypatch):
    """#292: off adds no identity key; on gets its own digest, stem, and case key."""
    _s_def, sweep_def, id_def, stem_def = _resolved_run(monkeypatch, [])
    assert "temporal_profile" not in id_def["resolved_parameters"]

    scan._load_runtime()
    base = scan.default_settings
    monkeypatch.setattr(
        scan,
        "default_settings",
        lambda *a, **k: replace(base(*a, **k), temporal_profile=True),
    )
    settings, _sweep, identity, stem = _resolved_run(monkeypatch, [])

    assert settings.temporal_profile is True
    assert identity["resolved_parameters"]["temporal_profile"] is True
    assert identity["parameter_sha256"] != id_def["parameter_sha256"]
    assert stem != stem_def
    from pyrite.api import build_configured_cases

    cases = build_configured_cases(_sweep, settings)
    assert all(case["temporal_profile"] is True for case in cases)
    assert all("temporal_profile" not in case for case in build_configured_cases(sweep_def, _s_def))


def test_catalog_profile_precision_reaches_run_settings_identity_and_cases(monkeypatch):
    from pyrite.api import build_configured_cases
    from pyrite.config import AdaptiveSampling

    _s, _sw, id_fixed, _stem = _resolved_run(monkeypatch, [])
    policy = AdaptiveSampling(target_rse=0.1, min_histories=20, max_histories=60)
    catalog = materials.CATALOG
    monkeypatch.setattr(
        materials,
        "CATALOG",
        replace(
            catalog,
            profile_precisions={**catalog.profile_precisions, "standard": policy.to_dict()},
        ),
    )

    settings, sweep, identity, stem = _resolved_run(monkeypatch, [])

    assert settings.precision == policy
    assert (
        AdaptiveSampling.from_dict(identity["resolved_parameters"]["adaptive_precision"]) == policy
    )
    assert identity["parameter_sha256"] != id_fixed["parameter_sha256"]
    assert stem != "hopg"
    cases = build_configured_cases(sweep, settings)
    assert cases
    assert all(AdaptiveSampling.from_dict(case["adaptive_precision"]) == policy for case in cases)
    assert all(case["Ne"] == case["Ne_brem"] == 60 for case in cases)
