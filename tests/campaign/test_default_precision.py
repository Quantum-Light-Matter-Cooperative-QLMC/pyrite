"""The adaptive default and its fixed-count fallbacks (#361)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from pyrite import materials
from pyrite._precision import DEFAULT_JOINT_HISTORY_PRECISION, DEFAULT_PRECISION, Precision
from pyrite.api import build_configured_cases
from pyrite.campaign.config import default_settings, material_sweep
from pyrite.campaign.profiles import (
    dataset_identity,
    profile_precision_source,
    profile_run_settings,
)
from pyrite.config import AdaptiveSampling, FiberAverage


def _sweep(*, n_electrons=None, gdf=False, grooved=False):
    return SimpleNamespace(
        n_electrons=n_electrons,
        n_electrons_brem=None,
        beam=SimpleNamespace(
            source="gpt_gdf" if gdf else "analytic",
            imported_beam=lambda: object() if gdf else None,
        ),
        target=SimpleNamespace(entrance_face=object() if grooved else None),
    )


def _with_standard(monkeypatch, field, value):
    catalog = materials.CATALOG
    monkeypatch.setattr(
        materials,
        "CATALOG",
        replace(catalog, **{field: {**getattr(catalog, field), "standard": value}}),
    )


def test_default_policy_matches_the_recorded_decision():
    assert DEFAULT_PRECISION == Precision(
        target_rse=0.05,
        min_histories=200,
        max_histories=20_000,
        observables=("cxr", "brem"),
        # Brem stops independently, mirroring the CXR setup (#1398).
        brem_target_rse=0.05,
        brem_min_histories=200,
        brem_max_histories=20_000,
    )


def test_incomplete_brem_policy_error_names_the_profile(monkeypatch):
    legacy = {"target_rse": 0.1, "min_electrons": 40, "max_electrons": 80}
    legacy["observables"] = ["line", "brem"]
    _with_standard(monkeypatch, "profile_precisions", legacy)
    with pytest.raises(
        ValueError, match=r"profile 'standard': brem stopping requires brem_target_rse"
    ):
        materials.CATALOG.profile_precision("standard")


def test_a_plain_profile_runs_the_default_policy():
    settings = profile_run_settings(default_settings(), "standard", sweep=_sweep())
    assert settings.precision == DEFAULT_PRECISION
    assert profile_precision_source(settings, "standard", sweep=_sweep())[1] == "default"


def test_automatic_joint_history_profile_defaults_to_spectral_precision(monkeypatch):
    sweep = material_sweep(
        "hopg",
        n_families=None,
        mosaic=True,
        energy_keV=[300.0],
        thickness_ang=[5000.0],
        tilt_deg=[15.0],
        tilt_azim_deg=[180.0],
        cxr_fiber=FiberAverage(cutoff_invang=4.0, roll_sampling="history"),
        mosaic_route="mc-sampled",
        mosaic_nodes=1,
    )
    settings = profile_run_settings(default_settings(), "standard", sweep=sweep)
    assert profile_precision_source(settings, "standard", sweep=sweep) == (
        DEFAULT_JOINT_HISTORY_PRECISION,
        "default",
    )
    (case,) = build_configured_cases(sweep, settings)
    assert case.Ne == 100_000_000
    assert case.adaptive_precision == DEFAULT_JOINT_HISTORY_PRECISION.to_dict()
    identity = dataset_identity("hopg", settings, sweep)
    assert (
        identity["resolved_parameters"]["adaptive_sampling_model"]
        == "decision-points-spectral-sustained-v2"
    )
    explicit = AdaptiveSampling(target_rse=0.05, max_histories=300)
    _with_standard(monkeypatch, "profile_precisions", explicit.to_dict())
    assert profile_precision_source(settings, "standard", sweep=sweep) == (explicit, "profile")


def test_an_explicit_table_wins(monkeypatch):
    policy = AdaptiveSampling(target_rse=0.1, min_histories=20, max_histories=60)
    _with_standard(monkeypatch, "profile_precisions", policy.to_dict())
    precision, source = profile_precision_source(default_settings(), "standard")
    assert (precision, source) == (policy, "profile")


@pytest.mark.parametrize(
    "sweep, reason",
    [
        (_sweep(n_electrons=[450]), "fixed history counts"),
        (_sweep(gdf=True), "GDF"),
        (_sweep(grooved=True), "grooved"),
    ],
)
def test_per_material_routes_keep_fixed_counts(sweep, reason):
    precision, source = profile_precision_source(default_settings(), "standard", sweep=sweep)
    assert precision is None
    assert source.startswith("fixed: ") and reason in source


@pytest.mark.parametrize(
    "field, value, reason",
    [
        ("profile_transport_numerics", {"n_electrons": (450,)}, "fixed history counts"),
        ("profile_emissions", "coherent", "emission is 'coherent'"),
        ("profile_emissions", "both", "emission is 'both'"),
    ],
)
def test_profile_settings_keep_fixed_counts(monkeypatch, field, value, reason):
    _with_standard(monkeypatch, field, value)
    settings = profile_run_settings(default_settings(), "standard", sweep=_sweep())
    assert settings.precision is None
    assert reason in profile_precision_source(settings, "standard", sweep=_sweep())[1]


@pytest.mark.parametrize(
    "cascade",
    [
        {"secondary_threshold_eV": 1000.0},
        {"secondary_threshold_eV": 1.0e5, "pair_production_model": "penelope-2024"},
        {
            "secondary_threshold_eV": 1.0e5,
            "pair_production_model": "penelope-2024",
            "positron_transport": True,
        },
    ],
)
def test_cascades_run_the_default_policy(cascade):
    """Cascades sample whole primary histories, so they take the default (#1240)."""
    # Only the fields the resolver reads; a valid cascade Settings needs shell tables.
    fields = {
        "emission": "incoherent",
        "secondary_threshold_eV": None,
        "pair_production_model": None,
        "positron_transport": False,
    }
    settings = SimpleNamespace(**{**fields, **cascade})
    assert profile_precision_source(settings, "standard", sweep=_sweep()) == (
        DEFAULT_PRECISION,
        "default",
    )


def test_spread_beam_table_generation_rekeys_the_dataset(monkeypatch):
    """Resume is gated by the dataset digest, so the #1461 table range must move it."""
    from pyrite.campaign import profiles

    sweep = material_sweep(
        "hopg",
        n_families=2,
        energy_keV=[30.0],
        thickness_ang=[5000.0],
        tilt_deg=[15.0],
        tilt_azim_deg=[180.0],
    )
    spread = replace(sweep, beam=replace(sweep.beam, energy_spread_frac=0.01))
    settings = default_settings()
    marker = "beam_energy_table_model"
    assert marker not in dataset_identity("hopg", settings, sweep)["resolved_parameters"]
    current = dataset_identity("hopg", settings, spread)
    assert current["resolved_parameters"][marker] == "clamped-spread-bound-v1"
    (case, *_) = build_configured_cases(spread, settings)
    assert profiles.beam_table_markers(case) == {marker: "clamped-spread-bound-v1"}
    monkeypatch.setattr(profiles, "beam_table_markers", lambda case: {})
    old = dataset_identity("hopg", settings, spread)
    assert old["parameter_sha256"] != current["parameter_sha256"]
