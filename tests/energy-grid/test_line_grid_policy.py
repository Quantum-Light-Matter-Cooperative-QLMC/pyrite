"""Automatic case-local line-grid resolution: bandwidth, precedence, identity.

Issue #101. These tests pin the contract that a valid material at a supported
beam energy runs without `pyrite material energy-grid derive` and without an
installed exact-energy row, and that every result-affecting policy value moves
case identity.
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite._cxr_grid_policy import (
    AUTOMATIC_BANDWIDTH_POLICY,
    DEFAULT_RTOL,
    LINE_NYQUIST_OVERSAMPLING,
    NYQUIST_RESOLUTION_POLICY,
    OBSERVABLE_CLASSES,
    UNIFORM_RESOLUTION_POLICIES,
    CxrGridToleranceError,
    coordinate_cache_key,
    cxr_start_eV,
    kinematic_cxr_stop_eV,
    resolve_cxr_grid_policy,
    resolved_coordinates,
)
from pyrite._energy_grid_encoding import decode_energy_grid
from pyrite.campaign.config import material_sweep
from pyrite.campaign.profiles import case_content_key
from pyrite.campaign.sweep import build_cases
from pyrite.config import RadiationNumerics
from pyrite.materials.crystal import (
    CRYSTALS,
    HBARC_EV_ANG,
    M_E_EV,
    beta_from_Ee,
    reciprocal_g_vector,
)

_ENV_NAMES = (
    "PYRITE_ENERGY_GRID_RTOL",
    "PYRITE_ENERGY_GRID_RTOL_INTRINSIC_SOURCE",
    "PYRITE_ENERGY_GRID_RTOL_DETECTED_COUNTS",
    "PYRITE_ENERGY_GRID_MAX_SPACING_EV",
    "PYRITE_ENERGY_GRID_ULPS",
    "PYRITE_ENERGY_GRID_MAX_POINTS",
)


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch):
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _uncovered_energy_sweep(energy_keV=77.0):
    """A hopg sweep at a beam energy no stored ``cxr_by_energy`` row covers."""
    sweep = material_sweep("hopg")
    assert energy_keV not in {float(e) for e in sweep.energy_bins.cxr_by_energy}
    return replace(sweep, beam=replace(sweep.beam, energy_keV=energy_keV))


def _stored_energy_sweep():
    """An explicit stored-row fixture independent of bundled catalog defaults.

    Two explicit families keep the fixed-set route: an automatic selection
    (fiber HOPG since #1301) always resolves its grid automatically.
    """
    sweep = replace(material_sweep("hopg"), n_families=2)
    stored = np.linspace(10.0, 2600.0, 864)
    return (
        replace(
            sweep,
            beam=replace(sweep.beam, energy_keV=30.0),
            energy_bins=replace(sweep.energy_bins, cxr_by_energy={30.0: stored}),
        ),
        stored,
    )


def test_automatic_case_identity_and_grids_are_stable():
    before = build_cases(_uncovered_energy_sweep(), n_electrons=2, n_electrons_brem=2)[0]
    after = build_cases(_uncovered_energy_sweep(), n_electrons=2, n_electrons_brem=2)[0]
    assert case_content_key(after) == case_content_key(before)
    np.testing.assert_array_equal(after["E_grid"], before["E_grid"])
    np.testing.assert_array_equal(after["E_grid_brem"], before["E_grid_brem"])


# ---- physics: the kinematic bandwidth bound ---------------------------------
def test_leaf_constants_match_the_materials_package():
    """The leaf restates hbar*c and m_e c^2 to stay dependency-free; they must
    not drift from the values the line kernels actually use."""
    from pyrite import _cxr_grid_policy as policy

    assert policy._HBARC_EV_ANG == HBARC_EV_ANG
    assert policy._ELECTRON_REST_EV == M_E_EV


def test_kinematic_stop_bounds_the_resonance_over_random_directions():
    """Validation: line-grid-kinematic-bandwidth.

    The bound must hold for EVERY emission/observation direction pair, not just
    the nominal geometry: multiple scattering may point an electron anywhere.
    """
    rng = np.random.default_rng(20261101)
    g_mag = 3.745
    for energy_keV in (30.0, 100.0, 300.0):
        stop = kinematic_cxr_stop_eV([g_mag], energy_keV, round_to_eV=1e-9)
        beta = beta_from_Ee(energy_keV * 1.0e3)
        directions = rng.normal(size=(4000, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        g_vec = np.array([0.0, 0.0, g_mag])
        for v_hat, n_hat in zip(directions[::2], directions[1::2], strict=True):
            denominator = 1.0 - beta * float(v_hat @ n_hat)
            if denominator <= 0.0:
                continue
            resonance = HBARC_EV_ANG * beta * float(v_hat @ g_vec) / denominator
            assert resonance <= stop * (1.0 + 1e-12)


def test_kinematic_stop_is_attained_and_matches_reference_values():
    """Validation: line-grid-kinematic-bandwidth.

    The bound is the exact supremum: v_hat = n_hat = g_hat reaches it. Reference
    values use CODATA hbar c and m_e c^2 independently of the module constants,
    with |g| = 2 pi / 1.677 Å (2026-11-11 fresh-context verification).
    """
    hbarc_ev_ang = 1973.269804
    rest_ev = 510998.95
    g_mag = 2.0 * np.pi / 1.677
    for energy_keV, unrounded, rounded in (
        (30.0, 3614.755, 3700.0),
        (300.0, 25689.817, 25700.0),
        (1000.0, 118083.994, 118100.0),
    ):
        gamma = 1.0 + energy_keV * 1.0e3 / rest_ev
        beta = np.sqrt(1.0 - 1.0 / gamma**2)
        aligned = hbarc_ev_ang * beta * g_mag / (1.0 - beta)
        assert aligned == pytest.approx(unrounded, abs=1e-3)
        assert kinematic_cxr_stop_eV([g_mag], energy_keV, round_to_eV=1e-9) == pytest.approx(
            aligned, rel=1e-12
        )
        assert kinematic_cxr_stop_eV([g_mag], energy_keV) == rounded


def test_kinematic_stop_scales_linearly_with_g_and_vanishes_with_beta():
    single = kinematic_cxr_stop_eV([1.0], 100.0, round_to_eV=1e-9)
    doubled = kinematic_cxr_stop_eV([2.0], 100.0, round_to_eV=1e-9)
    assert doubled == pytest.approx(2.0 * single)
    assert kinematic_cxr_stop_eV([1.0], 1e-6, round_to_eV=1e-12) < single * 1e-3


def test_kinematic_stop_refuses_empty_or_nonphysical_inputs():
    with pytest.raises(ValueError, match="at least one positive"):
        kinematic_cxr_stop_eV([], 100.0)
    with pytest.raises(ValueError, match="finite and positive"):
        kinematic_cxr_stop_eV([1.0], -1.0)


def test_line_start_convention_matches_the_catalog():
    assert cxr_start_eV(60.0) == 10.0
    assert cxr_start_eV(60.1) == 50.0


# ---- precedence -------------------------------------------------------------
def test_built_in_defaults_are_per_observable():
    policy = resolve_cxr_grid_policy(start_eV=10.0, stop_eV=1000.0)
    assert dict(policy.rtol) == dict(DEFAULT_RTOL)
    assert policy.max_points == 600_000
    assert len(set(dict(policy.rtol).values())) == len(OBSERVABLE_CLASSES)
    assert dict(policy.sources)["rtol.intrinsic_source"] == "built-in default"


def test_global_environment_rtol_is_a_fallback_not_an_override(monkeypatch):
    monkeypatch.setenv("PYRITE_ENERGY_GRID_RTOL", "0.05")
    monkeypatch.setenv("PYRITE_ENERGY_GRID_RTOL_INTRINSIC_SOURCE", "0.002")
    policy = resolve_cxr_grid_policy(start_eV=10.0, stop_eV=1000.0)
    rtol, sources = dict(policy.rtol), dict(policy.sources)
    assert rtol["intrinsic_source"] == 0.002
    assert sources["rtol.intrinsic_source"] == "PYRITE_ENERGY_GRID_RTOL_INTRINSIC_SOURCE"
    assert rtol["detected_counts"] == 0.05
    assert sources["rtol.detected_counts"] == "PYRITE_ENERGY_GRID_RTOL"


def test_per_call_outranks_environment_which_outranks_stored(monkeypatch):
    monkeypatch.setenv("PYRITE_ENERGY_GRID_MAX_SPACING_EV", "2.0")
    policy = resolve_cxr_grid_policy(
        start_eV=10.0,
        stop_eV=1000.0,
        stored={"max_spacing_eV": 9.0, "rtol": {"detected_counts": 0.02}},
    )
    sources = dict(policy.sources)
    assert policy.max_spacing_eV == 2.0
    assert sources["max_spacing_eV"] == "PYRITE_ENERGY_GRID_MAX_SPACING_EV"
    assert dict(policy.rtol)["detected_counts"] == 0.02
    assert sources["rtol.detected_counts"] == "stored configuration"

    per_call = resolve_cxr_grid_policy(
        start_eV=10.0,
        stop_eV=1000.0,
        per_call={"max_spacing_eV": 0.5},
        stored={"max_spacing_eV": 9.0},
    )
    assert per_call.max_spacing_eV == 0.5
    assert dict(per_call.sources)["max_spacing_eV"] == "per-call"


def test_unknown_observable_class_is_refused():
    with pytest.raises(ValueError, match="unknown observable classes"):
        resolve_cxr_grid_policy(start_eV=10.0, stop_eV=1000.0, per_call={"rtol": {"bogus": 0.1}})


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("PYRITE_ENERGY_GRID_RTOL", "not-a-number"),
        ("PYRITE_ENERGY_GRID_RTOL", "1.5"),
        ("PYRITE_ENERGY_GRID_MAX_SPACING_EV", "0"),
        ("PYRITE_ENERGY_GRID_MAX_POINTS", "1"),
    ],
)
def test_malformed_environment_values_are_refused(monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        resolve_cxr_grid_policy(start_eV=10.0, stop_eV=1000.0)


# ---- no derivation prerequisite --------------------------------------------
def test_supported_energy_without_a_stored_row_builds_cases():
    case = build_cases(_uncovered_energy_sweep(), n_electrons=2, n_electrons_brem=2)[0]
    payload = case["line_grid_policy"]
    assert payload["bandwidth"]["policy"] == AUTOMATIC_BANDWIDTH_POLICY
    grid = decode_energy_grid(case["E_grid_line"])
    assert grid[0] == payload["bandwidth"]["start_eV"]
    assert grid[-1] == payload["bandwidth"]["stop_eV"]
    # The case-build grid is the COARSEST admissible one; the runner refines it.
    assert float(np.diff(grid).max()) <= payload["resolution"]["max_spacing_eV"] + 1e-9


def test_high_energy_hbn_rejects_impossible_budget_before_transport(monkeypatch):
    monkeypatch.setenv("PYRITE_ENERGY_GRID_MAX_POINTS", "200000")
    sweep = material_sweep("hbn")
    sweep = replace(sweep, beam=replace(sweep.beam, energy_keV=5000.0))
    # The measured default's stop is unknown before transport, so it defers the
    # budget to the runner (#1243); the closed-form axis still refuses up front.
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    assert case["line_grid_policy"]["bandwidth"]["policy"] == "resonance-population"
    sweep = replace(sweep, cxr_grid_policy={"bandwidth": "kinematic-ceiling"})

    with pytest.raises(CxrGridToleranceError) as caught:
        build_cases(sweep, n_electrons=2, n_electrons_brem=2)

    message = str(caught.value)
    assert "hbn at 5000 keV" in message
    assert "even at the 3 eV maximum spacing" in message
    assert "No transport was started" in message


def _automatic_policy(
    material,
    energy_keV,
    per_call=None,
    energy_spread_frac=None,
    line_yield_tolerance=None,
    n_families=4,
):
    from types import SimpleNamespace

    from pyrite.campaign.geometry import crystal_params
    from pyrite.campaign.sweep import _automatic_cxr_grid_policy

    beam = SimpleNamespace(energy_spread_frac=energy_spread_frac)
    # A bare slab: no layers beneath the film contribute reflections.
    target = SimpleNamespace(_below_film=lambda: None)
    sweep = SimpleNamespace(
        cxr_grid_policy=per_call,
        cxr_fiber=None,
        beam=beam,
        target=target,
        n_families=n_families,
        line_yield_tolerance=line_yield_tolerance,
    )
    return _automatic_cxr_grid_policy(sweep, crystal_params(material, n_families), energy_keV)


def _kinematic_stop(material, energy_keV, n_families=4):
    from pyrite.campaign.geometry import crystal_params

    cp = crystal_params(material, n_families)
    lattice = CRYSTALS[cp["crystal"]]["lattice"]
    return kinematic_cxr_stop_eV(
        [reciprocal_g_vector(hkl, lattice)[1] for hkl in cp["hkl_list"]], energy_keV
    )


def test_automatic_stop_is_capped_at_the_atomic_data_emission_ceiling():
    """Validation: line-grid-emission-ceiling"""
    from pyrite.campaign.geometry import crystal_params
    from pyrite.montecarlo.spectrum.cxr import _cxr_emission_ceiling

    cp = crystal_params("hopg")
    ceiling = _cxr_emission_ceiling(CRYSTALS[cp["crystal"]], cp["composition"])
    policy = _automatic_policy("hopg", 5000.0)
    assert _kinematic_stop("hopg", 5000.0) > ceiling
    assert ceiling - 100.0 <= policy.stop_eV < ceiling
    assert policy.stop_eV % 100.0 == 0.0
    assert dict(policy.sources)["stop_eV"] == "atomic data ceiling"


def test_automatic_stop_keeps_the_kinematic_bound_when_it_is_lowest():
    """Validation: line-grid-emission-ceiling"""
    policy = _automatic_policy("hopg", 300.0)
    assert policy.stop_eV == _kinematic_stop("hopg", 300.0)
    assert "stop_eV" not in dict(policy.sources)


def test_automatic_stop_is_capped_at_the_beam_kinetic_energy(monkeypatch):
    """Validation: line-grid-emission-ceiling"""
    import pyrite.montecarlo.spectrum.cxr as lines

    monkeypatch.setattr(lines, "_cxr_emission_ceiling", lambda *args, **kwargs: float("inf"))
    policy = _automatic_policy("hopg", 50_000.0)
    assert _kinematic_stop("hopg", 50_000.0) > 50.0e6
    assert policy.stop_eV == 50.0e6
    assert dict(policy.sources)["stop_eV"] == "energy conservation"


_MEASURED = {
    "bandwidth": "resonance-population",
    "resolution": "resonance-local",
    "quadrature": "bin-mean",
}


def test_measured_bandwidth_ceiling_is_the_clamped_default_stop():
    """Validation: line-grid-emission-ceiling"""
    measured = _automatic_policy("hopg", 5000.0, _MEASURED)
    default = _automatic_policy("hopg", 5000.0)
    assert _kinematic_stop("hopg", 5000.0) > measured.stop_eV
    assert measured.stop_eV == default.stop_eV
    assert dict(measured.sources)["stop_eV"] == "atomic data ceiling"


@pytest.mark.parametrize("energy_keV", [30.0, 60.0])
def test_measured_selection_cap_ceiling_stays_below_the_beam_energy(energy_keV):
    """A sub-100 keV selection-capped case cannot measure a stop above E0 (#1243).

    The selection cap |g| = 75 1/A puts the kinematic bound far above the beam
    energy; the measured bandwidth used to keep that unclamped bound as its
    ceiling, so its population stop landed above E0 (72.8 keV at 30 keV MoS2).

    Validation: line-grid-emission-ceiling
    """
    from pyrite.montecarlo.runner.reflection_cutoff import F0_RANGE_INVANG

    measured = _automatic_policy("mos2", energy_keV, _MEASURED, line_yield_tolerance=1.0e-3)
    default = _automatic_policy("mos2", energy_keV, line_yield_tolerance=1.0e-3)
    assert kinematic_cxr_stop_eV([F0_RANGE_INVANG], energy_keV) > energy_keV * 1.0e3
    assert measured.stop_eV == default.stop_eV == energy_keV * 1.0e3
    assert dict(measured.sources)["stop_eV"] == "energy conservation"
    assert measured.payload()["bandwidth"]["stop_eV"] == energy_keV * 1.0e3


def test_stored_row_still_wins_over_automatic_resolution():
    sweep, stored = _stored_energy_sweep()
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    assert case.get("line_grid_policy") is None
    np.testing.assert_array_equal(decode_energy_grid(case["E_grid_line"]), stored)


def test_environment_policy_outranks_a_stored_row(monkeypatch):
    monkeypatch.setenv("PYRITE_ENERGY_GRID_MAX_SPACING_EV", "1.0")
    sweep, _ = _stored_energy_sweep()
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    payload = case["line_grid_policy"]
    assert payload["resolution"]["max_spacing_eV"] == 1.0
    assert payload["sources"]["max_spacing_eV"] == "PYRITE_ENERGY_GRID_MAX_SPACING_EV"


def test_explicit_fixed_grid_outranks_environment_policy(monkeypatch):
    monkeypatch.setenv("PYRITE_ENERGY_GRID_MAX_SPACING_EV", "1.0")
    sweep = material_sweep("hopg")
    explicit = np.linspace(100.0, 900.0, 9)
    sweep = replace(
        sweep,
        beam=replace(sweep.beam, energy_keV=30.0),
        energy_bins=replace(sweep.energy_bins, cxr=explicit),
    )
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    assert case.get("line_grid_policy") is None
    np.testing.assert_array_equal(decode_energy_grid(case["E_grid_line"]), explicit)


def test_building_a_case_does_not_mutate_the_catalog_or_profile():
    from pyrite.materials import CATALOG

    before = dict(CATALOG.material("hopg").scan.E_grid_line_by_energy)
    build_cases(_uncovered_energy_sweep(), n_electrons=2, n_electrons_brem=2)
    after = dict(CATALOG.material("hopg").scan.E_grid_line_by_energy)
    assert set(before) == set(after)
    assert all(np.array_equal(before[key], after[key]) for key in before)


# ---- identity ---------------------------------------------------------------
def _automatic_identity(**environment):
    import os

    saved = {name: os.environ.get(name) for name in _ENV_NAMES}
    try:
        for name in _ENV_NAMES:
            os.environ.pop(name, None)
        os.environ.update(environment)
        case = build_cases(_uncovered_energy_sweep(), n_electrons=2, n_electrons_brem=2)[0]
        return case_content_key(case)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def test_changing_a_result_affecting_policy_changes_case_identity():
    baseline = _automatic_identity()
    assert baseline == _automatic_identity()
    tighter = _automatic_identity(PYRITE_ENERGY_GRID_RTOL_INTRINSIC_SOURCE="0.0001")
    coarser = _automatic_identity(PYRITE_ENERGY_GRID_MAX_SPACING_EV="1.0")
    stricter_ulps = _automatic_identity(PYRITE_ENERGY_GRID_ULPS="32")
    smaller_budget = _automatic_identity(PYRITE_ENERGY_GRID_MAX_POINTS="50000")
    assert len({baseline, tighter, coarser, stricter_ulps, smaller_budget}) == 5


def test_changing_the_configuration_source_alone_changes_identity():
    """The same number from a different precedence layer is recorded, and the
    record is identity-bearing: a precedence regression must not hide behind an
    unchanged digest."""
    from_environment = _automatic_identity(PYRITE_ENERGY_GRID_MAX_SPACING_EV="3.0")
    assert from_environment != _automatic_identity()


def test_changing_resolved_coordinates_changes_case_identity():
    """Resolved coordinates for a stored/explicit grid sit in the case payload,
    so identity follows them directly."""
    sweep = material_sweep("hopg")
    sweep = replace(sweep, beam=replace(sweep.beam, energy_keV=30.0))
    base = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    shifted = replace(
        sweep, energy_bins=replace(sweep.energy_bins, cxr=np.linspace(10.0, 2600.0, 865))
    )
    other = build_cases(shifted, n_electrons=2, n_electrons_brem=2)[0]
    assert case_content_key(base) != case_content_key(other)


def test_case_payload_without_automatic_resolution_is_unchanged():
    """Absent-by-default: an explicit or stored grid keeps the historical case
    payload, so existing checkpoints stay addressable."""
    sweep, _ = _stored_energy_sweep()
    case = build_cases(sweep, n_electrons=2, n_electrons_brem=2)[0]
    assert "line_grid_policy" not in case.to_dict()


# ---- refusal instead of silent coarsening -----------------------------------
def _payload(*, start_eV=10.0, stop_eV=10_000.0, **resolution):
    base = resolve_cxr_grid_policy(start_eV=start_eV, stop_eV=stop_eV).payload()
    base["resolution"].update(resolution)
    return base


def test_point_budget_shortfall_reports_the_unmet_tolerance_and_a_correction():
    with pytest.raises(CxrGridToleranceError) as caught:
        resolved_coordinates(_payload(max_points=100), 0.01)
    message = str(caught.value)
    assert "rtol=0.001" in message
    assert "'intrinsic_source'" in message
    assert "PYRITE_ENERGY_GRID_MAX_POINTS" in message
    assert "not coarsened automatically" in message


def test_backend_precision_shortfall_reports_the_unmet_tolerance():
    with pytest.raises(CxrGridToleranceError) as caught:
        # A narrow, high-energy window: the point budget is satisfied, but one
        # float32 ULP at 10 keV is ~1e-3 eV, so 1e-5 eV spacing is unreachable.
        resolved_coordinates(
            _payload(start_eV=10_000.0, stop_eV=10_001.0, max_spacing_eV=1.0e-5, oversampling=1),
            1.0e-5,
            dtype=np.float32,
        )
    message = str(caught.value)
    assert "rtol=0.001" in message
    assert "PYRITE_FP64=1" in message


def test_resolution_never_exceeds_the_declared_maximum_spacing():
    grid, record = resolved_coordinates(_payload(), 12.0)
    # The default divides the capped Nyquist step (#1214).
    assert record["target_spacing_eV"] == 3.0 / LINE_NYQUIST_OVERSAMPLING
    assert record["nyquist_spacing_eV"] == 3.0
    assert float(np.diff(grid).max()) <= 3.0 / LINE_NYQUIST_OVERSAMPLING + 1e-9
    assert record["governing_observable"] == "intrinsic_source"
    grid, record = resolved_coordinates(_payload(policy=NYQUIST_RESOLUTION_POLICY), 12.0)
    assert record["target_spacing_eV"] == 3.0
    assert "oversampling" not in record


# ---- content-addressed cache ------------------------------------------------
def test_cache_key_depends_on_policy_and_on_resolution_inputs():
    payload = _payload()
    inputs = {"E0_keV": 77.0, "seed": 1}
    key = coordinate_cache_key(payload, inputs)
    assert key == coordinate_cache_key(payload, dict(inputs))
    assert key != coordinate_cache_key(payload, {**inputs, "seed": 2})
    assert key != coordinate_cache_key(_payload(max_points=99), inputs)


def test_coordinate_cache_revision_invalidates_stored_grid(monkeypatch, tmp_path):
    from pyrite import _cxr_grid_policy as policy

    monkeypatch.setenv("PYRITE_CACHE_DIR", str(tmp_path))
    payload = _payload()
    inputs = {"E0_keV": 77.0, "seed": 1}
    _, record = resolved_coordinates(payload, 12.0)
    key = coordinate_cache_key(payload, inputs)
    policy.store_coordinates(key, record)
    assert policy.cached_coordinates(key) is not None

    monkeypatch.setattr(policy, "_COORDINATE_CACHE_REVISION", policy._COORDINATE_CACHE_REVISION + 1)
    assert policy.cached_coordinates(coordinate_cache_key(payload, inputs)) is None


def test_spread_beam_bounds_use_the_declared_upper_incident_energy():
    """Validation: line-grid-kinematic-bandwidth

    A spread beam's electrons start up to ``E0 (1 + 6 f)`` (the sampler's
    clamp), so beta and the energy-conservation cap are taken there.
    HOPG-like (004) at 300 keV, f = 0.01: the +3 sigma resonance the
    nominal-energy bound missed (26534 eV) is now inside the stop.
    """
    # Two families keep (004) the highest order (fiber HOPG ranks (00l), #1301).
    nominal = _automatic_policy("hopg", 300.0, n_families=2)
    spread = _automatic_policy("hopg", 300.0, energy_spread_frac=0.01, n_families=2)
    assert spread.stop_eV == _kinematic_stop("hopg", 300.0 * 1.06, n_families=2)
    assert spread.stop_eV > 26534.0 > nominal.stop_eV
    capped = _automatic_policy("hopg", 3000.0, energy_spread_frac=0.0)
    assert capped.stop_eV == _automatic_policy("hopg", 3000.0).stop_eV


@pytest.mark.parametrize("energy_keV", [966.21, 966.25])
def test_kinetic_cap_just_below_the_data_onset_stays_below_it(monkeypatch, energy_keV):
    """Validation: line-grid-emission-ceiling

    Each limit is rounded by its own rule before the minimum: a beam energy
    inside (966200, 966266.74) eV must not round up past the HOPG data onset.
    The resonance bound is lifted so the kinetic limit binds.
    """
    import pyrite.campaign.sweep as sweep_module
    from pyrite.campaign.geometry import crystal_params
    from pyrite.montecarlo.spectrum.cxr import _cxr_emission_ceiling

    monkeypatch.setattr(sweep_module, "kinematic_cxr_stop_eV", lambda *a, **k: 2.0e6)
    cp = crystal_params("hopg")
    ceiling = _cxr_emission_ceiling(CRYSTALS[cp["crystal"]], cp["composition"])
    assert 966200.0 < energy_keV * 1e3 < ceiling
    policy = _automatic_policy("hopg", energy_keV)
    assert policy.stop_eV == 966200.0 < ceiling


def test_default_resolution_oversamples_the_nyquist_step():
    """The default divides the sinc-Nyquist step by K; sinc-nyquist opts out (#1214)."""
    payload = resolve_cxr_grid_policy(start_eV=10.0, stop_eV=10_000.0).payload()
    assert payload["resolution"]["policy"] == "sinc-oversampled"
    assert payload["resolution"]["oversampling"] == LINE_NYQUIST_OVERSAMPLING
    assert "resolution" not in payload["sources"]
    _, record = resolved_coordinates(payload, 0.5)
    assert record["target_spacing_eV"] == 0.5 / LINE_NYQUIST_OVERSAMPLING
    assert record["oversampling"] == LINE_NYQUIST_OVERSAMPLING

    coarse = resolve_cxr_grid_policy(
        start_eV=10.0, stop_eV=10_000.0, per_call={"resolution": NYQUIST_RESOLUTION_POLICY}
    ).payload()
    assert "oversampling" not in coarse["resolution"]
    assert coarse["sources"]["resolution"] == "per-call"
    _, record = resolved_coordinates(coarse, 0.5)
    assert record["target_spacing_eV"] == 0.5


def test_windows_keep_the_nyquist_backbone_and_refuse_oversampling():
    windowed = resolve_cxr_grid_policy(
        start_eV=10.0, stop_eV=10_000.0, per_call={"windows": True}
    ).payload()
    assert windowed["resolution"]["policy"] == NYQUIST_RESOLUTION_POLICY
    assert "oversampling" not in windowed["resolution"]
    with pytest.raises(ValueError, match="feature windows"):
        resolve_cxr_grid_policy(
            start_eV=10.0,
            stop_eV=10_000.0,
            per_call={"windows": True, "resolution": "sinc-oversampled"},
        )


def test_oversampled_budget_refusal_names_the_sinc_nyquist_opt_out():
    with pytest.raises(CxrGridToleranceError) as caught:
        resolved_coordinates(_payload(max_points=1000), 1.0)
    message = str(caught.value)
    assert "--resolution sinc-nyquist" in message
    assert "not coarsened automatically" in message
    with pytest.raises(CxrGridToleranceError) as caught:
        resolved_coordinates(_payload(max_points=100, policy=NYQUIST_RESOLUTION_POLICY), 1.0)
    assert "sinc-nyquist resolution" not in str(caught.value)


def test_public_line_resolution_names_the_uniform_policies():
    from pyrite._line_resolution import LINE_RESOLUTIONS

    assert LINE_RESOLUTIONS == UNIFORM_RESOLUTION_POLICIES


def test_numerics_line_resolution_lowers_to_the_case_policy():
    """``Numerics(line_resolution=...)`` is the Python opt-out a refusal names (#1214)."""
    import pyrite as pr
    from pyrite import api
    from pyrite.beams import Beam, PointBunch, Spot
    from pyrite.config import FixedSampling
    from pyrite.geometry import Footprint, Slab

    scene = pr.Scene(
        Beam(30.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab("hopg", 1000.0, tilt_deg=30.0, footprint=Footprint(5.0, 5.0)),
    )
    sampling = FixedSampling(cxr_histories=2, brem_histories=2)
    default = api.build_case(scene, pr.Numerics(sampling=sampling))
    coarse = api.build_case(
        scene,
        pr.Numerics(
            sampling=sampling,
            radiation=RadiationNumerics(line_resolution=NYQUIST_RESOLUTION_POLICY),
        ),
    )
    assert default.line_grid_policy["resolution"]["policy"] == "sinc-oversampled"
    assert "resolution" not in default.line_grid_policy["sources"]
    assert coarse.line_grid_policy["resolution"]["policy"] == NYQUIST_RESOLUTION_POLICY
    assert coarse.line_grid_policy["sources"]["resolution"] == "per-call"
    assert case_content_key(coarse) != case_content_key(default)
    explicit = api.build_case(
        scene, pr.Numerics(sampling=sampling, radiation=RadiationNumerics(line_resolution=None))
    )
    assert case_content_key(explicit) == case_content_key(default)


def test_numerics_line_resolution_validates_its_value_and_grid():
    import pyrite as pr
    from pyrite.detectors import EnergyBins

    with pytest.raises(ValueError, match="line_resolution must be one of"):
        pr.Numerics(radiation=RadiationNumerics(line_resolution="resonance-local"))
    with pytest.raises(ValueError, match=r"explicit energy_bins\.cxr"):
        pr.Numerics(
            radiation=RadiationNumerics(
                line_resolution="sinc-nyquist", energy_bins=EnergyBins(cxr=np.linspace(10, 100, 5))
            )
        )
    described = pr.Numerics(
        radiation=RadiationNumerics(line_resolution="sinc-nyquist")
    ).describe_numerics()
    assert described["radiation"]["effective"]["line_resolution"] == "sinc-nyquist"
