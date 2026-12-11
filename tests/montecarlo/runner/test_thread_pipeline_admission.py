"""Positive admission; unsupported future fields cannot enter by default."""

import numpy as np
import pytest

from pyrite._radiative_moment_policy import RADIATIVE_MOMENT_MODEL
from pyrite.montecarlo.runner import _thread_admission as admission
from pyrite.montecarlo.transport._host_reservations import HostReservationLedger
from pyrite.montecarlo.transport._scorer_host_claims import (
    ScorerHostClaims,
    admit_hard_photon_population,
)
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


@pytest.fixture
def candidate(monkeypatch):
    # Exercise the positive predicate independently of the earlier worker tests.
    monkeypatch.setattr(admission, "validate_worker_case", lambda case: None)
    case = dict.fromkeys(admission._BASE_FIELDS)
    case.update(
        crystal="example",
        composition=[("C", 0.1)],
        hkl_list=[(0, 0, 2)],
        E0_keV=30.0,
        Ne=10,
        Ne_brem=10,
        E_grid_line=np.array([1000.0, 2000.0]),
        E_grid_brem=np.array([1000.0, 2000.0]),
        elastic_model="elsepa",
        energy_model="midpoint",
        inelastic_model="shell-soft-hard",
        atomic_electron_deflection="kawrakow",
        bremsstrahlung_model="bremslib",
        radiative_model="bremslib-soft-hard",
        radiative_moment_model=RADIATIVE_MOMENT_MODEL,
        radiative_cutoff_eV=1000.0,
        inelastic_cutoff_eV=100.0,
        E_cut_lines_keV=5.0,
        E_cut_brem_keV=5.0,
    )
    # Use a concrete grid here; the repository's decoder supports arrays.
    return case


def test_candidate_passes(candidate):
    admission.validate_thread_pipeline_case(candidate)


def test_shard_range_covers_all_histories_without_widening_pipeline(candidate):
    case = {
        **candidate,
        "Ne": 2**17,
        "Ne_brem": 128,
        "E_cut_brem_keV": 1.0,
        "energy_spread_frac": 0.01,
        "beam_fwhm_mm": 0.2,
        "bunch_length_fs": 5.0,
        "cxr_fiber": {"roll_sampling": "history"},
    }
    admission.validate_shard_thread_case(case)
    assert admission._table_range_keV(case) == (1.0, 30.0 * 1.06)
    with pytest.raises(ValueError, match="thread pipeline"):
        admission.validate_thread_pipeline_case(case)


@pytest.mark.parametrize(
    "overrides,reason",
    [
        ({"groove_spacing_ang": 100.0}, "groove_spacing_ang"),
        ({"math": "fast"}, "reproducible math"),
        ({"transport_mode": "mixed"}, "mixed elastic"),
        ({"elastic_model": "mott"}, "elastic_model"),
        ({"inelastic_model": None}, "inelastic_model"),
        ({"radiative_model": None}, "radiative_model"),
        ({"allow_physics_fallback": True}, "allow_physics_fallback"),
        ({"E_cut_brem_keV": 0.5}, "radiative"),
        ({"abs_layers": [(0, 1, [("C", 0.1)]), (1, 2, [("Si", 0.05)])]}, "layer 1"),
    ],
)
def test_shard_capability_refusal_names_the_reason(candidate, overrides, reason):
    with pytest.raises(admission.ShardThreadRefusal, match=reason):
        admission.validate_shard_thread_case({**candidate, **overrides})


def test_unaccounted_ferrite_columns_need_a_process(candidate, monkeypatch):
    monkeypatch.setenv("PYRITE_FERRITE_TRANSPORT", "1")
    monkeypatch.setenv("PYRITE_FERRITE_TRANSPORT_OWNED", "1")
    with pytest.raises(admission.ShardThreadRefusal, match="Ferrite owned columns"):
        admission.validate_shard_thread_case(candidate)


def test_cxr_off_accepts_empty_reflections_only(candidate):
    admission.validate_thread_pipeline_case({**candidate, "cxr_source": "none", "hkl_list": []})
    with pytest.raises(ValueError, match="empty reflection list"):
        admission.validate_thread_pipeline_case({**candidate, "cxr_source": "none"})


@pytest.mark.parametrize(
    "key,value",
    [
        ("new_physics_option", True),
        ("cxr_source", "unknown"),
        ("hkl_list", []),
        ("adaptive_precision", {}),
        ("Ne_brem", 11),
        ("E_cut_brem_keV", 1.0),
        ("radiative_moment_model", "exact"),
        ("elastic_model", "mott"),
        ("line_grid_policy", {}),
        ("abs_layers", []),
        ("E_grid_line", np.array([2000.0, 1000.0])),
    ],
)
def test_unqualified_candidate_refused(candidate, key, value):
    with pytest.raises(ValueError, match="thread pipeline"):
        admission.validate_thread_pipeline_case({**candidate, key: value})


def test_preparation_dedupes_before_sealing(candidate, monkeypatch):
    from pyrite.montecarlo.transport._thread_table_pins import remember_thread_table

    calls = []

    def warm(case):
        calls.append(case["seed"])
        remember_thread_table("test", "one", object(), lambda x: x)

    monkeypatch.setattr(admission, "_prepare_case_tables", warm)
    pins = admission.prepare_thread_table_pins([{**candidate, "seed": i} for i in range(3)])
    assert calls == [0]
    assert pins.count == 1


def test_population_gather_refusal_before_allocation():
    size = 10 * 89
    ledger = HostReservationLedger(size * 2, size - 1, headroom=lambda: size * 2)
    claims = ScorerHostClaims(ledger.scorer)
    with claims.activate():
        with pytest.raises(HostMemoryResourceError, match="hard photon population gathers"):
            admit_hard_photon_population(10)
    assert ledger.snapshot().claimed_bytes == 0
    claims.finish(lambda: None)
    ledger.close()


def test_chunk_workspace_refusal():
    from pyrite.montecarlo.transport._scorer_host_claims import admit_hard_photon_chunk

    size = 8 * (16 * 2 * 10 + 96 * 2 + 16 * 10)
    ledger = HostReservationLedger(size * 2, size - 1, headroom=lambda: size * 2)
    claims = ScorerHostClaims(ledger.scorer)
    with claims.activate():
        with pytest.raises(HostMemoryResourceError, match="hard photon chunk host workspace"):
            admit_hard_photon_chunk(2, 10)
    assert ledger.snapshot().claimed_bytes == 0
    claims.finish(lambda: None)
    ledger.close()


def test_multiple_signatures_refused_before_preparation(candidate, monkeypatch):
    def unexpected(case):
        pytest.fail("preparation started before checking every signature")

    monkeypatch.setattr(admission, "_prepare_case_tables", unexpected)
    with pytest.raises(ValueError, match="one scientific table signature"):
        admission.prepare_thread_table_pins([candidate, {**candidate, "E0_keV": 31.0}])
