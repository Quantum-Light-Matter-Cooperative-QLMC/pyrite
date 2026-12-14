"""Opt-in scrambled Sobol beam entrance (#1898): record, case, sequence and errors."""

import pickle
from dataclasses import replace

import numpy as np
import pytest

from pyrite._entry_sampling import ENTRY_SAMPLING_MODEL, EntrySampling
from pyrite.config import Numerics, VarianceReduction
from pyrite.montecarlo.runner.block_transport import transport_electron_blocks
from pyrite.montecarlo.runner.entry_sampling import scramble_spans
from pyrite.montecarlo.transport.api import _simulate_trajectories
from pyrite.montecarlo.transport.entry_design import ScrambledEntrySequence, make_entry_design


def _base_case(**changes):
    from tests.montecarlo.runner.test_adaptive_stopping import _case

    case = _case(
        n_families=2,
        energy_spread_frac=0.01,
        transverse_fwhm_x_mm=0.05,
        transverse_fwhm_y_mm=0.05,
    )
    return replace(case, Ne=64, Ne_brem=32, **changes)


@pytest.mark.parametrize("size", [8, 24, 1 << 21, 512.0, True])
def test_record_refuses_unadmitted_scramble_sizes(size):
    with pytest.raises(ValueError, match="power of two"):
        EntrySampling(scramble_size=size)


def test_record_round_trip_and_unknown_fields():
    policy = EntrySampling(scramble_size=64)
    assert policy.to_dict() == {"scramble_size": 64, "model": ENTRY_SAMPLING_MODEL}
    assert EntrySampling.from_dict(policy.to_dict()) == policy
    with pytest.raises(ValueError, match="unknown entry sampling field"):
        EntrySampling.from_dict({"scramble_size": 64, "points": 3})
    with pytest.raises(ValueError, match="unknown entry sampling model"):
        EntrySampling(model="halton")


def test_case_field_identity_pickle_and_budgets():
    from pyrite.campaign.profiles import case_content_key

    case = _base_case()
    opted = replace(case, entry_sampling={"scramble_size": 16})
    assert opted.entry_sampling == EntrySampling(scramble_size=16).to_dict()
    assert "entry_sampling" not in dict(case)
    assert case_content_key(opted) != case_content_key(case)
    wider = replace(case, Ne_brem=64)
    assert case_content_key(replace(wider, entry_sampling={"scramble_size": 32})) != (
        case_content_key(replace(wider, entry_sampling={"scramble_size": 16}))
    )
    assert len(case.__getstate__()) < len(opted.__getstate__())
    assert pickle.loads(pickle.dumps(case)) == case
    assert pickle.loads(pickle.dumps(opted)) == opted
    for counts in ({"Ne": 40}, {"Ne_brem": 16}):
        with pytest.raises(ValueError, match="multiple of scramble_size"):
            replace(case, entry_sampling={"scramble_size": 16}, **counts)


@pytest.mark.parametrize(
    "changes",
    [
        {"adaptive_precision": {"target_rse": 0.1}},
        {"coherent_emission": True},
        {"groove_spacing_ang": 1.0e4},
        {"cone_split": {"cone_factor": 3.0}},
    ],
)
def test_case_refuses_uncovered_routes(changes):
    from pyrite._entry_sampling import _REFUSED_KEYS

    (key,) = changes
    assert key in _REFUSED_KEYS
    with pytest.raises(ValueError, match=f"entry sampling does not support {key}"):
        EntrySampling().validate_case({"Ne": 1024, "Ne_brem": 1024, **changes})


def test_numerics_lowers_the_record_onto_cases():
    from pyrite.campaign.lowering import _with_run_options

    case = _base_case()
    assert "entry_sampling" not in dict(_with_run_options([case], Numerics())[0])
    numerics = Numerics(
        variance_reduction=VarianceReduction(entry_sampling=EntrySampling(scramble_size=16))
    )
    (lowered,) = _with_run_options([case], numerics)
    assert lowered.entry_sampling["scramble_size"] == 16
    effective = numerics.describe_numerics()["variance_reduction"]["effective"]
    assert effective["entry_sampling"]["scramble_size"] == 16
    with pytest.raises(TypeError):
        VarianceReduction(entry_sampling={"scramble_size": 16})


def test_sequence_reads_independent_scrambles_by_global_row():
    sequence = ScrambledEntrySequence(seed=1898, scramble_size=16)
    whole = sequence.rows(0, 64)
    expected = np.concatenate([make_entry_design("sobol", 16, 1898, k).points for k in range(4)])
    np.testing.assert_array_equal(whole, expected)
    for start, count in ((0, 0), (5, 30), (16, 16), (31, 2), (47, 17)):
        np.testing.assert_array_equal(sequence.rows(start, count), whole[start : start + count])
    # Each scramble of 16 = 2**4 Sobol points is stratified in one dimension:
    # every coordinate puts exactly one point in each of the 16 equal strata.
    for block in whole.reshape(4, 16, 6):
        for column in block.T:
            np.testing.assert_array_equal(np.sort((column * 16).astype(int)), np.arange(16))
    with pytest.raises(ValueError, match="non-negative"):
        sequence.rows(-1, 4)


def test_scramble_spans_hold_whole_scrambles():
    assert scramble_spans(64, 16) == [(0, 16), (16, 32), (32, 48), (48, 64)]
    spans = scramble_spans(16 * 50, 16)
    assert len(spans) == 20
    assert all(a % 16 == 0 and b % 16 == 0 for a, b in spans)
    assert spans[0][0] == 0 and spans[-1][1] == 800
    with pytest.raises(ValueError, match="whole scrambles"):
        scramble_spans(40, 16)


@pytest.mark.slow
def test_transport_blocks_and_resume_cross_scramble_boundaries():
    sequence = ScrambledEntrySequence(seed=77, scramble_size=16)
    kw = dict(
        E0_keV=30,
        thickness_ang=500,
        element="Si",
        n_atoms_per_ang3=0.05,
        elastic_model="sr",
        radiative_model="uncoupled",
        beam_fwhm_mm=0.05,
        energy_spread_frac=0.01,
        seed=77,
        transport_core="per-electron",
        _entry_design=sequence,
    )

    def simulate(start, stop):
        return _simulate_trajectories(Ne=stop - start, _electron_start=start, **kw)

    whole = simulate(0, 48)
    assert whole["beam_entry"]["entry_design"]["scramble_size"] == 16
    resumed = simulate(13, 40)
    np.testing.assert_array_equal(resumed["initial_r_ang"], whole["initial_r_ang"][13:40])
    np.testing.assert_array_equal(resumed["initial_E_keV"], whole["initial_E_keV"][13:40])
    split = transport_electron_blocks(simulate, 48, 11, seed=77, bunch={})
    for name in ("initial_r_ang", "initial_E_keV", "E_keV", "L_ang", "electron_id"):
        np.testing.assert_array_equal(split[name], whole[name], err_msg=name)


@pytest.mark.slow
def test_fixed_run_reports_whole_scramble_batch_means():
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.streamed_scoring import streaming_refusal

    case = _base_case(entry_sampling={"scramble_size": 16})
    assert runner._case_transport_core(dict(case)) == "per-electron"
    assert "entry-sampling" in streaming_refusal(dict(case), live=True)
    transport = runner._transport_case(dict(case), transport_core="auto")
    output = runner._spectrum_case(dict(case), transport)
    record = output["entry_sampling"]
    assert (record["scrambles"], record["scrambles_brem"]) == (4, 2)
    means = record["batch_means"]
    assert (means["n_batches"], means["n_batches_brem"]) == (4, 2)
    for key in ("spec", "brem_wide", "spec_characteristic"):
        scale = max(float(np.max(np.abs(output[key]))), 1e-300)
        np.testing.assert_allclose(means[key]["mean"], output[key], rtol=0, atol=1e-12 * scale)
        assert np.all(np.isfinite(means[key]["standard_error"]))
        assert means[key]["unscored_max_relative"] < 1e-12
    # A (tiny) nonzero diffracted brem on fewer brem batches: min(K, K_brem) - 1.
    assert (means["degrees_of_freedom"], means["degrees_of_freedom_brem"]) == (1, 1)
    plain = runner._spectrum_case(dict(_base_case()), runner._transport_case(dict(_base_case())))
    assert "entry_sampling" not in plain
    assert not np.array_equal(plain["brem_wide"], output["brem_wide"])


def _additive_term(scale):
    """Stand-in diffracted term: additive over electrons, on the ``Ne`` prefix only."""

    def term(case, segments, E_grid, n_hat, Ne):
        # Production scores diffracted terms on the unselected case (§8.5).
        assert "_selected" not in case
        key = "electron_id" if "electron_id" in segments else "elec_id"
        ids, length = np.asarray(segments[key]), np.asarray(segments["L_ang"])
        grid = np.asarray(E_grid, dtype=float)
        shape = 1.0 + (grid - grid[0]) / max(float(np.ptp(grid)), 1.0)
        return scale * float(length[ids < Ne].sum()) / Ne * shape

    return term


@pytest.mark.slow
@pytest.mark.parametrize("n_brem", [32, 64])
def test_batch_means_include_diffracted_brem_and_kossel(monkeypatch, n_brem):
    """Line and brem spans differ at 32 (linear error bound) and coincide at 64 (exact sum)."""
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import diffracted_brem, lattice_share

    selected = lattice_share.selected_case
    monkeypatch.setattr(
        lattice_share, "selected_case", lambda *a: {**selected(*a), "_selected": True}
    )
    monkeypatch.setattr(diffracted_brem, "case_diffracted_brem", _additive_term(1e-9))
    monkeypatch.setattr(diffracted_brem, "case_diffracted_characteristic", _additive_term(-3e-10))
    case = replace(_base_case(entry_sampling={"scramble_size": 16}), Ne_brem=n_brem)
    transport = runner._transport_case(dict(case), transport_core="auto")
    output = runner._spectrum_case(dict(case), transport)
    means = output["entry_sampling"]["batch_means"]
    # Unequal populations add standard errors: studentize on min(K, K_brem) - 1.
    assert means["degrees_of_freedom"] == (1 if n_brem == 32 else 3)
    for key in ("spec", "spec_characteristic"):
        scale = float(np.max(np.abs(output[key])))
        np.testing.assert_allclose(means[key]["mean"], output[key], rtol=0, atol=1e-12 * scale)
        assert means[key]["unscored_max_relative"] < 1e-12
        assert np.all(np.isfinite(means[key]["standard_error"]))
