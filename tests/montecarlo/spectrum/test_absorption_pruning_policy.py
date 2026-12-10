"""Opt-in final-continuum absorption pruning (#1568): record, bound and production scope.

Validation: absorption-pruning-escape-bound
"""

import json
import math
import pickle
from dataclasses import replace

import numpy as np
import pytest

from pyrite._absorption_pruning import ABSORPTION_PRUNING_MODEL, PHOTON_BLOCK, AbsorptionPruning
from pyrite.config import VarianceReduction
from pyrite.montecarlo.runner import absorption_pruning as scope
from pyrite.montecarlo.spectrum import _escape_pruning as pruning

EPS = 1e-3


def test_record_round_trips_and_refuses_bad_values():
    policy = AbsorptionPruning()
    assert policy.to_dict() == {"threshold": 1e-8, "model": ABSORPTION_PRUNING_MODEL}
    restored = AbsorptionPruning.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    assert AbsorptionPruning.from_dict({"threshold": 1e-6}).model == ABSORPTION_PRUNING_MODEL
    for bad in (0.0, 1.0, -1e-8, math.nan, math.inf, True):
        with pytest.raises(ValueError, match="threshold must lie"):
            AbsorptionPruning(threshold=bad)
    with pytest.raises(ValueError, match="unknown absorption pruning field"):
        AbsorptionPruning.from_dict({"threshold": 1e-8, "photon_block": 2})
    with pytest.raises(ValueError, match="model"):
        AbsorptionPruning.from_dict({"threshold": 1e-8, "model": "v0"})
    with pytest.raises(TypeError):
        AbsorptionPruning.from_dict([("threshold", 1e-8)])


@pytest.mark.parametrize("key", ["channeling", "channeling_source", "photon_transport"])
def test_record_refuses_unqualified_continuum_routes(key):
    with pytest.raises(ValueError, match=key):
        AbsorptionPruning().validate_case({key: {}})
    AbsorptionPruning().validate_case({key: None})


def _segments(depths, Ne):
    n = len(depths)
    return {
        "r_mid": np.c_[np.zeros(n), np.zeros(n), np.asarray(depths, dtype=float)],
        # Horizontal rows keep a constant escape depth: one affine piece each.
        "v_hat": np.tile([1.0, 0.0, 0.0], (n, 1)),
        "L_ang": np.ones(n),
        "E_keV": np.full(n, 30.0),
        "elec_id": np.arange(n),
        "layer": np.zeros(n, dtype=int),
        "Ne": Ne,
        "thickness_ang": 1000.0,
    }


def _edge_mu(scale):
    from pyrite._backend import REAL, xp

    def mu(_composition, energy):
        # Non-monotonic in energy, with an absorption edge inside the grid.
        low = xp.where(energy < 3000, REAL(0.5), REAL(0.05))
        return scale * xp.where(energy >= 4000, REAL(0.3), low)

    return mu


def test_pruned_continuum_obeys_the_unattenuated_source_bound(monkeypatch):
    pytest.importorskip("endf_parserpy")
    pytest.importorskip("xraydb")
    from pyrite.montecarlo.spectrum import brem

    depths = np.linspace(20.0, 400.0, 16)
    grid = np.array([1000.0, 2000.0, 3500.0, 4000.0, 5000.0])
    options = dict(
        composition=[("C", 0.1)],
        cross_section_model="bethe-heitler",
        n_hat=np.array([0.0, 0.0, -1.0]),
    )
    segments = _segments(depths, len(depths))
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _edge_mu(1.0))
    analog = brem.mc_brem_spectrum(segments, grid, **options)
    with pruning.escape_pruning_override(EPS) as state:
        pruned = brem.mc_brem_spectrum(segments, grid, **options)
    # The block minimum is the post-edge 0.05, not the first or last node.
    dropped = 0.05 * depths > -math.log(EPS) * (1 + 1e-5) + 1e-8
    assert dropped.any() and (~dropped).any()
    assert state.counts["brem"]["kept"] == int((~dropped).sum())
    monkeypatch.setattr(brem, "_mu_total_inv_ang", _edge_mu(0.0))
    sub = {k: (v[dropped] if isinstance(v, np.ndarray) else v) for k, v in segments.items()}
    unattenuated = brem.mc_brem_spectrum(sub, grid, **options)
    deficit = analog - pruned
    scale = float(np.max(analog))
    assert np.all(deficit >= -1e-12 * scale)
    assert np.all(deficit <= EPS * unattenuated + 1e-12 * scale)
    assert np.any(deficit > 0)


def test_scope_opens_only_for_an_opted_in_case():
    with scope.final_continuum_pruning({}, scope.new_sink()):
        assert pruning._ACTIVE.get() is None
    sink = scope.new_sink()
    case = {"absorption_pruning": AbsorptionPruning(threshold=1e-6).to_dict()}
    with scope.final_continuum_pruning(case, sink):
        state = pruning._ACTIVE.get()
        assert (state.threshold, state.route, state.admission) == (1e-6, "bremslib", True)
        assert state.photon_block == PHOTON_BLOCK
        state.bypass("brem:unadmitted_backend")
        state.record_admission("brem", False)
    assert pruning._ACTIVE.get() is None
    assert sink["bypasses"] == {"brem:unadmitted_backend": 1}
    out = scope.pruning_output(case, sink)["absorption_pruning"]
    assert out["policy"]["threshold"] == 1e-6
    assert out["admissions"] == {"brem": {"admitted": 0, "refused": 1}}
    assert scope.pruning_output({}, sink) == {}


def test_failed_call_merges_no_diagnostics():
    sink = scope.new_sink()
    case = {"absorption_pruning": AbsorptionPruning().to_dict()}

    def fail():
        with scope.final_continuum_pruning(case, sink):
            pruning._ACTIVE.get().bypass("brem:unadmitted_backend")
            raise RuntimeError("oom")

    with pytest.raises(RuntimeError, match="oom"):
        fail()
    assert sink == scope.new_sink()


def test_sinks_merge_copy_and_shard():
    a, b = scope.new_sink(), scope.new_sink()
    a["admissions"]["brem"] = {"admitted": 1, "refused": 0}
    b["admissions"]["brem"] = {"admitted": 0, "refused": 2}
    b["bypasses"]["brem:below_admission_cells"] = 2
    b["dielectric_brem_calls"] = 1
    copied = scope.copy_sink(a)
    scope.merge_sinks(copied, b)
    assert copied["admissions"]["brem"] == {"admitted": 1, "refused": 2}
    assert a["admissions"]["brem"] == {"admitted": 1, "refused": 0}
    assert copied["bypasses"] == {"brem:below_admission_cells": 2}
    assert copied["dielectric_brem_calls"] == 1


def _base_case():
    from tests.montecarlo.runner.test_adaptive_stopping import _case

    return _case(n_families=2)


def test_case_field_identity_and_pickle():
    from pyrite.campaign.profiles import case_content_key

    case = _base_case()
    opted = replace(case, absorption_pruning={"threshold": 1e-8})
    assert opted.absorption_pruning == AbsorptionPruning().to_dict()
    assert "absorption_pruning" not in dict(case)
    assert case_content_key(opted) != case_content_key(case)
    assert case_content_key(replace(case, absorption_pruning={"threshold": 1e-6})) not in {
        case_content_key(opted),
        case_content_key(case),
    }
    assert pickle.loads(pickle.dumps(case)) == case
    assert len(case.__getstate__()) < len(opted.__getstate__())
    assert pickle.loads(pickle.dumps(opted)) == opted
    with pytest.raises(ValueError, match="threshold must lie"):
        replace(case, absorption_pruning={"threshold": 2.0})


def test_numerics_lowers_the_record_onto_cases():
    from pyrite.campaign.lowering import _with_run_options
    from pyrite.config import Numerics

    case = _base_case()
    plain = _with_run_options([case], Numerics())
    assert "absorption_pruning" not in dict(plain[0])
    numerics = Numerics(
        variance_reduction=VarianceReduction(absorption_pruning=AbsorptionPruning(threshold=1e-7))
    )
    (lowered,) = _with_run_options([case], numerics)
    assert lowered.absorption_pruning["threshold"] == 1e-7
    estimators = numerics.describe_numerics()["variance_reduction"]["effective"]
    assert estimators["absorption_pruning"]["threshold"] == 1e-7
    with pytest.raises(TypeError):
        Numerics(variance_reduction=VarianceReduction(absorption_pruning={"threshold": 1e-7}))


def test_pruning_is_a_scoring_only_field():
    from pyrite.scoring import SCORING_ONLY_FIELDS

    assert "absorption_pruning" in SCORING_ONLY_FIELDS


def _run(case):
    from pyrite.montecarlo import runner

    fixed = {**case, "Ne": 4, "Ne_brem": 4}
    return runner._spectrum_case(
        fixed, runner._transport_case(fixed, transport_core="per-electron")
    )


def test_live_case_refused_on_host_is_bit_identical():
    case = _base_case()
    reference = _run(case)
    opted = _run(replace(case, absorption_pruning={"threshold": 1e-8}))
    for key in ("brem_wide", "spec", "spec_characteristic"):
        np.testing.assert_array_equal(opted[key], reference[key], err_msg=key)
    record = opted["absorption_pruning"]
    assert record["admissions"]["brem"]["admitted"] == 0
    assert record["admissions"]["brem"]["refused"] >= 1
    assert set(record["bypasses"]) <= {
        "brem:unadmitted_backend",
        "brem:unadmitted_model",
        "eedl:outside_policy_route",
    }
    assert "absorption_pruning" not in reference


def test_live_case_admitted_prunes_only_the_continuum(monkeypatch):
    case = _base_case()
    reference = _run(case)
    import pyrite._absorption_pruning as public

    monkeypatch.setattr(pruning, "brem_admission_refusal", lambda *a, **k: None)
    # Thin HOPG is transparent over a 512-node block that reaches 30 keV; small
    # blocks isolate its opaque soft nodes so the scope's blocking is exercised.
    monkeypatch.setattr(public, "PHOTON_BLOCK", 4)
    # A threshold near one drops most pieces, so the omission is visible.
    opted = _run(replace(case, absorption_pruning={"threshold": 0.99}))
    for key in ("spec", "spec_characteristic"):
        np.testing.assert_array_equal(opted[key], reference[key], err_msg=key)
    record = opted["absorption_pruning"]
    if record["admissions"].get("brem", {}).get("admitted", 0) == 0:
        pytest.skip("continuum resolved to a non-BremsLib model in this environment")
    scale = float(np.max(reference["brem_wide"]))
    assert np.all(opted["brem_wide"] <= reference["brem_wide"] + 1e-12 * scale)
    counts = record["counts"]["brem"]
    # The production 512-node blocks must actually drop pieces (#1568 job 16785).
    assert counts["kept"] < counts["items"]
    assert np.any(opted["brem_wide"] < reference["brem_wide"])


def _streamable_case():
    case = dict(_base_case())
    case.pop("line_grid_policy", None)
    return {**case, "Ne": 12, "Ne_brem": 14}


def test_streamed_blocks_prune_as_the_joined_continuum(monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    monkeypatch.setattr(pruning, "brem_admission_refusal", lambda *a, **k: None)
    case = {**_streamable_case(), "absorption_pruning": {"threshold": 0.99}}
    joined = runner._spectrum_case(
        case, runner._transport_case(case, transport_core="per-electron")
    )
    streamed = run_case_streamed(case, 5, transport_core="per-electron")
    for key in ("spec", "spec_characteristic", "brem_wide"):
        np.testing.assert_allclose(streamed[key], joined[key], rtol=1e-12, atol=0, err_msg=key)
    record = streamed["absorption_pruning"]
    assert record["policy"]["threshold"] == 0.99
    # One admission decision per streamed block's continuum call.
    assert record["admissions"]["brem"]["admitted"] >= 2
    assert (
        record["counts"]["brem"]["items"] == joined["absorption_pruning"]["counts"]["brem"]["items"]
    )


def test_streamed_restore_accepts_a_pre_pruning_durable_state():
    from pyrite.montecarlo.runner.streamed_scoring import BlockSpectrumScorer

    class _Fallbacks:
        def restore(self, _):
            pass

    scorer = object.__new__(BlockSpectrumScorer)
    scorer.audit, scorer.split, scorer.fallbacks = None, None, _Fallbacks()
    scorer.diffracted = type("Diffracted", (), {})()
    sink = scope.new_sink()
    sink["bypasses"]["brem:below_admission_cells"] = 1
    state = (None, 0, 1, None, (None, {}, None), None, None, sink)
    scorer.restore(state)
    assert scorer.pruning == sink and scorer.pruning is not sink
    scorer.restore(state[:7])  # a durable state saved before #1568
    assert scorer.pruning == scope.new_sink()
