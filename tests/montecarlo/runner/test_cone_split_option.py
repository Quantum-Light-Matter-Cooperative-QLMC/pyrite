"""Detector-cone splitting as a case option (#379): policy, guardrails, weighted monitor.

Validation: detector-cone-variance-reduction
"""

import math
import os
import warnings
from dataclasses import replace

import numpy as np
import pytest

from pyrite._cone_splitting import (
    CONE_SPLIT_MODEL,
    CONE_SPLIT_TUNING_MODEL,
    ConeSplitLowGainWarning,
    ConeSplitting,
    automatic_cone_factor,
    automatic_target_weight,
    warn_low_gain,
)
from pyrite._precision import Precision
from pyrite.config import VarianceReduction
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner._case_geometry import _case_geometry
from pyrite.montecarlo.runner.adaptive import (
    case_measure,
    case_transport_core,
    transport_case_adaptive,
    without_wall_clock,
)
from pyrite.montecarlo.runner.transport_options import split_transport_kwargs
from pyrite.montecarlo.transport.cone_split import ConeSplit, history_sums
from tests.helpers import IS_FLOAT32, host_backend_only, real_eps, scaled_rtol, to_host
from tests.helpers.chunks import set_chunk_floor
from tests.montecarlo.runner.test_adaptive_stopping import _case

# 30 keV: a wide cone (1/gamma0 ~ 0.94 rad) and a high target weight make copies
# frequent in a few dozen histories; the low-gain warning is expected here.
POLICY = ConeSplitting(cone_factor=1.0, min_energy_fraction=0.0, target_weight=0.05)
# Fold/replay identities regroup the same row sums; on a float32 REAL session
# their reassociation error is a few dozen REAL ulps (#1920). fp64 keeps the
# historical bound.
_REASSOCIATION_EPS = 64


def _fold_rtol(host_rtol):
    return scaled_rtol(host_rtol, eps_multiple=_REASSOCIATION_EPS)


def _pin_fp64_brem(monkeypatch):
    """Exact brem fold claims need the all-FP64 continuum route.

    The default device route admits FP32 escape factors per scoring batch
    (#1634, within its own budget), so a whole population and its parts can
    round differently; these tests check copy bookkeeping, not that route.
    """
    monkeypatch.setenv("PYRITE_BREM_FP64_FUSED", "fp64")


def _base(*, energy_bins=None):
    return {**_case(n_families=2, energy_bins=energy_bins), "elastic_model": "elsepa"}


def _split(policy=POLICY, *, energy_bins=None):
    return {**_base(energy_bins=energy_bins), "cone_split": policy.to_dict()}


def _fourier_split(n):
    from pyrite.detectors import EnergyBins

    bins = EnergyBins(cxr=np.arange(200.0, 3000.0, 40.0))
    return {**_split(energy_bins=bins), "Ne": n, "Ne_brem": n, "line_quadrature": "bin-mean"}


def _settings(n):
    return Precision(
        target_rse=0.01,
        min_histories=n,
        max_histories=n,
        observables=("cxr", "brem"),
        brem_target_rse=0.01,
        brem_min_histories=n,
        brem_max_histories=n,
    )


def _monitor(case, n, chunk):
    with warnings.catch_warnings(), pytest.MonkeyPatch.context() as patch:
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        set_chunk_floor(patch, chunk)
        out = transport_case_adaptive(
            case, _settings(n), transport_core="auto", block_consumer=lambda block: None
        )
    return out["adaptive_sampling"]


def test_policy_defaults_round_trip_and_build():
    policy = ConeSplitting()
    assert policy.to_dict() == {
        "cone_factor": None,
        "min_energy_fraction": 0.4,
        "angle_scale": 1.0,
        "target_weight": None,
        "max_copies_per_electron": 1024,
        "model": CONE_SPLIT_MODEL,
        "tuning_model": CONE_SPLIT_TUNING_MODEL,
    }
    assert ConeSplitting.from_dict(policy.to_dict()) == policy
    with pytest.raises(ValueError, match="tuning_model"):
        ConeSplitting.from_dict({**policy.to_dict(), "tuning_model": "other"})
    with pytest.raises(ValueError, match="resolved"):
        policy.transport_parameters(5000.0)
    policy = ConeSplitting(cone_factor=8.0, target_weight=1e-3)
    assert "tuning_model" not in policy.to_dict()  # explicit records keep their identity
    assert policy.resolved(5000.0, 0.1) is policy
    cone = ConeSplit((0.0, 0.0, 2.0), **policy.transport_parameters(5000.0))
    gamma = 1.0 + 5000.0 / 510.99895
    assert cone.n_hat == (0.0, 0.0, 1.0)
    assert cone.half_angle_rad == pytest.approx(8.0 / gamma)
    assert cone.min_energy_keV == pytest.approx(2000.0)
    assert cone.angle_scale == 1.0 and cone.target_weight == 1e-3
    disabled = replace(policy, angle_scale=None).transport_parameters(5000.0)
    assert math.isinf(disabled["angle_scale"])


@pytest.mark.parametrize(
    "field, value",
    [
        ("cone_factor", 0.0),
        ("target_weight", -1.0),
        ("angle_scale", math.inf),
        ("min_energy_fraction", 1.0),
        ("max_copies_per_electron", 0),
        ("max_copies_per_electron", True),
        ("model", "other"),
    ],
)
def test_policy_validates_fields(field, value):
    with pytest.raises(ValueError, match=f"cone split {field}"):
        ConeSplitting(**{field: value})


def test_policy_rejects_unknown_fields_and_wide_cones():
    with pytest.raises(ValueError, match="unknown cone split"):
        ConeSplitting.from_dict({"cone": 1.0})
    with pytest.raises(ValueError, match="pi/2"):
        ConeSplitting(cone_factor=8.0).half_angle_rad(30.0)


@pytest.mark.parametrize(
    "key, value",
    [
        ("coherent_emission", True),
        ("temporal_profile", True),
        ("channeling", {"model": "planar"}),
        ("groove_spacing_ang", 1e4),
        ("gdf_source", {"path": "x"}),
        ("secondary_threshold_eV", 1e4),
        ("pair_production_model", "penelope-2024"),
        ("positron_transport", True),
        ("photon_transport", {"model": "x"}),
        ("transition_radiation", {"model": "two-beam"}),
        ("line_roulette", {"floor": 0.1}),
        ("transport_mode", "mixed"),
    ],
)
def test_case_guardrails_refuse(key, value):
    with pytest.raises(ValueError, match="detector-cone splitting"):
        POLICY.validate_case({**_base(), key: value})


def test_case_guardrails_need_elsepa():
    case = {k: v for k, v in _base().items() if k != "elastic_model"}
    POLICY.validate_case(case)  # Live omission is the ELSEPA production default.
    with pytest.raises(ValueError, match="elsepa"):
        POLICY.validate_case({**case, "elastic_model": "mott"})


def test_split_core_follows_analog_device_threshold_and_refuses_lockstep(monkeypatch):
    from pyrite.montecarlo.transport import batching
    from pyrite.montecarlo.transport.batching import split_transport_core

    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    monkeypatch.setattr(batching, "_cuda_transport_available", lambda: True)
    limit = batching.CUDA_TRANSPORT_MIN_ELECTRONS
    assert split_transport_core("auto", limit) == "per-electron"
    assert split_transport_core("auto", limit + 1) == "cuda"
    assert split_transport_core("per-electron", limit + 1) == "per-electron"
    assert case_transport_core(_split(), "cuda") == "cuda"
    assert case_transport_core({**_split(), "Ne_brem": limit + 1}) == "cuda"
    with pytest.raises(ValueError, match=r"no split port.*lockstep"):
        case_transport_core(_split(), "lockstep")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    with pytest.raises(ValueError, match=r"no split port.*lockstep"):
        case_transport_core(_split())


def test_option_off_adds_no_transport_keyword_and_low_energy_warns():
    assert split_transport_kwargs(_base()) == {}
    with pytest.warns(ConeSplitLowGainWarning, match="near-unit gain"):
        kwargs = split_transport_kwargs(_split())
    assert kwargs["_cone_split"].half_angle_rad == pytest.approx(1.0 / (1.0 + 30.0 / 510.99895))


@pytest.mark.parametrize(
    "energy_keV, degrees, factor, weight",
    [  # the settings of #1533 jobs 25283 and 25284
        (5000.0, 15.0, 1.355, 9.94e-2),
        (10000.0, 15.0, 2.914, 8.89e-3),
        (5000.0, 60.0, 6.30, 4.84e-4),
        (100000.0, 15.0, 8.0, 1.14e-6),
    ],
)
def test_automatic_tuning_follows_the_lobe_angle(energy_keV, degrees, factor, weight):
    angle = math.radians(degrees)
    policy = ConeSplitting().resolved(energy_keV, angle)
    assert policy.cone_factor == pytest.approx(factor, rel=5e-3)
    assert policy.target_weight == pytest.approx(weight, rel=5e-3)
    assert policy.half_angle_rad(energy_keV) < angle  # the beam starts outside the cone
    kept = ConeSplitting(cone_factor=1.0).resolved(energy_keV, angle)
    assert (kept.cone_factor, kept.target_weight) == (1.0, policy.target_weight)


def test_automatic_tuning_refuses_a_detector_inside_the_beam_lobe():
    boundary = math.sqrt(math.sqrt(10) - 1)
    for u in (0.0, 1.4, boundary):
        with pytest.raises(ValueError, match=r"tenfold.*analog transport or set cone_factor"):
            automatic_cone_factor(u)
    assert automatic_cone_factor(boundary + 1e-8) > 0.0
    assert automatic_target_weight(1.6) == 0.5


def test_automatic_cone_edge_enhancement_at_nominal_energy():
    for u in (1.6, 2.8, 5.4, 14.0, 51.0):
        k = automatic_cone_factor(u)
        enhancement = ((1 + u**2) / (1 + k**2)) ** 2
        if u == 51.0:
            assert k == 8.0 and enhancement > 10
        else:
            assert enhancement == pytest.approx(10, rel=1e-14)
        assert 0 < k < u


def test_low_gain_warning_follows_angle_as_well_as_energy():
    case = {"E0_keV": 5000.0}
    with pytest.warns(
        ConeSplitLowGainWarning, match=r"15 deg off the beam.*analog.*monitor.*unqualified"
    ):
        warn_low_gain(case, math.radians(15.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_low_gain(case, math.radians(90.0))


def test_transport_keywords_resolve_the_rule_from_the_case_geometry():
    case = {**_base(), "cone_split": ConeSplitting().to_dict()}
    beam, n_hat = _case_geometry(case)[2:4]
    expected = ConeSplitting().resolved(case["E0_keV"], math.acos(float(np.dot(beam, n_hat))))
    with pytest.warns(ConeSplitLowGainWarning):
        cone = split_transport_kwargs(case)["_cone_split"]
    assert cone.half_angle_rad == pytest.approx(expected.half_angle_rad(case["E0_keV"]))
    assert cone.target_weight == pytest.approx(expected.target_weight)


def test_capture_refuses_split_cases():
    case = {**_split(), "Ne": 4, "Ne_brem": 4}
    with pytest.raises(ValueError, match="trajectory capture"):
        runner._transport_case(case, trajectory_capture=object())


def test_copy_strata_fold_weights_copies_over_primaries():
    """A linear row tally folds to sum_c w_c x_c / N; copies of excluded parents drop."""
    from pyrite.montecarlo.runner.cone_split_strata import copy_strata, fold_copies

    ids = np.array([0, 0, 1, 2, 2, 2, 3])
    length = np.arange(1.0, 8.0)
    weight = np.array([0.25, 0.5, 0.25, 0.125])
    parent = np.array([0, 1, 3, 1])  # block-local parents
    segments = {
        "Ne": 2,
        "cone_split": {
            "copies": {"elec_id": ids, "L_ang": length, "Ne": 4},
            "weight": weight,
            "parent": parent,
            "electron_start": 2,
        },
    }

    def score(rows, n):
        return np.array([rows["L_ang"].sum() / n])

    per_copy = np.bincount(ids, weights=length)
    # Global parents 2, 3, 5, 3: only those below N = 4 are scored.
    keep = 2 + parent < 4
    expected = (weight[keep] * per_copy[keep]).sum() / 4
    np.testing.assert_allclose(fold_copies(segments, 4, score), [expected], rtol=1e-15)
    # scale = W n_c / N with n_c = N = 4; parent 5 (weight 0.25) is dropped.
    assert sorted(scale for scale, _, _ in copy_strata(segments, 4)) == [0.125, 0.25, 0.5]
    assert fold_copies({"Ne": 2}, 2, score) == 0.0

    def weighted(rows, n):
        w = to_host(rows["_cxr_copy_weights"])[rows["elec_id"]]
        return np.dot(w, rows["L_ang"]) / n

    # Retain the original copy IDs for non-contiguous parent selections.
    assert fold_copies(segments, 4, weighted, weighted_lines=True) == expected
    segments["cone_split"]["parent_range"] = (3, 5)
    assert (
        fold_copies(segments, 4, weighted, weighted_lines=True)
        == (weight[1] * per_copy[1] + weight[3] * per_copy[3]) / 4
    )
    assert fold_copies(segments, 3, weighted, weighted_lines=True) == 0.0


def test_pool_workers_run_split_cases_on_the_per_electron_core(monkeypatch):
    """The pool's automatic lockstep pin (``_worker_init``) yields to a split case."""
    from pyrite.montecarlo.runner.scheduling import _pool_worker

    case = {**_split(), "Ne": 24, "Ne_brem": 24}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        direct = runner._transport_case(case)["segs"]
        assert direct["cone_split"]["weight"].size > 0
        monkeypatch.setattr(runner, "_WORKER_INHERITED_CORE", "")
        monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
        pooled = _pool_worker(case, transport=True)(case)["segs"]
    assert os.environ["PYRITE_MC_TRANSPORT_CORE"] == "lockstep"
    np.testing.assert_array_equal(pooled["L_ang"], direct["L_ang"])
    np.testing.assert_array_equal(pooled["cone_split"]["weight"], direct["cone_split"]["weight"])


def test_brem_repair_replays_the_split_copies():
    case = {**_split(), "Ne": 24, "Ne_brem": 24}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        live = runner.run_case(case)
        repaired = runner._brem_for_case(case, live["E_grid_brem"])
    assert live["cone_split"]["copies"] > 0
    np.testing.assert_allclose(repaired, live["brem_wide"], rtol=_fold_rtol(1e-12))


def test_selection_continuum_folds_the_split_copies():
    """The selector's continuum share nets against copy-folded line yields (#379)."""
    from pyrite.montecarlo.runner.lattice_share import SelectionContinuum

    case = {**_split(), "Ne": 24, "Ne_brem": 24}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        segs = runner._transport_case(case)["segs"]
    assert segs["cone_split"]["weight"].size > 0
    primaries = {k: v for k, v in segs.items() if k != "cone_split"}
    n_hat = np.array([0.0, 0.0, -1.0])

    def background(segments):
        return SelectionContinuum(case, segments, n_hat, None, (1e3, 2e4), Ne=24).background(None)

    split, analog = background(segs), background(primaries)
    assert split > analog > 0.0


def test_case_stores_one_canonical_split_record():
    """A partial record normalizes to its full policy, model included (#379)."""
    from pyrite.campaign.profiles import case_content_key
    from pyrite.montecarlo.case import Case

    partial = {"cone_factor": 1.0, "min_energy_fraction": 0.0, "target_weight": 0.05}
    sparse = Case(**{**_base(), "cone_split": partial})
    full = Case(**{**_base(), "cone_split": POLICY.to_dict()})
    assert sparse["cone_split"] == POLICY.to_dict()
    assert sparse["cone_split"]["model"] == CONE_SPLIT_MODEL
    assert case_content_key(sparse) == case_content_key(full)


def test_policy_accepts_numpy_scalars_as_python_numbers():
    policy = ConeSplitting(
        cone_factor=np.float32(4.0),
        target_weight=np.float64(1e-3),
        max_copies_per_electron=np.int64(8),
    )
    assert type(policy.cone_factor) is float and type(policy.max_copies_per_electron) is int
    assert policy == ConeSplitting(cone_factor=4.0, target_weight=1e-3, max_copies_per_electron=8)


def test_split_spectrum_adds_weighted_copies():
    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case)
        split = runner._spectrum_case(case, transport)
        segs = {k: v for k, v in transport["segs"].items() if k != "cone_split"}
        primaries = runner._spectrum_case(case, {**transport, "segs": segs})
    assert transport["segs"]["cone_split"]["weight"].size > 0
    for key in ("brem_wide", "spec"):
        assert np.all(np.isfinite(split[key]))
        assert split[key].sum() > primaries[key].sum()


def _spectrum_yields(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        out = runner.run_case(case)
    yields = {
        "line": np.trapezoid(out["spec"], out["E_grid"]),
        "brem": np.trapezoid(out["brem_wide"], out.get("E_grid_brem", out["E_grid"])),
    }
    if out.get("spec_characteristic") is not None:
        yields["characteristic"] = np.trapezoid(out["spec_characteristic"], out["E_grid"])
    return yields, out.get("cone_split")


@pytest.mark.slow
def test_split_spectra_agree_with_analog_through_the_production_run():
    """Anchor: seeded public-option spectra match analog within seed-level error.

    Each seed is one full ``run_case`` of the same case with and without the
    ``cone_split`` key; copies are active on every split seed. Seeds are fixed,
    so the |z| bound is a deterministic regression pin, not a flaky test.
    """
    seeds, n = range(6), 32
    analog, split, copies = [], [], 0
    for seed in seeds:
        base = {**_base(), "Ne": n, "Ne_brem": n, "seed": seed}
        analog.append(_spectrum_yields(base)[0])
        values, record = _spectrum_yields({**base, "cone_split": POLICY.to_dict()})
        split.append(values)
        assert record is not None and record["copies"] > 0
        copies += record["copies"]
    assert copies > len(seeds)
    for name in analog[0]:
        a = np.array([row[name] for row in analog])
        b = np.array([row[name] for row in split])
        se = math.hypot(a.std(ddof=1), b.std(ddof=1)) / math.sqrt(len(seeds))
        assert a.mean() > 0.0 and se > 0.0
        assert abs(b.mean() - a.mean()) / se < 3.0, name


def test_monitor_scores_primary_plus_weighted_copies_per_history():
    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    settings = _settings(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        segs = runner._transport_case(case)["segs"]
    record = segs["cone_split"]
    parent = record["parent"]
    assert parent.size > 0 and record["killed"].any()
    measure = case_measure(case, settings)
    got = measure(0, n, segs)
    shared_measure = case_measure({**case, "_shared_strata_lines": True}, settings)
    shared = shared_measure(0, n, segs)
    plain = {k: v for k, v in segs.items() if k != "cone_split"}
    primary = measure(0, n, plain)
    copies = measure(0, parent.size, record["copies"])
    for name in ("cxr", "brem"):
        # history_sums is a host fold; production hands it host arrays too (#1920).
        p, c = to_host(primary[name]), to_host(copies[name])
        expected = history_sums(p, c, parent, record["weight"], n)
        np.testing.assert_array_equal(to_host(got[name]), expected)
        np.testing.assert_array_equal(to_host(shared[name]), expected)
        assert np.any(to_host(got[name]) != p)


def test_split_monitor_is_chunk_invariant():
    """Copies are keyed by (seed, electron, flight): blocks of 8 equal one block of 48."""
    case = _split()
    one = _monitor(case, 48, 48)
    blocks = _monitor(case, 48, 8)
    assert one["realized_electrons"] == blocks["realized_electrons"] == 48
    assert without_wall_clock(one) == without_wall_clock(blocks)
    analog = _monitor(_base(), 48, 48)
    assert analog["statistics"]["cxr"]["mean"] != one["statistics"]["cxr"]["mean"]
    for name in ("cxr", "brem"):
        assert one["statistics"][name]["figure_of_merit"] is not None


def test_split_refuses_observation_directions():
    from pyrite.montecarlo.runner.adaptive import validate_directions

    validate_directions(_split(), None)
    with pytest.raises(ValueError, match="single detector direction"):
        validate_directions(_split(), [(0.0, 0.0, 1.0)])


def test_numerics_lowers_cone_split_into_case_identity():
    from pyrite.campaign.lowering import _with_run_options
    from pyrite.config import Numerics
    from pyrite.montecarlo.case import Case

    case = Case(**_base())
    assert "cone_split" not in case
    (lowered,) = _with_run_options(
        [case], Numerics(variance_reduction=VarianceReduction(cone_split=POLICY))
    )
    assert lowered["cone_split"] == POLICY.to_dict()
    (unchanged,) = _with_run_options([case], Numerics())
    assert dict(unchanged) == dict(case)
    with pytest.raises(TypeError, match="ConeSplitting"):
        Numerics(variance_reduction=VarianceReduction(cone_split=POLICY.to_dict()))
    omitted = {k: v for k, v in _base().items() if k != "elastic_model"}
    (lowered_default,) = _with_run_options(
        [Case(**omitted)], Numerics(variance_reduction=VarianceReduction(cone_split=POLICY))
    )
    assert lowered_default["elastic_model"] == "elsepa"
    # Case validation runs the cone guardrail on replace().
    mott = {k: v for k, v in _base().items() if k != "atomic_electron_deflection"}
    with pytest.raises(ValueError, match="elsepa"):
        _with_run_options(
            [Case(**{**mott, "elastic_model": "mott"})],
            Numerics(variance_reduction=VarianceReduction(cone_split=POLICY)),
        )


@pytest.mark.parametrize(
    "guard, hinted",
    [("max_electron_share", True), ("effective_sample_size", True), ("stability", False)],
)
def test_statistics_limited_names_split_when_few_histories_dominate(guard, hinted):
    from pyrite.montecarlo.runner.adaptive import _split_hint

    passes = {"max_electron_share": True, "effective_sample_size": True, "stability": True}
    statistics = {"statistics": {"cxr": {"passes": {**passes, guard: False}}}}
    admissible = {**_base(), "E0_keV": 5000.0}
    assert bool(_split_hint(admissible, statistics)) is hinted
    assert _split_hint(_split(), statistics) == ""
    # Never named where the default option would refuse the case.
    assert _split_hint({**admissible, "elastic_model": "mott"}, statistics) == ""
    assert _split_hint(_base(), statistics) == ""  # 30 keV: no expected gain
    shallow = {**admissible, "theta_obs_rad": math.radians(15.0)}
    assert _split_hint(shallow, statistics) == ""  # gamma0*theta = 2.8


def test_weight_ladder_is_unbiased_and_lands_on_powers_of_two():
    from pyrite.montecarlo.transport.cone_split import split_stream_keys, weight_ladder

    rng = np.random.default_rng(7)
    n = 200_000
    weights = np.exp(rng.uniform(np.log(1e-4), np.log(0.9), n))
    keys = split_stream_keys(np.arange(n, dtype=np.uint64))
    flights = rng.integers(0, 10_000, n)
    kept, ladder = weight_ladder(weights, keys, flights)
    assert np.all(ladder >= weights) and np.all(ladder < 2.0 * weights)
    np.testing.assert_array_equal(np.log2(ladder), np.round(np.log2(ladder)))
    assert kept.mean() > 0.5
    # E[W 1{kept}] = w, per history and in aggregate.
    score = np.where(kept, ladder, 0.0)
    se = score.std(ddof=1) / np.sqrt(n)
    assert abs(score.mean() - weights.mean()) < 5.0 * se
    # Exact powers of two are kept surely at their own weight.
    exact = np.array([0.25, 2.0**-10, 1.0])
    kept, ladder = weight_ladder(exact, keys[:3], flights[:3])
    assert kept.all()
    np.testing.assert_array_equal(ladder, exact)
    # The draw is keyed: the same (key, flight) gives the same decision.
    again = weight_ladder(weights[:100], keys[:100], flights[:100])
    np.testing.assert_array_equal(
        again[0], weight_ladder(weights[:100], keys[:100], flights[:100])[0]
    )


def test_public_option_copies_carry_power_of_two_weights():
    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        record = runner._transport_case(case)["segs"]["cone_split"]
    weight = record["weight"]
    assert weight.size > 0
    np.testing.assert_array_equal(np.log2(weight), np.round(np.log2(weight)))


def test_copy_audit_folds_line_mass_onto_parents():
    """Line-yield statistics read m_i + sum_c W m_c per primary; sums add at W."""
    from pyrite.montecarlo.runner.emission_adapters import _fold_copy_audit

    record = {
        "weight": np.array([0.25, 0.25, 0.5]),
        "parent": np.array([1, 0, 1]),
        "electron_start": 2,
    }
    caller = {"n_electrons": 5, "line_mass": 10.0, "electron_mass": np.ones(5)}
    stratum = {"elec_id": np.array([0, 0, 1])}  # rows of copies 0 and 1 (W = 0.25)
    audit = {"line_mass": 4.0, "mass_above": 1.0, "electron_mass": np.array([3.0, 1.0, 0.0])}
    _fold_copy_audit(caller, audit, record, stratum)
    assert caller["line_mass"] == 11.0 and caller["mass_above"] == 0.25
    # Copy 0 -> global parent 3, copy 1 -> global parent 2.
    np.testing.assert_array_equal(caller["electron_mass"], [1.0, 1.0, 1.25, 1.75, 1.0])


def test_reflection_selection_scores_only_mass_for_copy_strata():
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.reflection_cutoff import _band_evaluator, axis_band_eV

    n = 24
    case = _fourier_split(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case)
    segments = transport["segs"]
    assert segments["cone_split"]["weight"].size > 0
    grid = transport["E_grid"]
    band = axis_band_eV(grid, "bin-mean")
    audit = {"band_eV": band}
    batch = EmissionBatch(
        segments, grid, case, transport["n_hat"], groove=transport["groove"], truncation_audit=audit
    )
    emission = select_emission(case)
    spectrum = emission.cxr.evaluate(batch, "spec").values
    assert np.any(_to_cpu(spectrum) > 0)
    expected_mass = float(_to_cpu(audit["band_mass"])) / n
    assert expected_mass > 0

    values, mass = _band_evaluator(emission, batch, n)(case, grid, band)
    np.testing.assert_array_equal(_to_cpu(values), np.zeros_like(grid))
    assert mass == pytest.approx(expected_mass, rel=1e-12, abs=0.0)


def test_grid_populations_carry_copy_lines_at_their_weight():
    from pyrite.montecarlo.runner.cone_split_strata import copy_strata
    from pyrite.montecarlo.runner.cxr_grid import _direction_populations
    from pyrite.montecarlo.runner.electron_blocks import iter_sized_electron_blocks

    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        segs = runner._transport_case(case)["segs"]
    E_grid, _, _, n_hat, groove = runner._case_geometry(case)
    band = (float(E_grid[0]), float(E_grid[-1]))
    args = (case, n_hat, n, None, groove, *band, None)

    def mass(populations):
        return sum(float(np.sum(p.weight * p.width_eV)) for p in populations)

    plain = {k: v for k, v in segs.items() if k != "cone_split"}
    full = mass(_direction_populations(args[0], segs, *args[1:]))
    primaries = mass(_direction_populations(args[0], plain, *args[1:]))
    expected = 0.0
    for scale, rows, n_copies in copy_strata(segs, n):
        alone = mass(_direction_populations(args[0], rows, *args[1:]))
        expected += scale * n / n_copies * alone
    assert expected > 0.0
    np.testing.assert_allclose(full, primaries + expected, rtol=_fold_rtol(1e-10))
    # The streamed grid pass collects a block slice by slice (#1527).
    parts = list(iter_sized_electron_blocks(segs, lambda: 7))
    assert len(parts) > 1
    sliced = sum(mass(_direction_populations(args[0], part, *args[1:])) for part in parts)
    np.testing.assert_allclose(sliced, full, rtol=_fold_rtol(1e-10))


@pytest.mark.parametrize("blocks", [None, 3])
def test_continuum_folds_copies_exactly_once(monkeypatch, blocks):
    """Copies add once: not again at the native re-entry, nor per electron block."""
    from pyrite.montecarlo.runner import emission
    from pyrite.montecarlo.runner.electron_blocks import iter_electron_blocks

    _pin_fp64_brem(monkeypatch)
    if blocks is not None:  # the GPU headroom/OOM branch of score_in_electron_blocks

        def blocked(score, segments):
            return sum(score(block) for block in iter_electron_blocks(segments, blocks))

        monkeypatch.setattr(emission, "score_in_electron_blocks", blocked)
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_continuum

    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case)
    segs, record = transport["segs"], transport["segs"]["cone_split"]
    continuum = select_continuum(case)
    E_brem = np.asarray(transport["E_brem"], dtype=float)

    def brem(segments, limit):
        batch = EmissionBatch(
            runner._segments_on_device(segments), E_brem, case, transport["n_hat"],
            case.get("abs_layers"), transport["groove"], electron_limit=limit,
        )  # fmt: skip
        return np.asarray(continuum.evaluate(batch, "brem_wide").values, dtype=float)

    added = brem(segs, n) - brem({k: v for k, v in segs.items() if k != "cone_split"}, n)
    # Independent: every copy scored on its own population, weighted, over N.
    copies = record["copies"]
    assert copies["_cone_split_copy"] is True
    expected = np.zeros_like(added)
    ids = np.asarray(copies["elec_id"])
    for c, w in enumerate(record["weight"]):
        alone = {**copies, "elec_id": np.where(ids == c, 0, 1)}
        expected += w * brem(alone, 1) / n
    np.testing.assert_allclose(added, expected, rtol=_fold_rtol(1e-10), atol=1e-30)


def test_retained_block_join_keeps_every_split_record(monkeypatch):
    """Chunks of 8 join to the one-chunk record and spectrum (#361 with splitting)."""
    case = _split()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        runs = []
        for chunk in (48, 8):
            set_chunk_floor(monkeypatch, chunk)
            runs.append(transport_case_adaptive(case, _settings(48), transport_core="auto"))
        one, blocks = runs
        spectra = [runner._spectrum_case(case, out) for out in (one, blocks)]
    a, b = one["segs"]["cone_split"], blocks["segs"]["cone_split"]
    for key in ("parent", "weight", "flight", "killed"):
        np.testing.assert_array_equal(a[key], b[key])
    assert a["copies"]["Ne"] == b["copies"]["Ne"] == a["weight"].size > 0
    assert a["copies"]["_cone_split_copy"] is b["copies"]["_cone_split_copy"] is True
    for key in ("brem_wide", "spec"):
        np.testing.assert_allclose(spectra[1][key], spectra[0][key], rtol=1e-12)


def test_split_provenance_reaches_spectrum_output_and_numerics():
    from pyrite.config import Numerics, VarianceReduction

    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case)
        out = runner._spectrum_case(case, transport)
    record = out["cone_split"]
    weights = transport["segs"]["cone_split"]["weight"]
    assert record["model"] == CONE_SPLIT_MODEL and record["primaries"] == n
    assert (
        record["copies"] == weights.size == sum(s["copies"] for s in record["copy_weight_strata"])
    )
    assert record["half_angle_rad"] == pytest.approx(POLICY.half_angle_rad(case["E0_keV"]))
    assert record["primaries_killed"] == int(transport["segs"]["cone_split"]["killed"].sum())
    described = Numerics(variance_reduction=VarianceReduction(cone_split=POLICY))
    effective = described.describe_numerics()["variance_reduction"]["effective"]
    assert effective["cone_split"] == POLICY.to_dict()
    assert "cone_split" not in Numerics().describe_numerics()["variance_reduction"]["effective"]


@pytest.mark.parametrize("shared", [False, True], ids=["strata", "shared-fourier"])
def test_streamed_split_spectrum_matches_the_retained_path(shared, monkeypatch):
    """Blocks of 8 stream the same weighted spectra and provenance as one join."""
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    _pin_fp64_brem(monkeypatch)
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL
    from pyrite.montecarlo.spectrum.cxr._bin_queue import SharedLineSink
    from pyrite.montecarlo.spectrum.cxr._cpu_reduce import numpy_backend

    case = {**_split(), "Ne": 24, "Ne_brem": 24}
    weighted_bindings = []
    if shared:
        if not numpy_backend():
            pytest.skip("shared Fourier queues require the NumPy backend")
        case = _fourier_split(24)
        bind = SharedLineSink.bind

        def record_bind(sink, state, queues):
            if sink.weight != 1.0:
                weighted_bindings.append(sink.weight)
            return bind(sink, state, queues)

        monkeypatch.setattr(SharedLineSink, "bind", record_bind)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        retained = runner._spectrum_case(case, runner._transport_case(case))
        if shared:
            case = {**case, "_shared_strata_lines": True}
        streamed = run_case_streamed(case, 8, transport_core="per-electron")
    if shared:
        assert weighted_bindings
        assert float(np.max(retained["spec"])) > 0
    for key in ("spec", "brem_wide", "spec_characteristic"):
        # Each Fourier flush chooses its image period from the lines it holds.
        tolerance = FOURIER_RESIDUAL_TOL if shared and key == "spec" else _fold_rtol(1e-10)
        atol = tolerance * float(np.max(np.abs(retained[key])))
        np.testing.assert_allclose(
            streamed[key], retained[key], rtol=_fold_rtol(1e-12), atol=atol, err_msg=key
        )
    assert streamed["cone_split"] == retained["cone_split"]


def _sampled_mosaic_split(n):
    from pyrite.detectors import EnergyBins

    return {
        **_case(n_families=2, energy_bins=EnergyBins(cxr=np.arange(200.0, 3000.0, 40.0))),
        "elastic_model": "elsepa",
        "cone_split": POLICY.to_dict(),
        "Ne": n,
        "Ne_brem": n,
        "line_quadrature": "bin-mean",
        "mosaic_mc_sampling": "history",
        "mosaic_mc_fwhm_rad": np.deg2rad(3.5),
        "mosaic_mc_nodes": 2,
    }


ORIENTATION_ROUTES = ("mc", "mc-sampled", "quadrature", "fiber-mc", "roll", "roll-mc", "joint")


def _orientation_split(n, mode):
    from pyrite.config import FiberAverage
    from pyrite.montecarlo.spectrum.cxr.fiber import FiberCXRModel

    assert mode in ORIENTATION_ROUTES
    case = _sampled_mosaic_split(n)
    if mode not in ("joint", "mc-sampled"):
        case.pop("mosaic_mc_sampling")
    if mode in ("roll", "quadrature"):
        case["mosaic_mc_fwhm_rad"] = None
    if mode in ("mc", "mc-sampled"):
        return case
    roll = "quadrature" if mode in ("quadrature", "fiber-mc") else "history"
    domain = FiberCXRModel.from_numerics(
        FiberAverage(cutoff_invang=4, azimuth_count=2, roll_sampling=roll)
    )
    return {**case, "cxr_fiber": domain.case_record(), "cxr_fiber_batch_size": 8}


def test_weighted_copy_lines_score_once_and_preserve_audits(monkeypatch):
    """The selector, edge audit and parent samples see the same weights as the spectrum."""
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch, select_emission
    from pyrite.montecarlo.runner.reflection_cutoff import _band_evaluator, axis_band_eV
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    case = _sampled_mosaic_split(96)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        tp = runner._transport_case(case, transport_core="per-electron")
    segs = tp["segs"]
    split = segs["cone_split"]
    grid = tp["E_grid"]
    band = axis_band_eV(grid, "bin-mean")
    emission = select_emission(case)
    calls = []
    score = runner._cxr_for_segments

    def record(rows, *args, **kwargs):
        if "_mosaic_copy_parents" in rows:
            calls.append(to_host(rows["elec_id"]))
        return score(rows, *args, **kwargs)

    monkeypatch.setattr(runner, "_cxr_for_segments", record)

    def evaluate(current):
        calls.clear()
        audit = dict(start_eV=band[0], stop_eV=band[1], n_electrons=case["Ne"], band_eV=band)
        batch = EmissionBatch(segs, grid, current, tp["n_hat"], truncation_audit=audit)
        spec = emission.cxr.evaluate(batch, "spec").values
        count = len(calls)
        _, mass = _band_evaluator(emission, batch, case["Ne"])(current, grid, band)
        assert len(calls) == 2 * count
        return to_host(spec), audit, mass, count

    ref, expected, band_mass, strata = evaluate(case)
    assert strata > 1 and band_mass > 0
    spec, audit, mass, count = evaluate({**case, "_weighted_copy_lines": True})
    assert count == 1
    for ids in calls:
        np.testing.assert_array_equal(ids, to_host(split["copies"]["elec_id"]))
    assert mass == pytest.approx(band_mass, rel=_fold_rtol(1e-12), abs=0)
    for key in ("line_mass", "mass_above", "mass_below", "band_mass", "electron_mass"):
        np.testing.assert_allclose(
            to_host(audit[key]), to_host(expected[key]), rtol=_fold_rtol(1e-12)
        )
    np.testing.assert_allclose(spec, ref, rtol=0, atol=FOURIER_RESIDUAL_TOL * np.max(ref))


@host_backend_only("bitwise comparison of the original host copy strata")
@pytest.mark.parametrize("mode,roulette", [("joint", False), ("mc-sampled", True)])
def test_weighted_copy_trial_keeps_fiber_and_roulette_strata(monkeypatch, mode, roulette):
    """The #1638 trial must leave #1535's own copy and draw accounting intact."""
    from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette

    case = _orientation_split(16, mode)
    if roulette:
        case["line_roulette"] = LineRoulette(
            floor=0.5, pilot_histories=2, model=SPLIT_ROULETTE_MODEL
        ).to_dict()
    score = runner._cxr_for_segments
    copies = []

    def record(rows, *args, **kwargs):
        assert "_cxr_copy_weights" not in rows
        if "_mosaic_copy_parents" in rows:
            copies.append(len(rows["elec_id"]))
        return score(rows, *args, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        reference = runner._spectrum_case(case, transport)
        monkeypatch.setattr(runner, "_cxr_for_segments", record)
        trial = runner._spectrum_case({**case, "_weighted_copy_lines": True}, transport)
    assert copies and reference["cone_split"]["copies"] > 0
    np.testing.assert_array_equal(trial["spec"], reference["spec"])
    assert trial["cone_split"] == reference["cone_split"]
    if roulette:
        assert trial["line_roulette"] == reference["line_roulette"]


@pytest.mark.parametrize("weighted", [False, True])
def test_sampled_mosaic_split_spectra_are_invariant_to_live_blocking(weighted):
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    case = _sampled_mosaic_split(48 if weighted else 24)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        retained = runner._spectrum_case(case, transport)
        streamed = run_case_streamed(
            {**case, "_weighted_copy_lines": True} if weighted else case,
            8,
            transport_core="per-electron",
        )

    split = transport["segs"]["cone_split"]
    assert np.any(split["parent"] >= 8)
    assert streamed["cone_split"] == retained["cone_split"]
    peak = float(np.max(retained["spec"]))
    assert peak > 0
    np.testing.assert_allclose(
        streamed["spec"], retained["spec"], rtol=0.0, atol=FOURIER_RESIDUAL_TOL * peak
    )


@host_backend_only("compare seeded host reductions across different adaptive block boundaries")
@pytest.mark.parametrize(("seed", "multiple_weights"), [(163800, True), (163801, False)])
def test_weighted_mosaic_stream_matches_retained_adaptive_prefix(
    monkeypatch, seed, multiple_weights
):
    """Check global copy lineage across a mid-block brem freeze and a later CXR stop."""
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    # Relax the guards to force different realized prefixes on this tiny fixture.
    settings = Precision(
        target_rse=0.5,
        min_histories=48,
        max_histories=64,
        observables=("cxr", "brem"),
        brem_target_rse=0.5,
        brem_min_histories=24,
        brem_max_histories=64,
        max_history_share=1.0,
        min_effective_histories=0.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    case = {**_sampled_mosaic_split(64), "seed": seed, "adaptive_precision": settings.to_dict()}
    score = runner._cxr_for_segments
    weighted_rows = []

    def record(rows, *args, **kwargs):
        if "_cxr_copy_weights" in rows:
            ids = rows["elec_id"]
            parents = rows["_mosaic_copy_parents"][ids]
            weighted_rows.extend(zip(parents, rows["_cxr_copy_weights"][ids], strict=True))
        return score(rows, *args, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(case, transport_core="per-electron")
        retained = runner._spectrum_case(case, transport)
        monkeypatch.setattr(runner, "_cxr_for_segments", record)
        streamed = run_case_streamed(
            {**case, "_shared_strata_lines": True, "_weighted_copy_lines": True},
            16,
            transport_core="per-electron",
        )

    expected = without_wall_clock(retained["adaptive_sampling"])
    assert expected["stop_reason"] == "converged"
    assert expected["realized_electrons_brem"] == 24
    assert expected["realized_electrons"] == 48
    assert without_wall_clock(streamed["adaptive_sampling"]) == expected
    assert streamed["cone_split"] == retained["cone_split"]
    split = transport["segs"]["cone_split"]
    ids = split["copies"]["elec_id"]
    assert (len(np.unique(split["weight"])) > 1) == multiple_weights
    assert np.any(split["parent"] >= 24)
    assert weighted_rows == list(zip(split["parent"][ids], split["weight"][ids], strict=True))
    for key in ("E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(streamed[key], retained[key])
    for key in ("spec", "spec_characteristic", "brem", "brem_wide"):
        tolerance = FOURIER_RESIDUAL_TOL if key == "spec" else _fold_rtol(1e-10)
        peak = float(np.max(np.abs(retained[key])))
        np.testing.assert_allclose(streamed[key], retained[key], rtol=0, atol=tolerance * peak)


def test_sampled_mosaic_split_monitor_is_chunk_invariant():
    case = _sampled_mosaic_split(48)
    one = _monitor(case, 48, 48)
    blocks = _monitor(case, 48, 8)
    assert without_wall_clock(one) == without_wall_clock(blocks)


def _assert_same_streamed_split(actual, reference):
    assert reference["cone_split"]["copies"] > 0
    for key in ("cone_split", "n_segments", "brem_lattice_share"):
        assert actual[key] == reference[key]
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)


@host_backend_only("bitwise restart comparison uses deterministic host reductions")
@pytest.mark.parametrize(
    "phase_to_interrupt,mode",
    [
        *(("scoring", mode) for mode in ORIENTATION_ROUTES),
        pytest.param("stopping", "mc-sampled", marks=pytest.mark.slow),
        ("grid", "mc-sampled"),
    ],
)
def test_orientation_split_resumes_a_committed_streamed_prefix(
    monkeypatch, tmp_path, phase_to_interrupt, mode
):
    from pyrite._cxr_grid_policy import resolve_cxr_grid_policy
    from pyrite.montecarlo.runner import block_transport, cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    adaptive = phase_to_interrupt != "scoring"
    case = _orientation_split(24 if adaptive else 16, mode)
    monkeypatch.delenv("PYRITE_STREAM_CHECKPOINT_DIR", raising=False)
    if adaptive:
        case["line_grid_policy"] = resolve_cxr_grid_policy(
            start_eV=200.0,
            stop_eV=3700.0,
            bandwidth_policy="kinematic-ceiling",
            per_call={"quadrature": "bin-mean", "resolution": "sinc-nyquist"},
        ).payload()
        case["adaptive_precision"] = Precision(
            target_rse=0.5,
            min_histories=24,
            max_histories=32,
            observables=("cxr",),
            max_history_share=1.0,
            min_effective_histories=0.0,
            max_variance_of_variance=1.0,
            stability_checks=0,
        ).to_dict()
        set_chunk_floor(monkeypatch, 8)
        monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda _: None)
        monkeypatch.setattr(cxr_grid, "store_coordinates", lambda *_: None)

    transport = block_transport.retry_step_budget
    announce = runner._announce_transport_pass
    phase = None
    starts = []

    def announced(name):
        nonlocal phase
        phase = name
        return announce(name)

    def interrupt(*args, start, **kwargs):
        if phase == phase_to_interrupt:
            starts.append(start)
            if starts == [0, 8]:
                raise InterruptedError("second block interrupted")
        return transport(*args, start=start, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        reference = run_case_streamed(case, 8, transport_core="per-electron")
        monkeypatch.setattr(runner, "_announce_transport_pass", announced)
        monkeypatch.setattr(block_transport, "retry_step_budget", interrupt)
        with pytest.raises(InterruptedError, match="second block interrupted"):
            run_case_streamed(case, 8, transport_core="per-electron", checkpoint_dir=tmp_path)
        assert list(tmp_path.rglob("state.pkl"))
        resumed = run_case_streamed(case, 8, transport_core="per-electron", checkpoint_dir=tmp_path)

    assert starts == ([0, 8, 8, 16] if adaptive else [0, 8, 8])
    assert not list(tmp_path.rglob("state.pkl"))
    _assert_same_streamed_split(resumed, reference)
    if adaptive:
        assert resumed["adaptive_sampling"]["stop_reason"] == "converged"
        assert resumed["adaptive_sampling"]["realized_electrons"] == 24
        assert without_wall_clock(resumed["adaptive_sampling"]) == without_wall_clock(
            reference["adaptive_sampling"]
        )


@host_backend_only("bitwise retry comparison uses deterministic host reductions")
@pytest.mark.parametrize(
    "roulette,mode", [(False, "mc-sampled"), *((True, mode) for mode in ORIENTATION_ROUTES)]
)
def test_orientation_split_retries_a_nonzero_streamed_block(monkeypatch, roulette, mode):
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.transport import TransportStepLimitError

    case = _orientation_split(24, mode)
    if roulette:
        from pyrite._line_roulette import SPLIT_ROULETTE_MODEL, LineRoulette

        case["line_roulette"] = LineRoulette(
            floor=0.5, pilot_histories=2, model=SPLIT_ROULETTE_MODEL
        ).to_dict()
    simulate = runner.case_driver.simulate_trajectories
    attempts = []

    def fail_initial_budget(*args, max_steps, **kwargs):
        start = kwargs["_electron_start"]
        attempts.append((start, max_steps))
        if start == 8 and max_steps == 1000:
            raise TransportStepLimitError(1, args[1], max_steps)
        return simulate(*args, max_steps=max_steps, **kwargs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        reference = run_case_streamed(case, 8, transport_core="per-electron")
        monkeypatch.setenv("PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS", "1000")
        monkeypatch.setattr(runner.case_driver, "simulate_trajectories", fail_initial_budget)
        retried = run_case_streamed(case, 8, transport_core="per-electron")

    assert attempts == [(0, 1000), (8, 1000), (8, 2000), (16, 1000)]
    _assert_same_streamed_split(retried, reference)
    if roulette:
        assert reference["line_roulette"]["primaries_at_floor"] > 0
        assert retried["line_roulette"] == reference["line_roulette"]


@host_backend_only("shared Fourier queues require the NumPy backend")
@pytest.mark.parametrize("streamed", [False, True], ids=["retained", "streamed"])
def test_shared_strata_preserve_sampled_mosaic_realizations(monkeypatch, streamed):
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from pyrite.montecarlo.spectrum.cxr import _mosaic_sampled
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    case = {
        **_fourier_split(24),
        "mosaic_mc_sampling": "history",
        "mosaic_mc_fwhm_rad": np.deg2rad(3.5),
        "mosaic_mc_nodes": 2,
    }
    realizations = []
    draw = _mosaic_sampled.history_tilts

    def record_draw(seed, ids, width, count):
        tilts = draw(seed, ids, width, count)
        realizations.append((ids.copy(), tilts))
        return tilts

    monkeypatch.setattr(_mosaic_sampled, "history_tilts", record_draw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        if not streamed:
            frozen = runner._transport_case(case)
        results, records = [], []
        for shared in (False, True):
            realizations.clear()
            current = {**case, "_shared_strata_lines": shared}
            result = (
                run_case_streamed(current, 8, transport_core="per-electron")
                if streamed
                else runner._spectrum_case(current, frozen)
            )
            results.append(result)
            records.append(realizations.copy())

    reference, shared = results
    assert reference["cone_split"]["copies"] > 0
    assert shared["cone_split"] == reference["cone_split"]
    assert records[0]
    for (ref_ids, ref_tilts), (ids, tilts) in zip(*records, strict=True):
        np.testing.assert_array_equal(ids, ref_ids)
        np.testing.assert_array_equal(tilts, ref_tilts)
    peak = float(np.max(reference["spec"]))
    assert peak > 0
    np.testing.assert_allclose(
        shared["spec"], reference["spec"], rtol=0, atol=FOURIER_RESIDUAL_TOL * peak
    )


@host_backend_only("shared Fourier queues require the NumPy backend")
@pytest.mark.parametrize("weighted", [False, True], ids=["shared", "weighted-mosaic"])
def test_shared_strata_preserve_adaptive_uncertainty(weighted):
    from pyrite.montecarlo.spectrum.cxr._bin_fourier import FOURIER_RESIDUAL_TOL

    # At 48 histories the sampled fixture includes multiple copy weights.
    # Relaxed stopping exercises the realized prefix, not interval coverage.
    minimum, maximum = (48, 64) if weighted else (24, 32)
    settings = Precision(
        target_rse=0.5,
        min_histories=minimum,
        max_histories=maximum,
        observables=("cxr",),
        batch_means_band_eV=(200.0, 3000.0),
        max_history_share=1.0,
        min_effective_histories=0.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    case = _sampled_mosaic_split(maximum) if weighted else _fourier_split(maximum)
    case["adaptive_precision"] = settings.to_dict()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        results = []
        for shared in (False, True):
            current = {**case, "_shared_strata_lines": shared}
            if weighted and shared:
                current["_weighted_copy_lines"] = True
            results.append(runner._spectrum_case(current, runner._transport_case(current)))

    reference, shared = results
    assert reference["cone_split"]["copies"] > 0
    assert shared["cone_split"] == reference["cone_split"]
    ref_sampling = without_wall_clock(reference["adaptive_sampling"])
    sampling = without_wall_clock(shared["adaptive_sampling"])
    if weighted:
        assert sampling["realized_electrons"] == minimum
        assert len(shared["cone_split"]["copy_weight_strata"]) > 1
    ref_batches, batches = ref_sampling.pop("batch_means"), sampling.pop("batch_means")
    assert sampling == ref_sampling
    assert batches["n_batches"] == ref_batches["n_batches"] > 1
    for slot in ("spec", "brem_wide"):
        np.testing.assert_array_equal(batches[slot]["E_eV"], ref_batches[slot]["E_eV"])
        peak = float(np.max(ref_batches[slot]["mean"]))
        assert peak > 0
        tolerance = FOURIER_RESIDUAL_TOL * peak if slot == "spec" else 0.0
        for key in ("mean", "standard_error"):
            np.testing.assert_allclose(
                batches[slot][key], ref_batches[slot][key], rtol=0, atol=tolerance
            )


def test_independent_stopping_with_split_matches_fixed_pair_and_batch_means(monkeypatch):
    """#366 brem-prefix stopping on a split case: realized pair equals the fixed run.

    Copies of primaries past the brem freeze drop from brem with their parents;
    every batch-means batch folds only its own primaries' copies.
    """
    _pin_fp64_brem(monkeypatch)
    settings = Precision(
        target_rse=1.0,
        min_histories=48,
        max_histories=64,
        observables=("cxr", "brem"),
        brem_target_rse=1.0,
        brem_min_histories=24,
        brem_max_histories=64,
        batch_means_band_eV=(1000.0, 10000.0),
        max_history_share=1.0,
        min_effective_histories=0.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    case = {**_split(), "E_cut_lines_keV": 29.0, "E_cut_brem_keV": 1.0}
    requested = {
        **case,
        "Ne": settings.max_histories,
        "Ne_brem": settings.max_histories,
        "adaptive_precision": settings.to_dict(),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        transport = runner._transport_case(requested)
        output = runner._spectrum_case(requested, transport)
        record = output["adaptive_sampling"]
        n, nb = record["realized_electrons"], record["realized_electrons_brem"]
        assert nb < n
        fixed = {**case, "Ne": n, "Ne_brem": nb}
        reference_transport = runner._transport_case(fixed)
        reference = runner._spectrum_case(fixed, reference_transport)
    split = transport["segs"]["cone_split"]
    parents = split["electron_start"] + split["parent"]
    # Copies on both sides of the brem prefix exercise the drop.
    assert np.any(parents < nb) and np.any(parents >= nb)
    np.testing.assert_array_equal(
        split["parent"], reference_transport["segs"]["cone_split"]["parent"]
    )
    np.testing.assert_array_equal(
        split["weight"], reference_transport["segs"]["cone_split"]["weight"]
    )
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid"):
        np.testing.assert_array_equal(output[key], reference[key], err_msg=key)
    batches = record["batch_means"]
    for key, axis in (("spec", "E_grid"), ("brem_wide", "E_grid_brem")):
        energies = np.asarray(output[axis])
        mask = (energies >= 1000) & (energies <= 10000)
        expected = output[key][mask]
        # Strata rescaling per batch reassociates the copy sums.
        tolerance = _REASSOCIATION_EPS * max(np.finfo(expected.dtype).eps, real_eps())
        np.testing.assert_allclose(
            batches[key]["mean"], expected, rtol=tolerance, atol=tolerance * np.abs(expected).max()
        )


@pytest.mark.parametrize("route", ["checkpoint", "shard"])
def test_split_record_survives_checkpoint_and_resume_shards(tmp_path, route):
    """A resumed sweep reloads split spectra and copy provenance unchanged."""
    from pyrite.checkpoints import _checkpoint_store as store
    from pyrite.results.store import store_result

    n = 24
    case = {**_split(), "Ne": n, "Ne_brem": n}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConeSplitLowGainWarning)
        out = runner._spectrum_case(case, runner._transport_case(case))
    results = {}
    store_result(results, case, out)
    name, E0 = case["name"], case["E0_keV"]
    if route == "checkpoint":
        store.save("split", tmp_path, results)
        loaded = store.load("split", tmp_path)
    else:
        store.save_part("split", tmp_path, name, results[name])
        loaded = store.load_parts("split", tmp_path)
    record, saved = loaded[name][E0], results[name][E0]
    assert record["cone_split"] == saved["cone_split"]
    assert record["cone_split"]["copies"] > 0
    assert record["case"]["cone_split"] == POLICY.to_dict()
    for key in ("spec", "brem_wide"):
        np.testing.assert_array_equal(record[key], saved[key], err_msg=key)


def _line_adapter(edges, flushes):
    """A CXR adapter whose rows each emit one Lorentzian on a host Fourier queue.

    Row energy, width and weight come from ``E_keV``, ``E_start_keV`` and
    ``L_ang``; the call flushes its queue and returns the per-electron sum, the
    host route's contract. ``flushes`` counts reductions.
    """
    from types import SimpleNamespace

    from pyrite._backend import _to_cpu
    from pyrite._physics_contract import BUILTIN_DESCRIPTORS
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter, EmissionOutput
    from pyrite.montecarlo.spectrum.cxr import _bin_queue
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import resolve_host_bin_reduction

    descriptor = BUILTIN_DESCRIPTORS.get("emission.cxr", "cxr")

    class Counted(_bin_queue.HostBinLineQueues):
        def _reduce(self, E_r, a_width, w):
            flushes.append(E_r.size)
            return super()._reduce(E_r, a_width, w)

    def score(batch):
        rows = batch.segments
        n = int(rows["Ne"] if batch.electron_limit is None else batch.electron_limit)
        st = SimpleNamespace(
            bin_edges=edges,
            Ne=n,
            request=SimpleNamespace(components=False, coherent=False, _stokes=None),
        )
        target = np.zeros(edges.size - 1)
        queues = _bin_queue._host_queues(st, Counted(*resolve_host_bin_reduction(edges)))
        # Host queue: the fold may hand device-resident rows on an accelerator (#1920).
        w = np.asarray(_to_cpu(rows["L_ang"]), dtype=np.float64)
        energy = 1000.0 * np.asarray(_to_cpu(rows["E_keV"]), dtype=np.float64)
        start = np.asarray(_to_cpu(rows["E_start_keV"]), dtype=np.float64)
        queues.add([(w, target)], energy, start, slice(None))
        queues.flush()
        return EmissionOutput("spec", target / n)

    return EmissionAdapter(descriptor, score)


def _split_lines(rng, n_prim=6, n_copy=40):
    """Primaries and power-of-two weighted copies with one line per row."""

    def rows(n_el, per):
        ids = np.repeat(np.arange(n_el), per)
        return {
            "elec_id": ids,
            "L_ang": rng.uniform(0.5, 2.0, ids.size),
            "E_keV": rng.uniform(5.2, 5.8, ids.size),
            "E_start_keV": rng.uniform(0.2, 3.0, ids.size),
            "Ne": n_el,
        }

    copies = rows(n_copy, 3)
    record = {
        "copies": copies,
        "weight": 2.0 ** -rng.integers(0, 6, n_copy).astype(np.float64),
        "parent": rng.integers(0, n_prim, n_copy),
        "electron_start": 0,
    }
    return {**rows(n_prim, 4), "cone_split": record}


@pytest.mark.skipif(
    IS_FLOAT32,
    reason=(
        "fp64 claim: the fold casts the synthetic ~5.5 keV line energies to float32 REAL "
        "(~3e-4 eV), shifting 0.5 eV-bin masses by ~1e-3 against the host shared flush (#1920)"
    ),
)
@pytest.mark.parametrize("primary", [None, 0, 5])
def test_shared_strata_lines_match_the_stratum_fold(primary):
    """#1571 prototype: primaries and strata share one host Fourier flush.

    Each copy line enters once at ``W`` and each primary line at one, so the
    shared reduction equals the per-stratum fold up to the Fourier grouping
    residual, for the retained population and for individual streamed blocks
    whose parent IDs have a nonzero global offset.
    """
    from pyrite.montecarlo.runner.electron_blocks import iter_sized_electron_blocks
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch

    edges = 4000.0 + 0.5 * np.arange(8001)
    segments = _split_lines(np.random.default_rng(1571))
    record = segments["cone_split"]
    start = 23
    segments["elec_id"] += start
    segments["Ne"] += start
    record["electron_start"] = start
    members = np.ones(record["parent"].size, dtype=bool)
    if primary is not None:
        segments = list(iter_sized_electron_blocks(segments, lambda: 4))[primary]
        np.testing.assert_array_equal(segments["elec_id"], np.full(4, start + primary))
        members = record["parent"] == primary
    n_strata = np.unique(record["weight"][members]).size
    copies = record["copies"]
    copy_rows = members[copies["elec_id"]]
    flushes = []
    adapter = _line_adapter(edges, flushes)
    batch = EmissionBatch(segments, 0.5 * (edges[1:] + edges[:-1]), {}, None)
    folded = adapter.evaluate(batch, "spec").values
    assert len(flushes) == 1 + n_strata > 1
    flushes.clear()
    case = {"_shared_strata_lines": True}
    shared = adapter.evaluate(EmissionBatch(segments, batch.energy_eV, case, None), "spec").values
    assert flushes == [segments["L_ang"].size + np.count_nonzero(copy_rows)]
    np.testing.assert_allclose(shared, folded, rtol=0.0, atol=1e-9 * np.max(folded))
    # Weight once: one population whose copy rows carry W L (a native per-row
    # weight) and whose normalization counts primaries only, in one flush.
    copy_ids = copies["elec_id"][copy_rows]
    native = {
        "elec_id": np.concatenate([segments["elec_id"], segments["Ne"] + copy_ids]),
        "L_ang": np.concatenate(
            [segments["L_ang"], record["weight"][copy_ids] * copies["L_ang"][copy_rows]]
        ),
        **{
            k: np.concatenate([segments[k], copies[k][copy_rows]]) for k in ("E_keV", "E_start_keV")
        },
        "Ne": segments["Ne"] + copies["Ne"],
    }
    batch = EmissionBatch(native, batch.energy_eV, {}, None, electron_limit=segments["Ne"])
    reference = adapter.evaluate(batch, "spec").values
    np.testing.assert_allclose(shared, reference, rtol=0.0, atol=1e-9 * np.max(reference))
