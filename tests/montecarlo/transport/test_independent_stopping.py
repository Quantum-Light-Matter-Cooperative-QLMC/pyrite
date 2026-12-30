"""Independent prefix counts, guards, and fixed-count equivalence (#366).

Validation: adaptive-sample-size-stopping
"""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from pyrite._precision import Precision
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import stream_sizing
from pyrite.montecarlo.runner.adaptive import (
    StoppingMonitor,
    run_case_adaptive,
    run_stopping_rule,
    without_wall_clock,
)
from pyrite.montecarlo.runner.block_transport import transport_monitored_blocks
from pyrite.montecarlo.runner.independent import IndependentStoppingMonitor
from pyrite.montecarlo.runner.stream_sizing import AdaptiveChunkPlan, MemoryBlockSizer
from tests.montecarlo.runner.test_adaptive_stopping import _RULE_ONLY, _assert_identical, _case

_TARGET = "brem_target_rse must be a positive finite number"
_ORDERED = "need 2 <= brem_min_histories <= brem_max_histories"


def _policy(**kw):
    return Precision(
        **dict(
            target_rse=0.1,
            min_histories=40,
            max_histories=200,
            observables=("cxr", "brem"),
            brem_target_rse=0.2,
            brem_min_histories=40,
            brem_max_histories=200,
            **_RULE_ONLY,
        )
        | kw
    )


@pytest.mark.parametrize(
    "core,backend", [("per-electron", "cpu"), ("cuda", "cuda"), ("cuda", "rocm")]
)
@pytest.mark.parametrize(
    "changes, expected",
    [
        ({}, 267),  # brem can freeze before the line population stops
        ({"brem_max_histories": 225}, 225),
        ({"min_effective_histories": 290}, 294),
        ({"pilot_histories": 300}, None),
    ],
)
def test_retained_first_chunk_uses_only_possible_decisions(
    monkeypatch, core, backend, changes, expected
):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name=backend))
    monkeypatch.setattr(stream_sizing, "REAL", np.float64 if backend == "cpu" else np.float32)
    defaults = dict(
        min_histories=100,
        max_histories=20_000,
        brem_min_histories=200,
        brem_max_histories=1500,
        stability_checks=3,
    )
    settings = _policy(**(defaults | changes))
    case = dict(composition=[("C", 0.11)], bremsstrahlung_model="bremslib")
    plan = AdaptiveChunkPlan.for_case(core, case, settings, block_limit=None, retained=True)
    limit = settings.max_histories
    full = plan.next_stop(0, settings.min_histories, limit)
    stop = plan.device_stop(0, full, None)
    assert stop == (min(plan.floor, limit) if expected is None else expected)
    plan.observe(0, stop, {})
    # Neither later blocks nor a fresh pass over a realized energy range
    # should reuse the speculative first limit.
    assert plan.next_stop(stop, stop + 1, limit) == min(stop + plan.floor, limit)
    assert plan.next_stop(0, settings.min_histories, limit) == min(plan.floor, limit)


@pytest.mark.parametrize(
    "core,backend", [("per-electron", "cpu"), ("cuda", "cuda"), ("cuda", "rocm")]
)
@pytest.mark.parametrize("converges", [True, False])
def test_first_block_avoids_replay_without_changing_the_shared_stop(
    monkeypatch, core, backend, converges
):
    monkeypatch.setattr(stream_sizing, "BACKEND", SimpleNamespace(name=backend))
    monkeypatch.setattr(stream_sizing, "REAL", np.float64 if backend == "cpu" else np.float32)
    observable = "cxr" if core == "per-electron" else "brem"
    settings = Precision(
        target_rse=0.1, min_histories=100, max_histories=512, observables=(observable,)
    )
    values = np.full(settings.max_histories, float(converges))

    def run(plan):
        spans = []

        def simulate(start, stop):
            spans.append((start, stop))
            n = stop - start
            return {
                "Ne": n,
                "electron_id": np.arange(n),
                "initial_r_ang": np.zeros((n, 3)),
                "initial_E_keV": np.ones(n),
                "vacuum_elec_id": np.empty(0, dtype=int),
            }

        monitor = StoppingMonitor(settings, lambda a, b, _: {observable: values[a:b]})
        result = transport_monitored_blocks(
            simulate, plan, monitor, settings.max_histories, seed=366, bunch={}
        )
        np.testing.assert_array_equal(result["electron_id"], np.arange(result["Ne"]))
        return spans, without_wall_clock(monitor.record())

    old, reference = run(AdaptiveChunkPlan.for_core(core))
    case = dict(composition=[("C", 0.11)], bremsstrahlung_model="bremslib")
    new, record = run(
        AdaptiveChunkPlan.for_case(core, case, settings, block_limit=None, retained=True)
    )
    assert record == reference
    assert old == ([(0, 512), (0, 134)] if converges else [(0, 512)])
    retry = (0, 512) if core == "cuda" else (134, 512)
    assert new == ([(0, 134)] if converges else [(0, 134), retry])


@pytest.mark.parametrize("dense,converges", [(False, False), (True, False), (True, True)])
def test_gpu_restart_preserves_the_full_line_reduction_on_a_miss(dense, converges):
    settings = _policy(min_histories=100, max_histories=500, target_rse=0.001)
    rows = 800 if dense else 1

    def run(shorten):
        launches = []

        def simulate(start, stop):
            launches.append((start, stop))
            n = stop - start
            return dict(
                Ne=n,
                electron_id=np.repeat(np.arange(n), rows),
                initial_r_ang=np.zeros((n, 3)),
                initial_E_keV=np.ones(n),
                vacuum_elec_id=np.empty(0, dtype=int),
            )

        def measure(start, stop, _):
            # Deliberately sensitive to regrouping, like a history that
            # straddles two different reduction units on the next launch.
            lines = np.ones(stop - start) if converges else np.arange(stop - start) % 47
            return dict(cxr=lines, brem=np.ones(stop - start))

        plan = AdaptiveChunkPlan(300)
        if shorten:
            plan.device_first = 40
            plan.after_brem = 160
        monitor = IndependentStoppingMonitor(settings, measure)
        result = transport_monitored_blocks(simulate, plan, monitor, 500, seed=11, bunch={})
        np.testing.assert_array_equal(
            result["electron_id"], np.repeat(np.arange(result["Ne"]), rows)
        )
        return launches, without_wall_clock(monitor.record())

    original, baseline = run(False)
    launches, record = run(True)
    assert record == baseline
    assert launches[0] == (0, 40)
    assert ((40, 160) in launches) == dense
    if converges:
        assert (40, 340) not in launches
    else:
        assert launches[1 + int(dense) :] == original[2:]


@pytest.mark.parametrize("tiles", [[], [False], [True, True], [True]])
@pytest.mark.parametrize("freezes", [True, False])
def test_fp64_prefix_measurement_commits_only_a_verified_freeze(monkeypatch, tiles, freezes):
    from contextlib import nullcontext

    from pyrite.montecarlo.runner import block_transport
    from pyrite.montecarlo.spectrum import _brem_fp64_fused as fused

    monkeypatch.setattr(fused, "observe_band_prefix", lambda _: nullcontext(tiles))
    monkeypatch.setattr(fused, "_ROW_TILE", 1024)
    monkeypatch.setattr(block_transport, "_primary_prefix", lambda block, n, **kw: dict(Ne=n))
    monkeypatch.setattr(
        block_transport, "BACKEND", SimpleNamespace(name="cpu", is_array=lambda a: True)
    )
    settings = _policy(min_histories=60, max_histories=4096, brem_max_histories=3000)

    def run(first):
        starts, measurements = [], []

        def simulate(start, stop):
            if start == 0:
                starts.append(stop)
            n = stop - start
            return dict(
                Ne=n,
                electron_id=np.arange(n),
                initial_r_ang=np.zeros((n, 3)),
                initial_E_keV=np.ones(n),
                vacuum_elec_id=np.empty(0, dtype=int),
            )

        def measure(start, stop, block):
            assert block["Ne"] == stop - start
            if start == 0:
                measurements.append(stop)
            return dict(cxr=np.ones(stop - start), brem=np.full(stop - start, float(freezes)))

        plan = AdaptiveChunkPlan.for_core("cuda")
        plan.probe_freeze = first
        monitor = IndependentStoppingMonitor(settings, measure)
        result = transport_monitored_blocks(
            simulate,
            plan,
            monitor,
            settings.max_histories,
            seed=11,
            bunch={},
            deferred_photons=True,
        )
        np.testing.assert_array_equal(result["electron_id"], np.arange(result["Ne"]))
        assert plan.probe_freeze is None
        return starts, measurements, without_wall_clock(monitor.record())

    full, baseline, expected = run(None)
    launched, measured, actual = run(40)
    assert actual == expected
    assert launched == full
    assert baseline == [4096, 4096]
    assert measured[:2] == [1024, 1024]  # CXR and the independent continuum
    assert measured[2:] == ([] if freezes and tiles == [True] else baseline)


def test_brem_freezes_and_line_is_rechecked_until_brem_finishes():
    settings = _policy(brem_min_histories=60)
    measured = []

    def measure(start, stop, _):
        measured.append(start)
        return {"cxr": np.ones(stop - start), "brem": np.ones(stop - start)}

    record = run_stopping_rule(settings, measure)
    assert record["realized_electrons"] == record["realized_electrons_brem"] == 60
    assert record["stop_reason"] == "converged"
    assert record["statistics"]["cxr"]["n_electrons"] == 60
    # One call per population per chunk, no full-population reductions.
    assert measured[::2] == measured[1::2]
    assert measured[::2] == sorted(set(measured))


def test_frozen_brem_does_not_observe_later_blocks_and_resets_on_retry():
    settings = _policy(min_histories=80, brem_min_histories=40)
    cxr_calls, brem_calls = [], []

    def measure(calls, name):
        def block(start, stop, _):
            calls.append(start)
            return {name: np.ones(stop - start)}

        return block

    monitor = IndependentStoppingMonitor(
        settings, measure(cxr_calls, "cxr"), measure(brem_calls, "brem")
    )
    for _ in range(2):
        for start in range(0, 80, 20):
            monitor.on_block(start, start + 20, None)
            done = monitor.should_stop(start + 20)
        assert done
        record = monitor.record()
        assert record["realized_electrons_brem"] == 40
        assert record["statistics"]["brem"]["n_electrons"] == 40
        assert record["statistics"]["cxr"]["n_electrons"] == 80
    assert brem_calls == [0, 20, 0, 20]
    assert cxr_calls == [0, 20, 40, 60] * 2


def test_brem_maximum_records_its_own_failure_while_line_continues():
    settings = _policy(min_histories=80, brem_min_histories=20, brem_max_histories=40)
    record = run_stopping_rule(
        settings,
        lambda a, b, _: {
            "cxr": np.ones(b - a),
            "brem": np.zeros(b - a),
        },
    )
    assert record["statistics_limited"]
    assert record["realized_electrons"] == 80
    assert record["realized_electrons_brem"] == 40
    assert record["statistics"]["cxr"]["stop_reason"] == "converged"
    assert record["statistics"]["brem"]["stop_reason"] == "max_electrons"


def test_cxr_early_convergence_is_not_frozen_while_waiting_for_brem():
    settings = _policy(brem_min_histories=60)
    values = np.ones(200)
    values[40] = 1000
    record = run_stopping_rule(
        settings,
        lambda a, b, _: {
            "cxr": values[a:b],
            "brem": np.ones(b - a),
        },
    )
    assert record["realized_electrons"] == 200
    assert record["realized_electrons_brem"] == 60
    assert not record["statistics"]["cxr"]["converged"]
    assert record["statistics"]["cxr"]["stop_reason"] == "max_electrons"


def test_independent_pilot_is_clipped_to_brem_bounds():
    settings = _policy(pilot_histories=80, brem_min_histories=20, brem_max_histories=60)
    record = run_stopping_rule(
        settings,
        lambda a, b, _: {
            "cxr": np.ones(b - a),
            "brem": np.ones(b - a),
        },
    )
    assert record["realized_electrons"] == 80
    assert record["realized_electrons_brem"] == 60
    assert record["statistics"]["cxr"]["pilot"]["n_electrons"] == 80
    assert settings.brem_policy().pilot_histories == 60
    # The cap always checks directly, so no pilot projection is needed there.
    assert record["statistics"]["brem"]["pilot"] is None


@pytest.mark.slow
def test_light_case_brem_converges_first_with_equal_minima():
    from pyrite.montecarlo.runner.adaptive import run_case_adaptive

    settings = _policy(target_rse=0.035, brem_target_rse=0.1)
    _, record = run_case_adaptive(_case(), settings, transport_core="per-electron")
    assert record["stop_reason"] == "converged"
    assert record["realized_electrons_brem"] < record["realized_electrons"]
    for name, target in (("cxr", 0.035), ("brem", 0.1)):
        assert record["statistics"][name]["relative_se"] <= target


@pytest.mark.parametrize(
    "kw,message",
    [
        ({"brem_target_rse": True}, _TARGET),
        ({"brem_target_rse": float("nan")}, _TARGET),
        ({"brem_target_rse": 0}, _TARGET),
        ({"brem_max_histories": 220}, "brem_max_histories must not exceed max_histories"),
        ({"brem_min_histories": True}, "brem_min_histories must be a positive integer"),
        ({"brem_min_histories": 80, "brem_max_histories": 60}, _ORDERED),
        ({"brem_max_histories": 1}, _ORDERED),
        # brem keys need the cxr observable (#1398)
        ({"observables": ("brem",)}, "need the cxr observable"),
    ],
)
def test_invalid_independent_policies(kw, message):
    with pytest.raises(ValueError, match=message):
        _policy(**kw)


@pytest.mark.parametrize("spread", [None, 0.001])
@pytest.mark.parametrize("core", ["per-electron", pytest.param("cuda", marks=pytest.mark.slow)])
@pytest.mark.slow
def test_realized_pair_matches_fixed_transport_and_spectra(spread, core):
    if core == "cuda":
        from pyrite.montecarlo.transport.batching import _cuda_transport_available

        if not _cuda_transport_available():
            pytest.skip("no CUDA transport backend")
    # Different cutoffs expose accidental brem transport beyond the prefix.
    case = {
        **_case(energy_spread_frac=spread, bunch_length_fs=5.0),
        # Seed 8 puts the maximum initial energy at electron 106, outside
        # the realized 80-electron population (a replay before #1461).
        "seed": 8 if spread is not None else 1,
        "E_cut_lines_keV": 29.0,
        "E_cut_brem_keV": 1.0,
    }
    settings = _policy(
        target_rse=1.0,
        min_histories=80,
        max_histories=120,
        brem_target_rse=1.0,
        brem_min_histories=40,
        brem_max_histories=120,  # the former implicit default: the shared maximum
        batch_means_band_eV=(1000.0, 10000.0),
    )
    requested = {
        **case,
        "Ne": settings.max_histories,
        "Ne_brem": settings.max_histories,
        "adaptive_precision": settings.to_dict(),
    }
    transport = runner._transport_case(requested, transport_core=core)
    output = runner._spectrum_case(requested, transport)
    record = output["adaptive_sampling"]
    n, nb = record["realized_electrons"], record["realized_electrons_brem"]
    assert nb < n
    assert record["stop_reason"] == "converged"
    # The tables span the beam's clamped-spread bound, so the realized prefix
    # needs no table-range replay even when its own maximum falls short (#1461).
    assert record["replayed_transport"] is False
    for name, count in (("cxr", n), ("brem", nb)):
        status = record["statistics"][name]
        assert status["n_electrons"] == count
        assert status["relative_se"] <= status["target_rse"]
    fixed = {**case, "Ne": n, "Ne_brem": nb}
    reference_transport = runner._transport_case(fixed, transport_core=core)
    reference = runner._spectrum_case(fixed, reference_transport)
    for key, value in reference_transport["segs"].items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(transport["segs"][key], value, err_msg=key)
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid"):
        np.testing.assert_array_equal(output[key], reference[key], err_msg=key)
    batches = record["batch_means"]
    assert batches["n_batches_brem"] == min(20, nb)
    for key, axis in (("spec", "E_grid"), ("brem_wide", "E_grid_brem")):
        energies = np.asarray(output[axis])
        mask = (energies >= 1000) & (energies <= 10000)
        # Batch and whole-population reductions associate sums differently;
        # CUDA reductions use float32, including brem arrays widened on return.
        # The windowed node reduction's analytic far tail (#1191) carries that
        # rounding at the peak's scale into low tail bins.
        reduction_dtype = np.float32 if core == "cuda" else output[key].dtype
        tolerance = max(1e-12, 8 * np.finfo(reduction_dtype).eps)
        expected = output[key][mask]
        np.testing.assert_allclose(
            batches[key]["mean"], expected, rtol=tolerance, atol=tolerance * np.abs(expected).max()
        )


def _explicit(**kw):
    return dict(target_rse=0.1, min_histories=40, max_histories=200, **kw)


def test_cxr_only_policy_keeps_its_serialization_and_ignores_brem():
    """Brem never gates the shared stop (#1398): CXR alone decides, brem is not monitored."""
    shared = Precision(**_explicit(), **_RULE_ONLY)
    payload = shared.to_dict()
    assert not any(key.startswith("brem_") for key in payload)
    assert payload["observables"] == ("line",)
    assert Precision.from_dict(payload) == shared
    values = np.random.default_rng(366).lognormal(0, 0.5, 200)
    calls = []

    def measure(a, b, _):
        calls.append(a)
        return {"cxr": values[a:b], "brem": np.random.default_rng(a).pareto(1.1, b - a)}

    record = run_stopping_rule(shared, measure)
    assert record["observables"] == ["cxr"]
    assert set(record["statistics"]) == {"cxr"}
    # The CXR stop is the one CXR alone gives, whatever brem would have done.
    alone = run_stopping_rule(shared, lambda a, b, _: {"cxr": values[a:b]})
    assert record["realized_electrons"] == alone["realized_electrons"]
    assert record["stop_reason"] == alone["stop_reason"]
    assert record["sampling_model"] == "decision-points-v4"


@pytest.mark.parametrize("chunk", [7, 50])
def test_independent_record_does_not_depend_on_the_transport_chunk(chunk):
    """A brem freeze inside a chunk truncates and replays; the record is unchanged."""
    settings = _policy(brem_min_histories=60)
    values = np.random.default_rng(3).lognormal(0, 0.3, 200)

    def measure(a, b, _):
        return {"cxr": values[a:b], "brem": values[a:b]}

    whole = run_stopping_rule(settings, measure)
    chunked = run_stopping_rule(settings, measure, chunk=chunk)
    assert whole["realized_electrons_brem"] is not None
    assert without_wall_clock(chunked) == without_wall_clock(whole)


@pytest.mark.parametrize("recheck", [False, True], ids=["stopping", "range-replay"])
@pytest.mark.parametrize(
    ("brem_stop", "brem_max", "block_size", "first_stop", "replayed"),
    [
        (40, 40, None, 40, False),
        (40, 120, 40, 40, False),
        (40, 120, None, 64, True),
        (120, 120, None, 64, False),
        (40, 40, "memory", 40, False),
        (200, 200, None, 64, False),
    ],
)
def test_cap_bounds_live_brem_transport(
    brem_stop, brem_max, block_size, first_stop, replayed, recheck
):
    settings = _policy(
        target_rse=1e-6,
        brem_min_histories=brem_stop,
        brem_max_histories=brem_max,
    )
    values = np.random.default_rng(366).lognormal(0, 0.5, settings.max_histories)

    def run(cap):
        transported, measured, kept = [], [], []

        def simulate(start, stop):
            transported.append((start, stop))
            return {"Ne": stop - start, "electron_id": np.arange(stop - start)}

        def measure_line(start, stop, _):
            return {"cxr": values[start:stop]}

        def measure_brem(start, stop, _):
            measured.append((start, stop))
            return {"brem": np.ones(stop - start)}

        sizer = MemoryBlockSizer(1, None) if block_size == "memory" else block_size
        plan = AdaptiveChunkPlan(64, block_limit=sizer)
        monitor = IndependentStoppingMonitor(settings, measure_line, measure_brem)
        if recheck:
            # Enter the next pass with a brem count carried from the old table range.
            monitor.on_block(0, brem_stop, {})
            monitor.should_stop(brem_stop)
            assert monitor.brem_count == brem_stop
            measured.clear()
        transport_monitored_blocks(
            simulate,
            plan,
            monitor,
            settings.max_histories,
            seed=366,
            bunch={},
            consume=lambda block: kept.extend(block["electron_id"]),
            cap_brem_prefix=cap,
            recheck=recheck,
        )
        if cap and isinstance(sizer, MemoryBlockSizer):
            assert sizer.spans == transported
        assert kept == list(range(settings.max_histories))
        return without_wall_clock(monitor.record()), transported, measured

    reference, _, _ = run(False)
    candidate, transported, measured = run(True)
    assert candidate == reference
    assert candidate["realized_electrons_brem"] == brem_stop
    assert transported[0] == (0, first_stop)
    assert all(stop <= brem_max for _, stop in measured)
    assert (len(transported) > len({start for start, _ in transported})) == replayed
    if brem_stop < settings.max_histories:
        assert any(start == brem_stop for start, _ in transported)


def test_independent_brem_stop_with_explicit_keys_round_trips():
    independent = _policy()
    assert Precision.from_dict(independent.to_dict()) == independent
    payload = independent.to_dict()
    assert payload["observables"] == ("line", "brem")
    assert (payload["brem_target_rse"], payload["brem_min_electrons"]) == (0.2, 40)
    assert payload["brem_max_electrons"] == 200
    # Equal bounds and targets recover the joint rule.
    values = np.random.default_rng(366).lognormal(0, 0.5, 200)

    def measure(a, b, _):
        return {"cxr": values[a:b], "brem": values[a:b]}

    equal = run_stopping_rule(replace(independent, brem_target_rse=independent.target_rse), measure)
    assert equal["realized_electrons"] == equal["realized_electrons_brem"]
    assert equal["sampling_model"] == "decision-points-v5"


@pytest.mark.parametrize(
    "kw, missing",
    [
        ({"observables": ("cxr", "brem")}, "brem_target_rse and brem_max_histories"),
        ({"brem_target_rse": 0.2}, "brem_max_histories"),
        ({"brem_max_histories": 100}, "brem_target_rse"),
        ({"brem_min_histories": 60}, "brem_target_rse and brem_max_histories"),
    ],
)
def test_incomplete_brem_request_requires_explicit_fields(kw, missing):
    with pytest.raises(ValueError, match=f"brem stopping requires {missing}"):
        Precision(**_explicit(), **_RULE_ONLY, **kw)


def test_explicit_required_keys_keep_the_mirrored_minimum_default(recwarn):
    """With target and maximum given, an omitted minimum defaults like min_histories."""
    kw = dict(target_rse=0.001, min_histories=3000, max_histories=60_000, **_RULE_ONLY)
    policy = Precision(**kw, brem_target_rse=0.01, brem_max_histories=60_000)
    assert policy.brem_min_histories == 100
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_brem_only_observable_keeps_the_shared_rule_on_brem():
    brem_only = Precision(**_explicit(), observables=("brem",))
    assert brem_only.brem_target_rse is None
    assert "brem_target_rse" not in brem_only.to_dict()
    assert brem_only.to_dict()["observables"] == ("brem",)


@pytest.mark.parametrize("observable", ["brem", "cxr"])
def test_prefix_cap_preserves_single_observable_spectra(monkeypatch, observable):
    case = dict(_case())
    if observable == "brem":
        case["cxr_source"] = "none"
    settings = Precision(
        target_rse=1.0, min_histories=4, max_histories=8, observables=(observable,), **_RULE_ONLY
    )
    monkeypatch.delenv("PYRITE_EXPERIMENT_BREM_PREFIX_CAP", raising=False)
    reference, reference_record = run_case_adaptive(case, settings, transport_core="per-electron")
    monkeypatch.setenv("PYRITE_EXPERIMENT_BREM_PREFIX_CAP", "1")
    candidate, candidate_record = run_case_adaptive(case, settings, transport_core="per-electron")

    assert without_wall_clock(candidate_record) == without_wall_clock(reference_record)
    _assert_identical(candidate, reference)


def test_brem_cannot_exceed_the_cxr_maximum():
    with pytest.raises(ValueError, match="must not exceed max_histories"):
        _policy(brem_max_histories=201)


@pytest.mark.parametrize(
    ("first_signal", "cap", "prefix", "limited"),
    [(0, 160, 40, False), (40, 160, 60, False), (40, 44, 44, True)],
)
def test_characteristic_joins_brem_prefix(first_signal, cap, prefix, limited):
    # For n >= 40, with 40 zeros and n-40 ones, RSE² = 40/((n-40)(n-1)).
    # The 0.2 target first passes at decision point 60 (previous point: 54).
    settings = _policy(
        min_histories=80,
        brem_max_histories=cap,
        observables=("cxr", "brem", "characteristic"),
    )
    stored = settings.to_dict()
    assert Precision.from_dict(stored) == settings

    def measure(start, stop, _):
        return {
            "cxr": np.ones(stop - start),
            "brem": np.ones(stop - start),
            "characteristic": (np.arange(start, stop) >= first_signal).astype(float),
        }

    record = run_stopping_rule(settings, measure, chunk=23)
    assert record["realized_electrons"] == 80
    assert record["realized_electrons_brem"] == prefix
    assert record["statistics_limited"] is limited
    stats = record["statistics"]["characteristic"]
    assert stats["n_electrons"] == prefix
    assert stats["passes"]["relative_se"] is not limited


def test_characteristic_can_gate_shared_stop():
    settings = Precision(0.2, 40, 80, observables=("cxr", "characteristic"), **_RULE_ONLY)

    def measure(start, stop, _):
        return {"cxr": np.ones(stop - start), "characteristic": np.zeros(stop - start)}

    record = run_stopping_rule(settings, measure)
    assert record["realized_electrons"] == record["realized_electrons_brem"] == 80
    assert record["statistics_limited"]
    assert not record["statistics"]["characteristic"]["passes"]["relative_se"]


def test_characteristic_vov_can_veto_passing_rse():
    settings = _policy(
        observables=("cxr", "brem", "characteristic"),
        brem_max_histories=40,
        max_variance_of_variance=0.01,
    )

    def measure(start, stop, _):
        return {
            "cxr": np.ones(stop - start),
            "brem": np.ones(stop - start),
            "characteristic": 1.0 + (np.arange(start, stop) == 0) * 2.0,
        }

    record = run_stopping_rule(settings, measure)
    assert record["statistics_limited"]
    assert record["statistics"]["characteristic"]["passes"]["relative_se"]
    assert not record["statistics"]["characteristic"]["passes"]["variance_sampling"]
