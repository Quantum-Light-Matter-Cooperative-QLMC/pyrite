"""Live streamed scoring of adaptive cases (#1280).

The monitored adaptive pass scores its kept chunks when the grid is explicit
(one transport, #1397); a policy grid keeps the #1280 measure-only route
(monitored pass, grid pass, fixed pass) unless the realized-pair memo predicts
a cached grid (#1461), when the monitored pass scores on it. For one seed the result must equal
the retained adaptive route and the #1280 measure-only route: the same
realized counts and sampling record, and spectra within streamed-vs-joined
summation order.

Validation: adaptive-sample-size-stopping
"""

import numpy as np
import pytest

from pyrite._precision import Precision
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import block_transport, streamed_adaptive
from pyrite.montecarlo.runner.adaptive import without_wall_clock
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed, streaming_refusal
from pyrite.montecarlo.transport.beam_entry import upper_beam_energy_keV
from tests.helpers.runner import replay_thickness_ang
from tests.montecarlo.runner.test_adaptive_stopping import _RULE_ONLY, _case

SPECTRA = ("spec", "spec_characteristic", "brem_wide", "brem")


def _requested(spread=None, *, brem=True, **policy):
    case = {
        # Fixed families: streaming, not measured selection, is under test (#1301).
        **_case(
            n_families=2,
            energy_bins=None,
            energy_spread_frac=spread,
            thickness_ang=replay_thickness_ang(1e4, interpreted=1000.0),
        ),
        # Seed 8 puts the maximum initial energy past the realized population;
        # tables span the beam's clamped-spread bound, so no replay (#1461).
        "seed": 8 if spread is not None else 1,
        "E_cut_lines_keV": 29.0,
        "E_cut_brem_keV": 1.0,
    }
    # ``brem=False``: CXR-only shared stop; brem is scored on every history (#1398).
    brem_keys = (
        dict(brem_target_rse=1.0, brem_min_histories=40, brem_max_histories=120) if brem else {}
    )
    settings = Precision(
        **_RULE_ONLY,
        target_rse=1.0,
        min_histories=80,
        max_histories=120,
        observables=("cxr", "brem") if brem else ("cxr",),
        **brem_keys,
        **policy,
    )
    return {
        **case,
        "Ne": settings.max_histories,
        "Ne_brem": settings.max_histories,
        "adaptive_precision": settings.to_dict(),
    }


def _retained(case):
    transport = runner._transport_case(case, transport_core="per-electron")
    return runner._spectrum_case(case, transport)


@pytest.mark.slow
@pytest.mark.parametrize("brem", [True, False], ids=["independent-brem", "cxr-only"])
@pytest.mark.parametrize("spread", [None, 0.001])
def test_streamed_adaptive_matches_retained(monkeypatch, spread, brem):
    case = _requested(spread, brem=brem)
    reference = _retained(case)
    monkeypatch.setenv("PYRITE_EXPERIMENT_BREM_PREFIX_CAP", "1")

    def no_join(*args, **kwargs):
        raise AssertionError("streamed adaptive joined kept blocks")

    monkeypatch.setattr(block_transport, "merge_electron_blocks", no_join)
    streamed = run_case_streamed(case, 13, transport_core="per-electron")

    record, expected = streamed["adaptive_sampling"], reference["adaptive_sampling"]
    if brem:
        assert record["realized_electrons_brem"] < record["realized_electrons"]
    else:
        assert set(record["statistics"]) == {"cxr", "characteristic"}
    assert record["replayed_transport"] is False  # the beam bound fixes the tables (#1461)
    assert without_wall_clock(record) == without_wall_clock(expected)
    np.testing.assert_array_equal(streamed["E_grid"], reference["E_grid"])
    np.testing.assert_array_equal(streamed["E_grid_brem"], reference["E_grid_brem"])
    for key in SPECTRA:
        scale = np.abs(reference[key]).max()
        np.testing.assert_allclose(
            streamed[key], reference[key], rtol=1e-12, atol=1e-14 * scale, err_msg=key
        )
    for key in ("eta", "hit_frac", "n_segments"):
        assert streamed[key] == reference[key], key


@pytest.mark.parametrize(
    ("extra", "policy", "match"),
    [
        ({}, {"batch_means_band_eV": (1000.0, 10000.0)}, "batch means"),
    ],
)
def test_population_wide_adaptive_outputs_are_refused(monkeypatch, extra, policy, match):
    """Batch means keep the retained route; automatic selection streams (#1281)."""
    case = {**_requested(**policy), **extra}
    assert streaming_refusal(case, live=True) is not None

    def no_transport(*args, **kwargs):
        raise AssertionError("transport ran")

    monkeypatch.setattr(runner, "_transport_case", no_transport)
    with pytest.raises(ValueError, match=match):
        run_case_streamed(case, 10)


@pytest.mark.parametrize("brem", [True, False], ids=["independent-brem", "cxr-only"])
def test_plain_adaptive_case_is_live_streamable(brem):
    case = _requested(brem=brem)
    # The default sinc-oversampled line grid streams since #1280.
    assert case["line_grid_policy"]["resolution"]["policy"] == "sinc-oversampled"
    assert streaming_refusal(case, live=True) is None


def _no_headroom(monkeypatch):
    """No headroom for adaptive kept rows only; transport batches still fit."""
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import host_admission
    from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError

    def refuse(required, phase):
        if required > 0:
            raise HostMemoryResourceError(phase, required, 0)

    fake = SimpleNamespace(host_headroom_bytes=lambda: 0, admit_host_allocation=refuse)
    monkeypatch.setattr(host_admission, "host_memory", fake)


@pytest.mark.slow
def test_run_case_switches_to_streamed_when_retained_rows_exceed_headroom(monkeypatch):
    """Scans (``run_case``/``run_cases``) stream adaptive cases that would not fit (#1280)."""
    case = _requested()
    reference = _retained(case)
    _no_headroom(monkeypatch)
    with pytest.warns(RuntimeWarning, match="streamed adaptive"):
        out = runner.run_case(case, transport_core="per-electron")
    assert out["_adaptive_route"]["route"] == "streamed"
    assert without_wall_clock(out["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    for key in SPECTRA:
        scale = np.abs(reference[key]).max()
        np.testing.assert_allclose(
            out[key], reference[key], rtol=1e-12, atol=1e-14 * scale, err_msg=key
        )


@pytest.mark.parametrize("policy_grid", [False, True], ids=["single", "measure"])
def test_streamed_route_bounds_the_monitored_transport(monkeypatch, policy_grid):
    """#1417: the adaptive chunk floor must not override the streamed row budget."""
    from dataclasses import replace

    from pyrite.montecarlo.runner import case_driver, host_admission, recovery

    case = _requested(brem=False)
    settings = Precision.from_dict(case["adaptive_precision"])
    case["adaptive_precision"] = replace(settings, min_histories=8, max_histories=8).to_dict()
    case.update(Ne=8, Ne_brem=8)
    if not policy_grid:
        case = _explicit(case)
    _no_headroom(monkeypatch)
    # Every observed history exceeds this byte budget: the route must use one.
    monkeypatch.setattr(host_admission, "STREAMED_BLOCK_BYTES", 1)
    streamed = False
    spans = []
    original_route = recovery._streamed_adaptive
    simulate = case_driver.simulate_trajectories

    def switch(case, route, core):
        nonlocal streamed
        assert route.block_electrons == 1
        streamed = True
        return original_route(case, route, core)

    def bounded(energy, count, *args, **kwargs):
        if streamed:
            spans.append(count)
            assert count <= 1, "streamed route launched oversized retained transport"
        return simulate(energy, count, *args, **kwargs)

    monkeypatch.setattr(recovery, "_streamed_adaptive", switch)
    monkeypatch.setattr(case_driver, "simulate_trajectories", bounded)
    with pytest.warns(RuntimeWarning, match="streamed adaptive"):
        out = runner.run_case(case, transport_core="per-electron", record_timing=True)
    assert out["_t_streamed"] > 0
    assert spans
    assert out["_adaptive_route"]["scoring"] == ("measure" if policy_grid else "single")
    assert out["adaptive_sampling"]["realized_electrons"] == 8
    assert np.all(np.isfinite(out["spec"]))


@pytest.mark.parametrize(
    ("env", "policy"),
    [("off", {}), ("auto", {"batch_means_band_eV": (1000.0, 10000.0)})],
)
def test_route_switch_off_or_refused_keeps_the_admission_refusal(monkeypatch, env, policy):
    from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError

    monkeypatch.setenv("PYRITE_STREAMED_ADAPTIVE", env)
    _no_headroom(monkeypatch)
    with pytest.raises(HostMemoryResourceError):
        runner.run_case(_requested(**policy), transport_core="per-electron")


# --- #1397: scoring in, and grid evidence from, the monitored pass ---------------


def _passes(monkeypatch):
    """Count full-population passes: monitored (adaptive) and fixed streamed."""
    counts = {"monitored": 0, "fixed": 0}
    monitored = block_transport.transport_monitored_blocks
    fixed = block_transport._stream_electron_blocks

    def count_monitored(*args, **kwargs):
        counts["monitored"] += 1
        return monitored(*args, **kwargs)

    def count_fixed(*args, **kwargs):
        counts["fixed"] += 1
        return fixed(*args, **kwargs)

    monkeypatch.setattr(block_transport, "transport_monitored_blocks", count_monitored)
    monkeypatch.setattr(block_transport, "_stream_electron_blocks", count_fixed)
    return counts


def _measure_route(monkeypatch, case, block):
    """The #1280 route (measure-only pass, then the fixed streamed case)."""
    with monkeypatch.context() as patch:
        patch.setattr(streamed_adaptive, "MONITORED_PASS", False)
        return run_case_streamed(case, block, transport_core="per-electron")


def _assert_spectra(streamed, reference, rtol=1e-12):
    for key in SPECTRA:
        scale = np.abs(reference[key]).max()
        np.testing.assert_allclose(
            streamed[key], reference[key], rtol=rtol, atol=1e-14 * scale, err_msg=key
        )
    for key in ("eta", "hit_frac", "n_segments"):
        assert streamed[key] == reference[key], key


def _explicit(case):
    return {key: value for key, value in case.items() if key != "line_grid_policy"}


@pytest.mark.slow
@pytest.mark.parametrize("spread", [None, 0.001])
def test_explicit_grid_scores_in_the_monitored_pass(monkeypatch, spread):
    """A stop inside a chunk and a brem freeze; a spread beam needs no replay (#1461)."""
    case = _explicit(_requested(spread))
    assert streamed_adaptive.adaptive_route(case) == "single"
    reference = _retained(case)
    two_pass = _measure_route(monkeypatch, case, 13)
    counts = _passes(monkeypatch)
    streamed = run_case_streamed(case, 13, transport_core="per-electron")

    replays = 0
    assert counts == {"monitored": 1 + replays, "fixed": 0}
    assert streamed["_adaptive_route"] == {
        "route": "streamed",
        "scoring": "single",
        "transports": 1 + replays,
    }
    assert two_pass["_adaptive_route"]["transports"] == 2 + replays
    record = streamed["adaptive_sampling"]
    assert record["realized_electrons_brem"] < record["realized_electrons"]
    assert record["replayed_transport"] is bool(replays)
    assert without_wall_clock(record) == without_wall_clock(two_pass["adaptive_sampling"])
    assert without_wall_clock(record) == without_wall_clock(reference["adaptive_sampling"])
    np.testing.assert_array_equal(streamed["E_grid"], reference["E_grid"])
    _assert_spectra(streamed, reference)
    _assert_spectra(streamed, two_pass)


def test_explicit_grid_coalesces_kept_chunks_at_the_brem_freeze(monkeypatch):
    """#1397: kept chunks join into blocks of ``block_electrons``; none straddles the freeze."""
    from pyrite.montecarlo.runner import stream_sizing, streamed_scoring

    case = _explicit(_requested())
    reference = _retained(case)
    # Chunks of 8 electrons (to the decision points) instead of one per side.
    monkeypatch.setattr(stream_sizing, "HOST_MIN_CHUNK", 8)
    real_add = streamed_scoring.BlockSpectrumScorer.add
    added = []

    def spy(self, segs):
        ids = np.asarray(segs["elec_id"])
        added.append((int(ids.min()), int(ids.max())))
        return real_add(self, segs)

    monkeypatch.setattr(streamed_scoring.BlockSpectrumScorer, "add", spy)
    chunks = []
    real_merge = block_transport.merge_electron_blocks

    def merge(blocks):
        chunks.append(len(blocks))
        return real_merge(blocks)

    monkeypatch.setattr(block_transport, "merge_electron_blocks", merge)
    streamed = run_case_streamed(case, 10**9, transport_core="per-electron")

    record = streamed["adaptive_sampling"]
    frozen = record["realized_electrons_brem"]
    assert frozen < record["realized_electrons"]
    # One block before the freeze, one after: the whole run buffered at this span.
    assert len(added) == 2 and max(chunks) > 1
    assert added[0][1] < frozen <= added[1][0]
    assert without_wall_clock(record) == without_wall_clock(reference["adaptive_sampling"])
    _assert_spectra(streamed, reference)


def test_provisional_count_is_the_next_power_of_two():
    assert [streamed_adaptive.provisional_count(n) for n in (1, 2, 3, 120, 128, 129)] == [
        1,
        2,
        4,
        128,
        128,
        256,
    ]


class _FakeOOM(RuntimeError):
    pass


def test_a_scoring_oom_rolls_back_and_commits_the_chunk_once(monkeypatch):
    """A failure after the scorer mutated its state rescores host rows once."""
    from pyrite import _backend
    from pyrite.montecarlo.runner import pool, streamed_scoring

    case = _explicit(_requested())
    clean = run_case_streamed(case, 13, transport_core="per-electron")

    real_add = streamed_scoring.BlockSpectrumScorer.add
    failures = []

    def failing_add(self, segs):
        real_add(self, segs)  # commits, then fails: the sink must roll it back
        if not failures:
            failures.append(int(segs["Ne"]))
            raise _FakeOOM("out of memory")

    monkeypatch.setattr(streamed_scoring.BlockSpectrumScorer, "add", failing_add)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, _FakeOOM))
    monkeypatch.setattr(_backend, "is_device_array", lambda value: True)
    monkeypatch.setattr(pool, "_admit_host_segments", lambda: None)
    retried = run_case_streamed(case, 13, transport_core="per-electron")

    assert failures
    for key in (*SPECTRA, "n_segments"):
        np.testing.assert_array_equal(retried[key], clean[key], err_msg=key)


def _automatic(case):
    from tests.montecarlo.runner.test_reflection_selection_spectrum import SELECTION

    return {**case, "reflection_selection": {**SELECTION, "automatic": True}}


@pytest.mark.slow
@pytest.mark.parametrize("histories", [None, 2, 70])
def test_explicit_grid_selection_in_the_monitored_pass(monkeypatch, histories):
    """``None``: the whole population is the prefix (``Ne <= 4096``), selected at
    the stop. ``2``: the prefix completes mid-pass, before the brem freeze;
    ``70``: after it, so the selection reads the frozen ``Ne_brem``."""
    from pyrite.montecarlo.runner import reflection_cutoff

    from .test_streamed_selection import assert_same_selection

    if histories is not None:
        monkeypatch.setattr(reflection_cutoff, "SELECTION_HISTORIES", histories)
    case = _automatic(_explicit(_requested()))
    assert streaming_refusal(case, live=True) is None
    reference = _retained(case)
    two_pass = _measure_route(monkeypatch, case, 13)
    streamed = run_case_streamed(case, 13, transport_core="per-electron")

    assert streamed["_adaptive_route"]["transports"] == 1
    if histories == 70:
        frozen = streamed["adaptive_sampling"]["realized_electrons_brem"]
        assert frozen < histories < streamed["adaptive_sampling"]["realized_electrons"]
        assert streamed["reflection_selection"]["selection_histories"]["continuum"] == frozen
    assert without_wall_clock(streamed["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    assert_same_selection(streamed["reflection_selection"], reference["reflection_selection"])
    assert_same_selection(streamed["reflection_selection"], two_pass["reflection_selection"])
    _assert_spectra(streamed, reference)
    _assert_spectra(streamed, two_pass)


@pytest.mark.slow
@pytest.mark.parametrize("fraction", [1, 2])
def test_row_budget_selection_in_the_monitored_pass(monkeypatch, fraction):
    """#1368 under provisional scoring (#1397). ``1``: the budget is the realized
    rows, first met by the last kept electron, so neither route records a
    prefix. ``2``: half of them, so the prefix ends mid-pass."""
    from pyrite.montecarlo.runner import reflection_cutoff

    from .test_streamed_selection import assert_same_selection

    case = _automatic(_explicit(_requested()))
    rows = int(_retained(case)["n_segments"]) // fraction
    monkeypatch.setattr(reflection_cutoff, "SELECTION_ROWS", rows)
    reference = _retained(case)
    streamed = run_case_streamed(case, 13, transport_core="per-electron")

    prefix = reference["reflection_selection"].get("selection_histories")
    assert (prefix is None) == (fraction == 1)
    if prefix is not None:
        assert prefix["row_budget"] == rows <= prefix["rows"]
    assert_same_selection(streamed["reflection_selection"], reference["reflection_selection"])
    _assert_spectra(streamed, reference)


def _measured(case):
    from tests.montecarlo.transport.test_streamed_line_grid import _measured_policy

    return {**case, "line_grid_policy": _measured_policy(case)}


def _clear_grid_cache():
    from tests.montecarlo.transport.test_streamed_line_grid import _clear_grid_cache as clear

    clear()


def _clear_pair_memo():
    """Forget realized pairs (#1461), keeping cached grids."""
    import shutil

    from pyrite.paths import cache_dir

    shutil.rmtree(cache_dir() / "adaptive-pairs", ignore_errors=True)


@pytest.mark.slow
def test_policy_grid_keeps_the_measure_route(monkeypatch):
    """A policy grid needs the whole population: monitored, grid and fixed passes (#1397)."""
    case = _measured(_requested())
    assert streamed_adaptive.adaptive_route(case) == "measure"
    _clear_grid_cache()
    reference = _retained(case)
    _clear_grid_cache()
    counts = _passes(monkeypatch)
    missed = run_case_streamed(case, 13, transport_core="per-electron")
    assert counts == {"monitored": 1, "fixed": 2}
    assert missed["_adaptive_route"] == {
        "route": "streamed",
        "scoring": "measure",
        "transports": 3,
        "pair_memo": "miss",
    }
    assert missed["_streamed_line_grid_pass"]["transported"]
    assert without_wall_clock(missed["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    np.testing.assert_array_equal(missed["E_grid"], reference["E_grid"])
    _assert_spectra(missed, reference, rtol=1e-11)

    counts.update(monitored=0, fixed=0)
    _clear_pair_memo()  # a grid hit without a predicted pair (#1461)
    hit = run_case_streamed(case, 13, transport_core="per-electron")
    assert counts == {"monitored": 1, "fixed": 1}
    assert hit["_adaptive_route"]["transports"] == 2
    assert hit["_adaptive_route"]["pair_memo"] == "miss"
    assert hit["line_grid_resolved"]["cache"] == "hit"
    np.testing.assert_array_equal(hit["E_grid"], missed["E_grid"])
    _assert_spectra(hit, missed)


# --- #1461: the realized-pair memo scores a policy grid in the monitored pass ----


def _without_cache(record):
    return {key: value for key, value in record.items() if key != "cache"}


def _assert_same_case(out, reference):
    """Equal to the measure route's warm rerun: record, selection, grid; spectra to order."""
    assert (
        out["adaptive_sampling"]["realized_electrons"]
        == (reference["adaptive_sampling"]["realized_electrons"])
    )
    assert without_wall_clock(out["adaptive_sampling"]) == without_wall_clock(
        reference["adaptive_sampling"]
    )
    assert out.get("reflection_selection") == reference.get("reflection_selection")
    np.testing.assert_array_equal(out["E_grid"], reference["E_grid"])
    # The truncation audit too: the scorer saw the fixed route's blocks.
    assert _without_cache(out["line_grid_resolved"]) == _without_cache(
        reference["line_grid_resolved"]
    )
    _assert_spectra(out, reference)


@pytest.mark.slow
@pytest.mark.parametrize("automatic", [False, True], ids=["fixed-set", "automatic-selection"])
@pytest.mark.parametrize("spread", [None, 0.001], ids=["mono", "spread"])
def test_pair_memo_scores_the_policy_grid_in_one_pass(monkeypatch, spread, automatic):
    """Fresh: 3 transports; memo hit: the monitored pass only (#1461)."""
    case = _measured(_requested(spread))
    if automatic:
        case = _automatic(case)
    _clear_grid_cache()
    counts = _passes(monkeypatch)
    fresh = run_case_streamed(case, 13, transport_core="per-electron")
    replays = int(fresh["adaptive_sampling"]["replayed_transport"])
    assert replays == 0  # spread tables span the beam bound
    assert fresh["_adaptive_route"]["pair_memo"] == "miss"
    assert fresh["_adaptive_route"]["transports"] == 3 + replays
    reference = _measure_route(monkeypatch, case, 13)  # today's warm rerun
    assert reference["line_grid_resolved"]["cache"] == "hit"

    counts.update(monitored=0, fixed=0)
    hit = run_case_streamed(case, 13, transport_core="per-electron")
    assert counts == {"monitored": 1 + replays, "fixed": 0}
    assert hit["_adaptive_route"] == {
        "route": "streamed",
        "scoring": "predicted",
        "transports": 1 + replays,
        "pair_memo": "hit",
    }
    assert hit["_streamed_line_grid_pass"]["transported"] is False
    _assert_same_case(hit, reference)


@pytest.mark.slow
def test_pair_memo_mismatch_rescores_on_the_fixed_route(monkeypatch):
    """A wrong prediction with a cached grid costs exactly one more scoring pass."""
    from pyrite._cxr_grid_policy import store_coordinates
    from pyrite.montecarlo.runner import adaptive_pair_memo
    from pyrite.montecarlo.runner.cxr_grid import (
        _auditable_policy,
        _policy_cache_key,
        cached_policy_cxr_grid,
    )

    case = _measured(_requested())
    _clear_grid_cache()
    fresh = run_case_streamed(case, 13, transport_core="per-electron")
    sampling = fresh["adaptive_sampling"]
    pair = (sampling["realized_electrons"], sampling["realized_electrons_brem"])
    fixed = {key: value for key, value in case.items() if key != "adaptive_precision"}
    _, record = cached_policy_cxr_grid({**fixed, "Ne": pair[0], "Ne_brem": pair[1]})
    wrong = {**fixed, "Ne": pair[0] - 1, "Ne_brem": pair[1]}
    key, _ = _policy_cache_key(
        _auditable_policy(wrong, wrong["line_grid_policy"]), wrong, (), observation=False
    )
    store_coordinates(key, {k: v for k, v in record.items() if k not in ("cache", "cache_key")})
    adaptive_pair_memo.record_pair(case, "per-electron", pair[0] - 1, pair[1])
    reference = _measure_route(monkeypatch, case, 13)

    counts = _passes(monkeypatch)
    out = run_case_streamed(case, 13, transport_core="per-electron")
    assert counts == {"monitored": 1, "fixed": 1}
    assert out["_adaptive_route"] == {
        "route": "streamed",
        "scoring": "predicted",
        "transports": 2,
        "pair_memo": "mismatch",
    }
    assert adaptive_pair_memo.predicted_pair(case, "per-electron") == pair
    _assert_same_case(out, reference)


@pytest.mark.slow
def test_pair_memo_truncation_refusal_rescores_on_the_fixed_route(monkeypatch):
    """An audit refusal on the predicted axis defers to the fixed route's handling."""
    from pyrite._cxr_grid_policy import CxrGridToleranceError
    from pyrite.montecarlo.runner import cxr_grid

    case = _measured(_requested())
    _clear_grid_cache()
    run_case_streamed(case, 13, transport_core="per-electron")  # memo and grid
    reference = _measure_route(monkeypatch, case, 13)
    check = cxr_grid.check_cxr_truncation
    refusals = []

    def refuse_once(*args, **kwargs):
        if not refusals:
            refusals.append(True)
            raise CxrGridToleranceError("forced refusal on the predicted axis")
        return check(*args, **kwargs)

    monkeypatch.setattr(cxr_grid, "check_cxr_truncation", refuse_once)
    counts = _passes(monkeypatch)
    out = run_case_streamed(case, 13, transport_core="per-electron")
    assert refusals
    assert counts == {"monitored": 1, "fixed": 1}
    assert out["_adaptive_route"] == {
        "route": "streamed",
        "scoring": "predicted",
        "transports": 2,
        "pair_memo": "refused",
    }
    _assert_same_case(out, reference)

    counts.update(monitored=0, fixed=0)
    again = run_case_streamed(case, 13, transport_core="per-electron")
    assert counts == {"monitored": 1, "fixed": 1}
    assert again["_adaptive_route"]["scoring"] == "measure"
    assert again["_adaptive_route"]["pair_memo"] == "refused"  # no second prediction
    _assert_same_case(again, reference)


def test_pair_memo_round_trips_and_ignores_corrupt_entries():
    from pyrite.montecarlo.runner import adaptive_pair_memo as memo

    case = _measured(_requested())
    _clear_grid_cache()
    assert memo.predicted_pair(case, "per-electron") is None
    memo.record_pair(case, "per-electron", 90, 84)
    assert memo.predicted_pair(case, "per-electron") == (90, 84)
    assert memo.predicted_pair(case, "cuda") is None
    assert memo.predicted_pair({**case, "seed": case["seed"] + 1}, "per-electron") is None
    memo._path(memo.memo_key(case, "per-electron")).write_text("{not json")
    assert memo.predicted_pair(case, "per-electron") is None


@pytest.mark.parametrize("key", ["secondary_threshold_eV", "line_roulette"])
def test_pair_memo_excludes_cascades_and_line_roulette(key):
    case = {**_measured(_requested()), key: 1000.0}
    assert streamed_adaptive._memo_state(case, 13, "per-electron") is None


def test_predicted_chunk_join_falls_back_to_host_on_device_oom(monkeypatch):
    from pyrite import _backend

    join = block_transport.merge_electron_blocks
    attempts = []

    def oom_once(blocks):
        attempts.append(len(blocks))
        if len(attempts) == 1:
            raise MemoryError("device join")
        return join(blocks)

    monkeypatch.setattr(block_transport, "merge_electron_blocks", oom_once)
    monkeypatch.setattr(runner, "_is_gpu_oom", lambda error: isinstance(error, MemoryError))
    monkeypatch.setattr(_backend, "is_device_array", lambda value: True)
    blocks = [{"Ne": 1, "L_ang": np.array([float(i)])} for i in range(2)]
    merged = streamed_adaptive._merge_chunks(blocks)
    assert attempts == [2, 2]
    assert merged["Ne"] == 2
    np.testing.assert_array_equal(merged["L_ang"], [0.0, 1.0])


def test_predicted_sink_bounds_chunks_to_fixed_blocks():
    sink = object.__new__(streamed_adaptive.PredictedScoringSink)
    sink.span, sink.n = 13, 30
    assert [sink.chunk_bound(start) for start in (0, 5, 12, 13, 25, 29)] == [13, 13, 13, 26, 26, 30]
    assert sink.chunk_bound(30) == 43  # past the prediction: unbounded by blocks


@pytest.mark.slow
def test_measure_route_names_each_transport_pass(monkeypatch):
    """Live progress names every full-population pass, energy-range replay included."""
    from pyrite.montecarlo.runner import scheduling

    class PassLog(scheduling._TransportProgress):
        def __init__(self):
            super().__init__(False, None)
            self.labels = []

        def transport_pass(self, label):
            super().transport_pass(label)
            self.labels.append(label)

    case = _measured(_requested(0.001))
    # Force the replay: a table range that grows with the prefix, as uneven
    # per-electron cutoffs can; spread beams alone no longer replay (#1461).
    bound = upper_beam_energy_keV(case["E0_keV"], 0.001)
    monkeypatch.setattr(
        block_transport, "_prefix_max_energy", lambda *_: lambda n: bound + 1e-9 * n
    )
    _clear_grid_cache()
    for expected in (
        ["stopping", "energy-range replay", "grid", "scoring"],
        ["stopping", "energy-range replay", "scoring"],  # grid cache hit
    ):
        log = PassLog()
        _clear_pair_memo()  # the #1461 memo route has its own test
        token = runner._TRANSPORT_PROGRESS.set(log)
        try:
            out = run_case_streamed(case, 13, transport_core="per-electron")
        finally:
            runner._TRANSPORT_PROGRESS.reset(token)
        assert log.labels == expected
        assert out["_adaptive_route"]["transports"] == len(expected)


def test_characteristic_diagnostic_preserves_retained_case(monkeypatch):
    from pyrite.montecarlo.runner import emission, independent
    from pyrite.montecarlo.spectrum.cxr import _SEG_ARRAYS

    case = _requested()
    monitored = _retained(case)
    with monkeypatch.context() as patch:
        patch.setattr(emission, "_CHARACTERISTIC_HISTORY_ROWS", frozenset(_SEG_ARRAYS))
        full_rows = _retained(case)
    assert without_wall_clock(monitored["adaptive_sampling"]) == without_wall_clock(
        full_rows["adaptive_sampling"]
    )

    def legacy_monitor(case, settings, clock=None):
        cxr = Precision(
            settings.target_rse, settings.min_histories, settings.max_histories, **_RULE_ONLY
        )
        return independent.IndependentStoppingMonitor(
            settings,
            independent.case_measure(case, cxr),
            independent.case_measure(case, settings.brem_policy()),
            clock,
        )

    monkeypatch.setattr(independent, "case_stopping_monitor", legacy_monitor)
    reference = _retained(case)
    record = without_wall_clock(monitored["adaptive_sampling"])
    stats = record["statistics"].pop("characteristic")
    assert stats["n_electrons"] == record["realized_electrons_brem"]
    assert stats["n_electrons"] < record["realized_electrons"]
    assert stats["mean"] > 0.0
    assert stats["relative_se"] is not None
    assert stats["variance_of_variance"] is not None
    assert "vov_trend_slope" in stats
    assert record == without_wall_clock(reference["adaptive_sampling"])
    for key in (*SPECTRA, "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(monitored[key], reference[key], err_msg=key)
