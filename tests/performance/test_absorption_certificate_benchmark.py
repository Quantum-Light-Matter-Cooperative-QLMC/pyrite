"""Timing, refusal and numerical gates of the #1939 benchmark driver."""

import hashlib
import json
import runpy
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

_ROOT = Path(__file__).parents[2]
_CHECK = runpy.run_path(str(_ROOT / "checks/absorption_pruning_certificate_1939.py"))


def _round(a=10.0, p=4.0, f=6.0, status="completed"):
    return {
        name: {"seconds": value, "status": status if name == "F" else "completed"}
        for name, value in zip("APF", (a, p, f), strict=True)
    }


@pytest.mark.parametrize(
    "value",
    [
        512,
        np.float64(1.25),
        np.array(3, dtype=np.uint16),
        np.empty((2, 0)),
        np.arange(129, dtype=np.uint8),
        np.arange(35, dtype=">i4")[::-2],
        np.arange(63, dtype=np.float64).reshape(7, 9).T,
    ],
)
def test_input_digest_limits_transfers_and_preserves_archived_bytes(monkeypatch, value):
    from pyrite import _backend

    original = np.ascontiguousarray(value)
    reference = hashlib.sha256(
        original.dtype.str.encode() + str(original.shape).encode() + original.tobytes()
    )
    digest = _CHECK["_array_digest"]
    monkeypatch.setitem(digest.__globals__, "_DIGEST_CHUNK_BYTES", 64)

    def download(chunk):
        array = np.asarray(chunk)
        assert array.nbytes <= 64
        return array

    monkeypatch.setattr(_backend, "_to_cpu", download)
    assert digest(value) == reference.hexdigest()


def test_input_digest_rejects_object_storage():
    with pytest.raises(ValueError, match="object arrays"):
        _CHECK["_array_digest"](np.array([None], dtype=object))


def test_default_fixture_pins_cpu_transport_despite_inherited_cuda_pin(monkeypatch):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.realization import effective_core_pin
    from pyrite.montecarlo.transport.batching import resolve_transport_core

    helper = ModuleType("escape_pruning_profile_1568")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "cuda")
    trajectory = {"segs": {"E_keV": np.array([100.0])}, "E_brem": np.array([100.0])}

    def transport(case, *, transport_core):
        assert resolve_transport_core(transport_core, 128) == "per-electron"
        return trajectory

    def prepare(args):
        runner._transport_case({}, transport_core="per-electron")
        return {"metadata": {}}

    helper.prepare = prepare
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    monkeypatch.setattr(runner, "_transport_case", transport)
    fixture = _CHECK["_prepare"](SimpleNamespace(fixture=None))
    assert fixture["metadata"]["transport_backend"] == "cpu"
    assert fixture["metadata"]["input_identity"]
    assert effective_core_pin() == "cuda"


def test_incremental_certificate_overhead_uses_matched_analog_denominator():
    result = _CHECK["timing_summary"]([_round() for _ in range(8)])
    assert result["median_overhead_over_analog"] == pytest.approx(0.2)
    assert result["median_speedup"] == pytest.approx(10 / 6)
    assert result["passes_engineering_screen"]
    expensive = _CHECK["timing_summary"]([_round(f=7) for _ in range(8)])
    assert expensive["wins"] == 8  # Net speed alone does not pass the overhead gate.
    assert not expensive["passes_engineering_screen"]


@pytest.mark.parametrize("damage", ["refusal", "missing", "short"])
def test_incomplete_or_refused_samples_cannot_pass_timing_gate(damage):
    rounds = [_round() for _ in range(8)]
    if damage == "refusal":
        rounds[-1]["F"]["status"] = "refused"
    elif damage == "missing":
        del rounds[-1]["F"]
    else:
        rounds.pop()
    assert not _CHECK["timing_summary"](rounds)["passes_engineering_screen"]


def test_certificate_chain_and_weak_linear_observable_allowance():
    p = np.array([1.0, 2.0])
    result = _CHECK["numerical_summary"](
        p + [2e-8, 0],
        p,
        np.array([3e-8, 0]),
        np.array([2.1e-8, 0]),
        np.array([1.0, 2.0]),
        {"weak": np.array([0.25, 0])},
    )
    assert result["containment_pass"] and result["node_allowance_pass"]
    assert result["observables"]["weak"]["certificate"] == pytest.approx(0.75e-8)
    assert result["observables"]["weak"]["bound_over_retained"] == pytest.approx(3e-8)
    bad = _CHECK["numerical_summary"](
        p + [2e-8, 0],
        p,
        np.zeros(2),
        np.array([2.1e-8, 0]),
        np.ones(2),
        {},
    )
    assert not bad["containment_pass"]


def test_oracle_underbound_below_peak_subtraction_slack_still_fails():
    values = np.ones(2)
    result = _CHECK["numerical_summary"](
        values,
        values,
        np.array([5e-16, 0]),
        np.array([1e-15, 0]),
        np.ones(2),
        {},
    )
    assert result["max_depth_minus_bound"] < result["subtraction_rounding_slack"]
    assert result["oracle_roundoff"]["maximum"] < 1e-20
    assert not result["containment_pass"]


@pytest.mark.parametrize("damage", ["negative_weight", "nan_bound", "shape"])
def test_certificate_audit_rejects_invalid_projection_or_bound(damage):
    values, bound, weights = np.ones(2), np.zeros(2), np.ones(2)
    if damage == "negative_weight":
        weights[0] = -1
    elif damage == "nan_bound":
        bound[0] = np.nan
    else:
        bound = np.zeros(3)
    with pytest.raises(ValueError, match="finite"):
        _CHECK["numerical_summary"](values, values, bound, np.zeros(2), weights, {})


@pytest.mark.parametrize("refused", [False, True])
def test_score_timer_includes_certificate_readback_and_refusal_cost(monkeypatch, refused):
    from pyrite.montecarlo.spectrum import _brem_absorption_certificate as cert
    from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

    clock, events = [0.0], []
    helper = ModuleType("score_qualification_1567_1568")
    helper.vector = np.asarray
    monkeypatch.setitem(sys.modules, helper.__name__, helper)

    class Collector:
        def __init__(self):
            self.stats = {"calls": 1}

        def spectrum(self, grid):
            events.append("readback")
            clock[0] += 3
            if refused:
                raise cert.CertificateRefused("unsupported source")
            return np.zeros_like(grid)

    @contextmanager
    def scope(**kwargs):
        assert kwargs["coarsen"] == (16, 16)
        try:
            yield Collector()
        finally:
            events.append("teardown")
            clock[0] += 1

    def score():
        clock[0] += 2
        return np.ones(2)

    timed = _CHECK["_score"]
    monkeypatch.setitem(timed.__globals__, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(cert, "brem_certificate_scope", scope)
    fixture = dict(
        score=score, energy_eV=np.array([1.0, 2.0]), route="bremslib", affine_escape=True
    )
    values, bound, record = timed(
        fixture,
        EscapePruningPolicy(1e-8, 512),
        "F",
        SimpleNamespace(setup_reuse=True, coarsen=(16, 16)),
    )
    assert record["seconds"] == 6.0
    assert events == ["readback", "teardown"]
    np.testing.assert_array_equal(values, np.ones(2))
    assert record["status"] == ("refused" if refused else "completed")
    assert (bound is None) == refused


def test_every_arm_gets_a_fresh_timed_case_constants_scope(monkeypatch):
    from pyrite import _device_constants
    from pyrite.montecarlo.spectrum import _brem_absorption_certificate as cert
    from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

    clock, lifetimes = [0.0], []
    helper = ModuleType("score_qualification_1567_1568")
    helper.vector = np.asarray
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    original = _device_constants.case_constants_scope

    @contextmanager
    def constants_scope():
        clock[0] += 2
        with original() as scope:
            lifetimes.append(scope)
            yield scope
        clock[0] += 3

    collector = SimpleNamespace(stats={}, spectrum=lambda grid: np.zeros_like(grid))

    @contextmanager
    def certificate_scope(**kwargs):
        yield collector

    def score():
        assert _device_constants.active_case_constants() is lifetimes[-1]
        return np.ones(2)

    timed = _CHECK["_score"]
    monkeypatch.setitem(timed.__globals__, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(_device_constants, "case_constants_scope", constants_scope)
    monkeypatch.setattr(cert, "brem_certificate_scope", certificate_scope)
    fixture = dict(
        score=score, energy_eV=np.array([1.0, 2.0]), route="bremslib", affine_escape=True
    )
    for arm in "APF":
        _, _, record = timed(
            fixture,
            EscapePruningPolicy(1e-8, 512),
            arm,
            SimpleNamespace(setup_reuse=True, coarsen=(16, 16)),
        )
        assert record["seconds"] == 5
        assert record["status"] == "completed"
        assert lifetimes[-1].closed
    assert len({id(scope) for scope in lifetimes}) == 3


@pytest.mark.parametrize("damage", ["refused", "missing_spectrum", "missing_arm"])
def test_parity_retains_incomplete_or_refused_rounds_without_key_error(damage):
    group = _round()
    arrays = {f"r0_{arm}": np.ones(2) for arm in "APF"}
    if damage == "refused":
        group["F"]["status"] = "refused"
    elif damage == "missing_spectrum":
        del arrays["r0_F"]
    else:
        del group["F"]
    report = {"rounds": [group]}
    _CHECK["_parity"](report, arrays)
    assert not report["retained_auto_bitwise"]
    assert not report["production_node_allowance_pass"]


def test_production_certificate_is_audited_even_when_retained_spectra_match(monkeypatch):
    helper = ModuleType("score_qualification_1567_1568")
    helper.errors = lambda reference, candidate: {}
    monkeypatch.setitem(sys.modules, helper.__name__, helper)
    arrays = {key: np.ones(2) for key in ("r0_A", "r0_P", "r0_F", "fp64_A", "fp64_P")}
    arrays.update(fp64_W=np.full(2, 1e-8), r0_F_certificate=np.full(2, 2e-8))
    report = {"rounds": [_round()]}
    _CHECK["_parity"](report, arrays)
    assert report["production_certificate_audit_pass"]
    arrays["fp64_W"][:] = 1e-15  # Below the unrelated A-P peak subtraction slack.
    arrays["r0_F_certificate"][:] = 0
    _CHECK["_parity"](report, arrays)
    assert report["retained_auto_bitwise"]
    assert not report["production_certificate_audit_pass"]


def test_failed_attempt_preserves_earlier_spectra_and_failure_record(tmp_path, monkeypatch):
    from pyrite import _backend

    args = _CHECK["parse_args"](["tungsten", "1000", "10000000", str(tmp_path / "run.json")])
    fixture = dict(energy_eV=np.array([1.0, 2.0]), weights=np.ones(2), metadata={})
    run = _CHECK["run"]
    monkeypatch.setattr(_backend, "REAL", np.float64)
    monkeypatch.setitem(run.__globals__, "_prepare", lambda args: fixture)
    monkeypatch.setitem(run.__globals__, "_pins", lambda fixture, args: {"revision": "fixture"})

    def record(fixture, policy, arm, args, report, arrays, key, **kwargs):
        arrays[key] = np.ones(2)
        row = {"status": "failed" if arm == "P" else "completed", "seconds": 2.0}
        report["samples"][key] = row
        if arm == "P":
            raise RuntimeError("recorded device failure")
        return row

    monkeypatch.setitem(run.__globals__, "_record", record)
    result = run(args)
    assert result["status"] == "failed"
    saved = json.loads(args.output.read_text())
    assert saved["samples"]["warm_P"]["status"] == "failed"
    with np.load(args.output.with_suffix(".npz")) as data:
        np.testing.assert_array_equal(data["warm_A"], np.ones(2))


def test_existing_evidence_path_is_refused(tmp_path):
    output = tmp_path / "existing.json"
    output.write_text("original")
    with pytest.raises(SystemExit):
        _CHECK["parse_args"](["tungsten", "1000", "10000000", str(output)])
    assert output.read_text() == "original"
