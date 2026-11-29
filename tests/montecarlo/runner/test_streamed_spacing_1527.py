"""Bounded spacing is a distinct, restartable streamed evidence route (#1527)."""

import numpy as np
import pytest

from pyrite.montecarlo.runner import _streamed_spacing, streamed_line_grid
from pyrite.montecarlo.spectrum._bounded_spacing import BracketSamples, SpacingRefusal
from pyrite.montecarlo.spectrum.diagnostics import sinc_spacing_from_samples


def _samples():
    rng = np.random.default_rng(1527)
    return np.exp(rng.uniform(-2, 6, 4096)), rng.uniform(0.5, 1.5, 4096)


def _replay(plan, width, weight):
    samples = BracketSamples(plan)
    for i in range(0, width.size, 333):
        samples.add(width[i : i + 333], weight[i : i + 333])
    return samples


def test_bounded_grid_evidence_checkpoint_does_not_archive_rows(monkeypatch, tmp_path):
    width, weight = _samples()
    payload = {
        "bandwidth": {"start_eV": 50, "stop_eV": 5000, "policy": "kinematic-ceiling"},
        "resolution": {"policy": "sinc-oversampled"},
    }
    case = {"cxr_fiber": {}, "Ne": width.size}
    n_hat = np.array([0.0, 0.0, 1.0])
    monkeypatch.setattr(streamed_line_grid, "_block_sinc_samples", lambda segs, *_: segs["samples"])

    def evidence():
        owner = streamed_line_grid.BlockGridEvidence(case, payload, n_hat, width.size)
        owner._bounded_spacing = _streamed_spacing.BoundedSpacingEvidence()
        owner._spacing_replay = lambda plan: _replay(plan, width, weight)
        return owner

    def block(start, stop):
        return {"Ne": stop - start, "samples": (width[start:stop], weight[start:stop])}

    first = evidence()
    first.add(block(0, 2000))
    state = first.checkpoint_state(tmp_path, 1)
    assert not list(tmp_path.iterdir())
    assert first._checkpoint_samples is None
    assert not first._width and not first._weight
    resumed = evidence()
    resumed.restore_checkpoint(state, tmp_path, 1)
    resumed.add(block(2000, width.size))
    actual = resumed.sinc_spacing(n_hat, 0.01)
    expected = sinc_spacing_from_samples([width, weight], aliased_weight_limit=0.01, select=False)
    assert actual[0] == expected[0] and actual[2] == expected[2]
    assert actual[1] == pytest.approx(expected[1], abs=1e-12)
    assert resumed._bounded_spacing.record()["spacing_replays"] == 1
    assert resumed._bounded_spacing.record()["spacing_sample_rows"] == width.size
    assert not resumed.spilled


def test_histogram_failed_block_does_not_publish_partial_state():
    owner = _streamed_spacing.BoundedSpacingEvidence()
    width, weight = _samples()
    owner.add(width, weight)
    before = owner.snapshot()
    bad_width = np.ones(65_537)
    bad_width[-1] = np.nan
    with pytest.raises(SpacingRefusal, match="finite positive"):
        owner.add(bad_width, np.ones_like(bad_width))
    after = owner.snapshot()
    assert before[:2] == after[:2]
    np.testing.assert_array_equal(before[2], after[2])
    np.testing.assert_array_equal(before[3], after[3])


def test_spacing_replay_restarts_at_committed_prefix(monkeypatch, tmp_path):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import block_transport, stream_checkpoint

    width, weight = _samples()
    n = width.size
    owner = _streamed_spacing.BoundedSpacingEvidence()
    owner.add(width, weight)
    plan = owner.histogram.bracket(0.01)
    monkeypatch.setattr(
        stream_checkpoint, "_RUN", stream_checkpoint.ContextVar("spacing_run", default=tmp_path)
    )
    monkeypatch.setattr(runner, "_announce_transport_pass", lambda _: None)
    monkeypatch.setattr(streamed_line_grid, "_block_sinc_samples", lambda segs, *_: segs["samples"])
    failed = False
    calls = []

    def simulate(start, stop):
        nonlocal failed
        calls.append(start)
        if start == 1024 and not failed:
            failed = True
            raise InterruptedError("spacing replay interrupted")
        return {
            "Ne": stop - start,
            "elec_id": np.arange(stop - start),
            "L_ang": np.ones(stop - start),
            "samples": (width[start:stop], weight[start:stop]),
        }

    def transport(case, *, block_electrons, block_consumer, **_):
        return block_transport.transport_electron_blocks(
            simulate, case["Ne"], block_electrons, seed=1, bunch={}, consume=block_consumer
        )

    monkeypatch.setattr(runner, "_transport_case", transport)

    def run():
        return _streamed_spacing.replay_spacing(
            {"Ne": n}, 1024, plan, transport_core="per-electron", n_hat=np.ones(3)
        ).resolve()

    with pytest.raises(InterruptedError, match="spacing replay interrupted"):
        run()
    actual = run()
    expected = _replay(plan, width, weight).resolve()
    assert calls == [0, 1024, 1024, 2048, 3072]
    assert actual[0] == expected[0] and actual[2] == expected[2]
    assert actual[1] == pytest.approx(expected[1], abs=1e-12)


@pytest.mark.parametrize(
    ("mode", "histories", "expected"),
    [("0", 8_000_000, "0"), ("1", 8, "1"), ("auto", 131_072, "0"), ("auto", 6_021_402, "auto")],
)
def test_automatic_spacing_route(monkeypatch, mode, histories, expected):
    monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", mode)
    case = {"cxr_fiber": {}, "Ne": histories}
    assert _streamed_spacing.spacing_mode(case) == expected
    assert _streamed_spacing.spacing_mode(case, feed=object()) == "0"
    assert _streamed_spacing.spacing_mode(case, keep_lines=True) == "0"
    assert _streamed_spacing.spacing_mode({"Ne": histories}) == "0"


def test_automatic_spacing_respects_smaller_spill_threshold(monkeypatch):
    from pyrite.montecarlo.runner.line_grid_spill import GridSpillPolicy

    monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "auto")
    case = {"cxr_fiber": {}, "Ne": 1_000_000}
    assert _streamed_spacing.spacing_mode(case) == "0"
    assert (
        _streamed_spacing.spacing_mode(case, spill=GridSpillPolicy(threshold_bytes=8 << 20))
        == "auto"
    )


def test_automatic_spacing_fallback_counts_attempts(monkeypatch):
    calls = []
    monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "auto")

    def resolve(case, block_electrons, *, mode, **options):
        calls.append(mode)
        if mode == "auto":
            raise _streamed_spacing.RetryRetainedSpacing("bracket refusal", 2)
        return np.ones(1), {}, {"grid_transports": 3, "transported": True}

    monkeypatch.setattr(streamed_line_grid, "_resolve_streamed_line_grid", resolve)
    _, _, record = streamed_line_grid.resolve_streamed_line_grid(
        {"cxr_fiber": {}, "Ne": 6_021_402},
        16384,
        transport_core="per-electron",
        n_hat=np.ones(3),
        groove=None,
    )
    assert calls == ["auto", "0"]
    assert record["grid_transports"] == 5
    assert record["spacing_fallback_attempted_transports"] == 2
    assert record["spacing_fallback_reason"] == "bracket refusal"
    assert record["spacing_evidence_mode"] == "retained-fallback"


@pytest.mark.parametrize("local", [False, True])
def test_strict_refusal_and_automatic_retry(local):
    from types import SimpleNamespace

    owner = SimpleNamespace(_bounded_spacing=SimpleNamespace(replays=1), tail_replays=2)
    exc = (
        streamed_line_grid._NeedsLinePopulation(100)
        if local
        else SpacingRefusal("spacing bracket refused")
    )
    with pytest.raises(SpacingRefusal, match=r"uniform grid|bracket refused"):
        streamed_line_grid._grid_retry(owner, exc, "1")
    if local:
        with pytest.raises(_streamed_spacing.RetryRetainedSpacing, match="refinement") as info:
            streamed_line_grid._grid_retry(owner, exc, "auto")
        assert info.value.transports == 4
    else:
        with pytest.raises(SpacingRefusal, match="bracket refused"):
            streamed_line_grid._grid_retry(owner, exc, "auto")


@pytest.mark.slow
def test_automatic_refusal_replays_exact_spacing(monkeypatch):
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_fiber_line_grid_1489 import _lower

    case = dict(_lower(histories=12))
    case["line_grid_policy"]["bandwidth"]["truncation_limit"] = 0.01
    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "0")
    baseline = run_case_streamed(case, 4, transport_core="per-electron")
    monkeypatch.setenv("PYRITE_BOUNDED_SINC_SPACING", "auto")
    monkeypatch.setattr(_streamed_spacing, "AUTO_MIN_SAMPLE_BYTES", 0)

    def refuse(self, limit):
        raise SpacingRefusal("injected bracket refusal")

    monkeypatch.setattr(_streamed_spacing.WidthHistogram, "bracket", refuse)
    recovered = run_case_streamed(case, 4, transport_core="per-electron")
    for key in ("spec", "spec_characteristic", "brem", "brem_wide", "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(baseline[key], recovered[key], err_msg=key)
    first = baseline["_streamed_line_grid_pass"]
    second = recovered["_streamed_line_grid_pass"]
    assert second["spacing_evidence_mode"] == "bounded-exact"
    assert second["spacing_exact_replays"] == 2
    assert second["grid_transports"] == first["grid_transports"] + 2
    assert not second["spilled"]
