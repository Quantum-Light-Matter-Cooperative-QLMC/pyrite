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
