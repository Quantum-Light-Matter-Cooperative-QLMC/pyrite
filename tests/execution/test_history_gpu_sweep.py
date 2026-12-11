"""One-case GPU feeding through real sweep admission and checkpoint restart (#1962)."""

import pytest

from pyrite.execution.history_gpu import HistoryGPUExecutor
from pyrite.montecarlo.realization import TransportRealization, case_realization
from pyrite.montecarlo.runner import _TRANSPORT_PROGRESS, _history_gpu
from pyrite.runs.run import run_sweep
from tests.execution.test_sweep_artifacts import _case
from tests.helpers import fake_out


@pytest.mark.parametrize("unsupported", [{"transport_only": True}, {"max_workers": 1}])
def test_sweep_refuses_unsupported_options_before_checkpoint(tmp_path, unsupported):
    root = tmp_path / "checkpoints"
    with pytest.raises(ValueError, match="HistoryGPUExecutor"):
        run_sweep([_case()], {}, executor=HistoryGPUExecutor(), checkpoint_dir=root, **unsupported)
    assert not root.exists()


def test_unstarted_slots_remain_empty(monkeypatch):
    started, published = [], []

    def compute(run, case):
        started.append(case["name"])
        return fake_out(case)

    monkeypatch.setattr(_history_gpu, "_run_case", compute)
    executor = HistoryGPUExecutor(block_electrons=4)
    cases = [_case("a"), _case("b")]
    options = dict(max_workers=2, keep_results=True, progress=False)
    assert executor.execute(cases, should_stop=lambda: True, **options) == [None, None]
    assert not started
    outputs = executor.execute(
        cases,
        callback=lambda i, case, out: published.append((i, case["name"])),
        should_stop=lambda: bool(published),
        **options,
    )
    assert started == ["a"]
    assert published == [(0, "a")]
    assert outputs[0] is not None and outputs[1] is None


@pytest.mark.parametrize("block", [None, 4])
def test_deadline_drains_only_admitted_case_then_resumes(tmp_path, monkeypatch, block):
    cases = [_case(name) for name in ("a", "b", "c")]
    expected = TransportRealization(
        scoring="gpu", reduction="joined" if block is None else "shard-sum", shard_electrons=block
    )
    now = 0
    order, progress, activity = [], [], []
    modes, plans = [], []

    def compute(run, case):
        nonlocal now
        assert run.workers == 2
        assert case_realization(case) == expected
        modes.append(run.eager)
        order.append(("start", case["name"]))
        report = _TRANSPORT_PROGRESS.get()
        report(4, 10)
        now += 2  # The soft deadline passes while this case is in flight.
        report(10, 10)
        return fake_out(case)

    monkeypatch.setattr(_history_gpu, "_run_case", compute)
    options = dict(
        checkpoint_dir=tmp_path,
        max_workers=2,
        progress=False,
        time_fn=lambda: now,
        on_case=lambda case: order.append(("publish", case["name"])),
        on_progress=lambda *counts: progress.append(counts),
        on_activity=activity.append,
        on_runtime=plans.append,
    )
    executor = HistoryGPUExecutor(block_electrons=block)
    assert not run_sweep(cases, {}, executor=executor, deadline=1, **options)
    assert order == [("start", "a"), ("publish", "a")]
    assert plans[0]["effective_workers"] == 2
    assert plans[0]["transport_prefetch_depth"] == 1
    assert progress == [(0, 3, 0), (1, 3, 0)]
    reported = [a for a in activity if "transport_electrons_done" in a]
    assert [a["transport_electrons_done"] for a in reported] == [4, 10]
    assert all(a["in_flight_case_count"] == 1 for a in reported)
    assert activity[-1]["in_flight_case_count"] == 0

    # A different reduction or block size cannot adopt even a partial checkpoint.
    for other in (None, 4, 5):
        if other != block:
            with pytest.raises(ValueError, match="transport_realization mismatch"):
                run_sweep(cases, {}, executor=HistoryGPUExecutor(block_electrons=other), **options)
    progress.clear()
    results = {}
    # Eager scoring changes scheduling only. The completed case remains reusable.
    resumed = HistoryGPUExecutor(block_electrons=block, eager=block is not None)
    assert run_sweep(cases, results, executor=resumed, **options)
    assert modes == [False, block is not None, block is not None]
    assert order == [(event, name) for name in "abc" for event in ("start", "publish")]
    assert progress == [(0, 3, 1), (1, 3, 1), (2, 3, 1)]
    assert case_realization(results["a"][30.0]["case"]) == expected
    assert all("transport_realization" not in case for case in cases)


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, SystemExit])
def test_interrupt_restarts_unpublished_case_of_partial_config(tmp_path, monkeypatch, interrupt):
    cases = [{**_case(), "E0_keV": energy} for energy in (20.0, 30.0, 40.0)]
    started, published = [], []

    def compute(run, case):
        started.append(case["E0_keV"])
        if len(started) == 2:
            raise interrupt
        return fake_out(case)

    monkeypatch.setattr(_history_gpu, "_run_case", compute)
    options = dict(
        executor=HistoryGPUExecutor(block_electrons=4),
        checkpoint_dir=tmp_path,
        max_workers=2,
        progress=False,
        on_case=lambda case: published.append(case["E0_keV"]),
    )
    with pytest.raises(interrupt):
        run_sweep(cases, {}, **options)
    assert started == [20, 30]
    assert published == [20]
    assert run_sweep(cases, {}, **options)
    assert started == [20, 30, 30, 40]
    assert published == [20, 30, 40]
