"""Within-case transport electron-batch progress (#272).

The progress hook is host-side bookkeeping on the per-electron batch driver: it
must report each completed batch exactly once (capacity replays included), and
it must never change what the transport computes.
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.campaign.config import material_sweep
from pyrite.campaign.sweep import build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import scheduling
from pyrite.montecarlo.transport import PerElectronTransportConfig
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from tests.helpers.chunks import set_chunk_floor

BASE_CASE = dict(
    E0_keV=30.0,
    Ne=120,
    thickness_ang=5.0e4,
    element="Si",
    n_atoms_per_ang3=0.04996,
    seed=11,
    transport_core="per-electron",
)
SEGMENT_KEYS = ("r_mid", "v_hat", "L_ang", "E_keV", "t_ang", "t0_ang", "elec_id", "layer")
COUNT_KEYS = ("n_backscattered", "n_transmitted", "n_side_exited", "n_cutoff_stopped")
# seg_capacity=8 is far below what a 30 keV Si electron needs, so the probe batch
# overflows and replays; the small budget then splits the rest into many batches.
REPLAY_CONFIG = PerElectronTransportConfig(
    seg_capacity=8, scratch_budget_bytes=1 << 16, probe_electrons=4
)


def _identical(a, b):
    return all(np.array_equal(a[k], b[k]) for k in SEGMENT_KEYS) and all(
        a[k] == b[k] for k in COUNT_KEYS
    )


def _core_launches(monkeypatch):
    from pyrite.montecarlo.transport import batching

    launches = []
    real = batching._alloc_scratch

    def counting(xp, m, cap, midpoint=False, *, empty=None):
        launches.append(m)
        return real(xp, m, cap, midpoint, empty=empty)

    monkeypatch.setattr(batching, "_alloc_scratch", counting)
    return launches


@pytest.mark.parametrize("elastic_model", ["elsepa", "sr"])
def test_progress_reports_each_completed_batch_once(monkeypatch, elastic_model):
    # "sr" takes the per-electron LUT driver, "elsepa" the exact one.
    launches = _core_launches(monkeypatch)
    reports = []
    simulate_trajectories(
        **BASE_CASE,
        elastic_model=elastic_model,
        per_electron_config=REPLAY_CONFIG,
        transport_progress=lambda done, total: reports.append((done, total)),
    )
    Ne = BASE_CASE["Ne"]
    done = [d for d, _ in reports]
    assert {t for _, t in reports} == {Ne}
    assert done[-1] == Ne
    assert all(b > a for a, b in zip(done, done[1:], strict=False))
    assert len(reports) >= 3
    # The probe replayed: more launches than batches, and the replay was not
    # reported -- electrons launched exceed electrons reported.
    assert len(launches) > len(reports)
    assert sum(launches) > Ne
    # Replaying at a larger capacity can shrink the batch to fit the budget.
    assert 0 < done[0] <= REPLAY_CONFIG.probe_electrons


@pytest.mark.parametrize("elastic_model", ["elsepa", "sr"])
def test_progress_does_not_change_transport(elastic_model):
    kwargs = dict(BASE_CASE, elastic_model=elastic_model, per_electron_config=REPLAY_CONFIG)
    off = simulate_trajectories(**kwargs)
    on = simulate_trajectories(**kwargs, transport_progress=lambda done, total: None)
    assert _identical(off, on)


def test_lockstep_core_reports_once_on_completion():
    reports = []
    simulate_trajectories(
        **dict(BASE_CASE, transport_core="lockstep", Ne=8),
        transport_progress=lambda *a: reports.append(a),
    )
    assert reports == [(8, 8)]  # no batches; the finished call (#776)


@pytest.fixture(scope="module")
def case():
    sweep = material_sweep("hbn")
    sweep = replace(sweep, beam=replace(sweep.beam, energy_keV=100.0))
    return build_cases(sweep, n_electrons=12, n_electrons_brem=12)[0]


def test_run_level_progress_is_bitwise_neutral(monkeypatch, case):
    real = runner.simulate_trajectories

    def batched(*args, **kwargs):
        return real(*args, per_electron_config=REPLAY_CONFIG, **kwargs)

    monkeypatch.setattr(runner.case_driver, "simulate_trajectories", batched)
    off = runner._transport_case(case, transport_core="per-electron")
    reports = []
    token = runner._TRANSPORT_PROGRESS.set(lambda done, total: reports.append((done, total)))
    try:
        on = runner._transport_case(case, transport_core="per-electron")
    finally:
        runner._TRANSPORT_PROGRESS.reset(token)
    assert len(reports) >= 2
    assert reports[-1][0] == reports[-1][1]
    for key in ("r_mid", "v_hat", "L_ang", "E_keV", "t_ang", "elec_id"):
        np.testing.assert_array_equal(on["segs"][key], off["segs"][key])


def test_real_single_case_transport_advances_terminal_and_activity(monkeypatch, capsys, case):
    real = runner.simulate_trajectories

    def batched(*args, **kwargs):
        kwargs.update(transport_core="per-electron", per_electron_config=REPLAY_CONFIG)
        return real(*args, **kwargs)

    monkeypatch.setattr(runner.case_driver, "simulate_trajectories", batched)
    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    activity = []
    runner.run_cases([case], max_workers=0, transport_only=True, on_activity=activity.append)
    counts = [e["transport_electrons_done"] for e in activity if "transport_electrons_done" in e]
    assert len(counts) >= 2
    assert all(b > a for a, b in zip(counts, counts[1:], strict=False))
    assert counts[-1] == case["Ne"]
    output = capsys.readouterr()
    assert "histories" in output.err
    assert output.out == ""


# ---- run_cases wiring --------------------------------------------------------


def _fake_transport(batches):
    """A transport that reports ``batches`` through the installed sink."""

    def transport(case, record_timing=False, **_kwargs):
        sink = runner._TRANSPORT_PROGRESS.get()
        for done, total in batches:
            if sink is not None:
                sink(done, total)
        return

    return transport


def _run(monkeypatch, batches, **kwargs):
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    monkeypatch.setattr(scheduling, "_transport_case", _fake_transport(batches))
    return runner.run_cases([{"name": "c0", "Ne": 6}], max_workers=0, transport_only=True, **kwargs)


@pytest.mark.parametrize("missing_widget", [False, True])
def test_multi_batch_case_shows_a_nested_electron_bar(monkeypatch, capsys, missing_widget):
    def unavailable(**_kwargs):
        raise ImportError("ipywidgets unavailable")

    if missing_widget:
        monkeypatch.setattr("tqdm.auto.tqdm", unavailable)
    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    _run(monkeypatch, [(2, 6), (4, 6), (6, 6)])
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "mixed cases" in stderr and "1/1" in stderr
    assert "histories" in stderr and "33%" in stderr


def test_history_bar_opens_at_completed_count_on_each_pass(monkeypatch, capsys):
    # No time elapses between the first batch and the next slow one starting.
    monkeypatch.setattr("tqdm.std.time", lambda: 0.0)
    sink = scheduling._TransportProgress(True, None)
    try:
        sink(4, 8)
        assert "50%" in capsys.readouterr().err
        sink(2, 8)  # retry with the same target
        assert "25%" in capsys.readouterr().err
        sink(3, 5)  # a new target, without rewinding the count
        assert "60%" in capsys.readouterr().err
        sink.transport_pass("scoring")
        sink(4, 5)
        frame = capsys.readouterr().err
        assert "scoring" in frame and "80%" in frame
        sink.finish_transport(4, 4)
        assert "histories" not in capsys.readouterr().err
    finally:
        sink.close()


def test_case_bar_shows_slow_completions_after_a_fast_burst(monkeypatch, capsys):
    now = 0.0

    def transport(case, **_kwargs):
        nonlocal now
        now += case["duration"]

    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    monkeypatch.setattr("tqdm.std.time", lambda: now)
    monkeypatch.setattr(scheduling, "_transport_case", transport)
    cases = [{"name": f"c{i}", "duration": 0.011 if i < 10 else 1.0} for i in range(14)]
    runner.run_cases(cases, max_workers=0, engine="cpu", transport_only=True)
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "9/14" not in stderr  # the time throttle still applies
    assert all(f"{done}/14" in stderr for done in range(10, 15))
    assert "case/s" in stderr


@pytest.mark.parametrize(
    ("batches", "progress", "dashboard"),
    [
        ([(6, 6)], True, None),  # single batch
        ([(2, 6), (6, 6)], False, None),  # progress off
        ([(2, 6), (6, 6)], True, "1"),  # local dashboard owns the terminal
    ],
)
def test_no_electron_bar_when_not_wanted(monkeypatch, capsys, batches, progress, dashboard):
    if dashboard is None:
        monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    else:
        monkeypatch.setenv("PYRITE_LOCAL_DASHBOARD", dashboard)
    _run(monkeypatch, batches, progress=progress)
    stdout, stderr = capsys.readouterr()
    assert stdout == ""
    assert "histories" not in stderr
    if not progress or dashboard:
        assert stderr == ""


def test_progress_false_without_listeners_installs_no_sink(monkeypatch):
    seen = []

    def transport(case, record_timing=False, **_kwargs):
        seen.append(runner._TRANSPORT_PROGRESS.get())

    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    monkeypatch.setattr(scheduling, "_transport_case", transport)
    runner.run_cases([{"name": "c0"}], max_workers=0, transport_only=True, progress=False)
    assert seen == [None]
    assert runner._TRANSPORT_PROGRESS.get() is None


def test_activity_carries_throttled_electron_counts(monkeypatch):
    # A frozen clock: only a pass's first and final batches pass the throttle.
    monkeypatch.setattr(scheduling, "perf_counter", lambda: 0.0)
    activity = []
    batches = [(2, 6), (4, 6), (6, 6), (1, 3), (3, 3)]  # two passes (cascade)
    _run(monkeypatch, batches, progress=False, on_activity=activity.append)
    electron = [
        (e["transport_electrons_done"], e["transport_electrons_total"])
        for e in activity
        if "transport_electrons_done" in e
    ]
    assert electron == [(2, 6), (6, 6), (1, 3), (3, 3)]
    assert all(e["phase"] == "serial_case" and e["case_index"] == 0 for e in activity[1:-1])
    assert "transport_electrons_done" not in activity[-1]  # idle clears it


def test_electron_activity_updates_after_throttle_interval(monkeypatch):
    clock = iter([0.0, 0.5, 1.0, 1.2])
    monkeypatch.setattr(scheduling, "perf_counter", lambda: next(clock))
    activity = []

    def report(done, total):
        activity.append((done, total, sink.eta_seconds))

    sink = scheduling._TransportProgress(False, report)
    for done in (2, 4, 6, 8):
        sink(done, 8)
    assert activity == [(2, 8, None), (6, 8, 0.5), (8, 8, None)]


def test_transport_error_closes_bar_and_restores_sink(monkeypatch):
    closed = []

    class Bar:
        n = 0

        def update(self, delta):
            self.n += delta

        def close(self):
            closed.append(True)

    def fail(case, **kwargs):
        runner._TRANSPORT_PROGRESS.get()(2, 6)
        raise RuntimeError("transport failed")

    monkeypatch.delenv("PYRITE_LOCAL_DASHBOARD", raising=False)
    monkeypatch.setattr(scheduling, "_progress_bar", lambda **kwargs: kwargs.get("iterable", Bar()))
    monkeypatch.setattr(scheduling, "_transport_case", fail)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    with pytest.raises(RuntimeError, match="transport failed"):
        runner.run_cases([{"name": "c0"}], max_workers=0, transport_only=True)
    assert closed == [True]
    assert runner._TRANSPORT_PROGRESS.get() is None


def test_each_multibatch_pass_gets_a_bar_but_single_batch_passes_do_not(monkeypatch):
    closed = []

    class Bar:
        def __init__(self, *, total, initial=0, **_kwargs):
            self.n = initial
            self.total = total

        def update(self, delta):
            self.n += delta

        def close(self):
            # tqdm.notebook keeps an error widget for any unfinished target.
            closed.append((self.n, self.total))

    monkeypatch.setattr(scheduling, "_progress_bar", Bar)
    sink = scheduling._TransportProgress(True, None)
    for done, total in [(2, 6), (6, 6), (1, 1), (1, 3), (3, 3)]:
        sink(done, total)
    sink(4, 10)
    sink(2, 10)  # retry
    sink.finish_transport(2, 2)  # adaptive stop
    assert closed == [(6, 6), (3, 3), (4, 4), (2, 2)]


def test_fast_chunk_boundaries_and_realized_stop_bypass_throttle(monkeypatch):
    monkeypatch.setattr(scheduling, "perf_counter", lambda: 0.0)
    events = []
    sink = scheduling._TransportProgress(
        False,
        lambda done, total: events.append((done, total)),
        on_complete=lambda: events.append("spectrum"),
    )
    sink(2, 100)
    sink(4, 100)
    sink.boundary(6, 100)
    sink(8, 100)
    sink.boundary(12, 100)
    # The stopping rule retained a prefix of the last chunk.
    sink.finish_transport(11, 11)
    assert events == [(2, 100), (6, 100), (12, 100), (11, 11), "spectrum"]


def test_block_boundaries_report_and_spectrum_starts_before_grid_resolution(monkeypatch, case):
    monkeypatch.setattr(scheduling, "perf_counter", lambda: 0.0)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    activity = []
    real_transport = runner._transport_case
    real_inputs = runner.case_driver.case_spectrum_inputs

    def blocked(case, *args, **kwargs):
        kwargs.update(block_electrons=5, transport_core="per-electron")
        return real_transport(case, *args, **kwargs)

    def inputs(*args, **kwargs):
        assert activity[-1]["phase"] == "spectrum"
        assert "transport_electrons_done" not in activity[-1]
        return real_inputs(*args, **kwargs)

    monkeypatch.setattr(scheduling, "_transport_case", blocked)
    monkeypatch.setattr(runner.case_driver, "case_spectrum_inputs", inputs)
    # The regular serial CPU route uses run_case, whose transport dispatch is
    # late-bound through runner, rather than scheduling's transport-only seam.
    monkeypatch.setattr(runner, "_transport_case", blocked)
    runner.run_cases([case], max_workers=0, progress=False, on_activity=activity.append)
    done = [e["transport_electrons_done"] for e in activity if "transport_electrons_done" in e]
    assert all(boundary in done for boundary in (5, 10, 12))
    assert done[-1] == 12
    assert [event["activity_stage"] for event in activity if "activity_stage" in event] == [
        "grid preparation",
        "setup",
        "lines",
        "characteristic",
        "brem",
        "diffracted brem",
        "reduction",
    ]


def test_adaptive_stop_reports_realized_count_before_spectrum(monkeypatch, case):
    from pyrite.montecarlo.runner import independent
    from pyrite.montecarlo.runner.adaptive import AdaptiveSettings, StoppingMonitor

    set_chunk_floor(monkeypatch, 7)
    settings = AdaptiveSettings(
        target_rse=0.1,
        min_histories=8,
        max_histories=30,
        observables=("cxr",),
        min_effective_histories=0.0,
        max_history_share=1.0,
        max_variance_of_variance=1.0,
        stability_checks=0,
    )
    # A constant monitor signal gives a deterministic stop inside chunk [7, 14).
    monkeypatch.setattr(
        independent,
        "case_stopping_monitor",
        lambda _case, policy, **kwargs: StoppingMonitor(
            policy, lambda start, stop, _block: {"cxr": np.ones(stop - start)}, **kwargs
        ),
    )
    monkeypatch.setattr(scheduling, "perf_counter", lambda: 0.0)
    monkeypatch.setattr(runner._RESOURCE_POLICY, "gpu", False)
    activity = []
    outputs = runner.run_cases(
        [{**case, "adaptive_precision": settings.to_dict()}],
        max_workers=0,
        progress=False,
        on_activity=activity.append,
    )
    assert outputs[0]["adaptive_sampling"]["realized_electrons"] == 8
    counts = [
        (e["transport_electrons_done"], e["transport_electrons_total"])
        for e in activity
        if "transport_electrons_done" in e
    ]
    assert (7, 30) in counts
    assert counts[-1] == (8, 8)
    assert activity[-2]["phase"] == "spectrum"
    # One monitored pass, no energy spread: no replay to name.
    passes = {
        (e["transport_pass"], e["transport_pass_index"])
        for e in activity
        if "transport_electrons_done" in e
    }
    assert passes == {("stopping", 1)}
    assert "transport_pass" not in activity[-2]


def test_announced_passes_number_and_label_each_report(monkeypatch):
    monkeypatch.setattr(scheduling, "perf_counter", lambda: 0.0)
    events = []
    sink = scheduling._TransportProgress(
        False, lambda done, total: events.append(sink.pass_fields())
    )
    sink(1, 10)  # unannounced (fixed-count) transport carries no pass
    token = runner._TRANSPORT_PROGRESS.set(sink)
    try:
        for label in ("stopping", "grid", "scoring"):
            runner._announce_transport_pass(label)
            sink(1, 10)
    finally:
        runner._TRANSPORT_PROGRESS.reset(token)
    runner._announce_transport_pass("scoring")  # no sink installed: a no-op
    assert events == [
        {},
        {"transport_pass": "stopping", "transport_pass_index": 1},
        {"transport_pass": "grid", "transport_pass_index": 2},
        {"transport_pass": "scoring", "transport_pass_index": 3},
    ]


def test_transport_only_reports_timing_without_delivering_rows(case):
    updates = []
    delivered = []
    results = runner.run_cases(
        [case],
        max_workers=0,
        engine="cpu",
        transport_only=True,
        progress=False,
        on_timing=updates.append,
        callback=lambda _index, _case, result: delivered.append(result),
    )
    assert results == delivered == [None]
    (update,) = updates
    assert update["transport_histories"] == max(case["Ne"], case["Ne_brem"])
    assert update["transport_seconds"] > 0
    assert update["spectrum_seconds"] is None
