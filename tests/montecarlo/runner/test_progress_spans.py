"""Nested in-stage progress spans and their public events (#1955)."""

import pytest

from pyrite._simulation_progress import SimulationProgress, stages_completed_before
from pyrite.montecarlo import progress_spans as spans


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 1.0  # every report is past the rate limit
        return self.now


def _root(events, interval=0.5):
    return spans.StageProgress(
        lambda stage, fraction, detail: events.append((stage, fraction, detail)),
        interval=interval,
        clock=_Clock(),
    )


def test_helpers_are_inert_without_a_root():
    assert not spans.active()
    assert spans.active_root() is None
    progress = spans.steps(3, "rows")
    with progress.item(0), spans.share(0.0, 0.5, "label"):
        progress.tick(1)
    assert spans.weighted_ticks([1.0, 2.0], "rectangles") is None


def test_nested_items_compose_fractions_and_detail():
    events = []
    root = _root(events)
    with spans.install(root):
        root.begin("lines")
        passes = spans.steps(2, "pass")
        for index in range(2):
            with passes.item(index):
                with spans.share(0.0, 0.4):
                    rows = spans.steps(4, "rows")
                    for row in range(4):
                        with rows.item(row):
                            pass
                with spans.share(0.4, 1.0, "bin reduction"):
                    tick = spans.weighted_ticks([1.0, 3.0], "rectangles")
                    tick(1)
                    tick(2)
    assert events[0] == ("lines", 0.0, None)
    fractions = [fraction for _, fraction, _ in events]
    assert fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(1.0)
    # First pass: four rows fill 0.4 of its half; a quarter of the flush is 0.6 + 0.15.
    assert (
        "lines",
        pytest.approx(0.5 * 0.4),
        "pass 1/2 · rows 4/4",
    ) in events
    assert (
        "lines",
        pytest.approx(0.5 * (0.4 + 0.6 * 0.25)),
        "pass 1/2 · bin reduction · rectangles 1/2",
    ) in events
    assert not spans.active()


def test_reports_are_monotone_bounded_and_rate_limited():
    events = []
    clock = iter([0.0, 0.05, 0.2, 0.25, 0.4])
    root = spans.StageProgress(
        lambda *event: events.append(event), interval=0.1, clock=lambda: next(clock)
    )
    root.begin("brem")  # t = 0
    root.report(0.5, None)  # t = 0.05: throttled, but remembered
    root.report(0.2, None)  # t = 0.2: never moves backwards
    root.report(2.0, None)  # t = 0.25: throttled, clamped to 1
    root.report(0.9, None)  # t = 0.4
    assert events == [("brem", 0.0, None), ("brem", 0.5, None), ("brem", 1.0, None)]
    root.end()
    root.report(0.3, None)  # outside a stage: dropped
    assert len(events) == 3


def test_a_failed_item_reports_no_completion():
    events = []
    root = _root(events)
    with spans.install(root):
        root.begin("lines")
        progress = spans.steps(2, "rows")
        with pytest.raises(RuntimeError), progress.item(0):
            raise RuntimeError
    assert events == [("lines", 0.0, None)]


def test_zero_width_share_silences_nested_work():
    events = []
    root = _root(events)
    with spans.install(root):
        root.begin("lines")
        with spans.share(0.0, 0.0):
            spans.steps(1, "rows").tick(1)
    assert [fraction for _, fraction, _ in events] == [0.0, 0.0, 0.0]


def test_public_event_fractions():
    stages = ("lines", "characteristic", "brem")
    assert stages_completed_before("setup", stages) == 0
    assert stages_completed_before("brem", stages) == 2
    assert stages_completed_before("reduction", stages) == 3
    assert stages_completed_before("block scoring", stages) == 0

    transport = SimulationProgress("transport", "electrons", 5, 10)
    assert transport.run_fraction == pytest.approx(0.05)
    lines_half = SimulationProgress("spectrum", "lines", 0, 3, 0.5)
    lines_done = SimulationProgress("spectrum", "lines", 1, 3)
    brem_start = SimulationProgress("spectrum", "brem", 2, 3, 0.0)
    assert 0.1 < lines_half.run_fraction < lines_done.run_fraction <= brem_start.run_fraction
    assert SimulationProgress("spectrum", "reduction", 3, 3, 1.0).run_fraction == pytest.approx(1.0)
    assert SimulationProgress("spectrum", "block scoring", 0, 3, 0.5).run_fraction is None


def test_tracked_calls_are_items_and_inert_without_a_root():
    def double(value):
        return 2 * value

    assert spans.tracked(double, 3, "rows") is double
    events = []
    root = _root(events)
    with spans.install(root):
        root.begin("lines")
        rows = spans.tracked(double, 2, "rows")
        assert [rows(1), rows(2), rows(3)] == [2, 4, 6]  # an extra call shares the last item
    assert [detail for _, _, detail in events[1:]] == ["rows 1/2", "rows 2/2", "rows 2/2"]
    assert events[-1][1] == pytest.approx(1.0)


def test_a_single_item_adds_no_position():
    events = []
    root = _root(events)
    with spans.install(root):
        root.begin("lines")
        with spans.steps(1, "line spectra").item(0):
            spans.steps(2, "rows").tick(1)
    assert [detail for _, _, detail in events[1:]] == ["rows 1/2", None]
