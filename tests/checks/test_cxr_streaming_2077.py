"""Fixed-seed sampling and continuation contracts for the CPU CXR probe."""

import numpy as np
import pytest

from checks import cxr_streaming_2077 as stream
from pyrite.montecarlo.transport.events import EVENT_SUBSTEP


def _rows(size):
    return dict(
        Ne=1,
        L_ang=np.ones(size),
        flight_id=np.arange(size),
        substep_id=np.zeros(size, dtype=int),
        event_kind=np.zeros(size, dtype=int),
    )


def _pilot(rows, directions, omega):
    return rows["L_ang"][:, None] * (1 + directions[:, 2]) * omega


@pytest.mark.parametrize("light", [0.0, 2.0])
def test_mixture_pair_frequencies_and_dark_support(monkeypatch, light):
    monkeypatch.setattr(stream.flight, "pilot_weights", _pilot)
    rows = _rows(5)
    rows["L_ang"][:] = (0, 0, light, 2 * light, light)
    directions = np.array([[0, 0, -1.0], [0, 0, 1.0]])
    omega = np.array([1.0, 3.0])
    count = 4096
    slots, pairs, _ = stream.replay([rows], [2077], directions, omega, count, 0)
    # Exercise the first-positive replacement after a dark full block as well.
    schema = {k: v for k, v in rows.items() if k != "Ne"}
    lane = stream.Lane({"Ne": 1}, schema, directions, omega, 2077, count, 0, block_size=2)
    lane.push(schema)
    other, draws = lane.finish()

    uniform = np.broadcast_to(np.array([0.05, 0.15]), (5, 2))
    expected = uniform.copy()
    if light:
        expected *= 0.1
        expected[2:, 1] += 0.9 * np.array([0.25, 0.5, 0.25])
    for retained, j, q in [(slots, *pairs[1:3]), (other, *draws[:2])]:
        i = retained["flight_id"]
        np.testing.assert_allclose(q, expected[i, j], rtol=1e-14)
        observed = np.bincount(2 * i + j, minlength=10).reshape(5, 2) / count
        assert np.all(abs(observed - expected) < 6 * np.sqrt(expected * (1 - expected) / count))


def test_forced_yields_and_interleaved_primaries_preserve_draws(monkeypatch):
    monkeypatch.setattr(stream.flight, "pilot_weights", _pilot)
    histories = [_rows(41), _rows(63)]
    histories[0]["L_ang"][::3] = 2
    d, omega = stream.flight.sphere(2)
    for count in (48, 192):
        slots, pairs, lanes = stream.replay(histories, [421, 422], d, omega, count, 9)
        actual, other, replayed = stream.replay(
            histories, [421, 422], d, omega, count, 9, quantum=1, reverse=True
        )
        assert all(lane.array_bytes == lanes[0].array_bytes for lane in (*lanes, *replayed))
        assert [lane.seen for lane in replayed] == [41, 63]
        assert all(lane.fill == 0 for lane in replayed)
        reordered, picks, _ = stream.replay(histories[::-1], [422, 421], d, omega, count, 9)
        for key in ("flight_id", "L_ang"):
            np.testing.assert_array_equal(slots[key], actual[key])
            np.testing.assert_array_equal(slots[key], np.roll(reordered[key], count))
        for expected, received, swapped in zip(pairs[1:], other[1:], picks[1:], strict=True):
            np.testing.assert_array_equal(expected, received)
            np.testing.assert_array_equal(expected, np.roll(swapped, count))


def test_refuses_substeps_gaps_repeated_rows_and_repeated_finish(monkeypatch):
    monkeypatch.setattr(stream.flight, "pilot_weights", _pilot)
    rows = _rows(2)
    schema = {k: v for k, v in rows.items() if k != "Ne"}
    d, omega = stream.flight.sphere(2)
    lane = stream.Lane({"Ne": 1}, schema, d, omega, 421, 48, 9)
    for patch in (
        {"flight_id": [0, 2]},
        {"substep_id": np.array([0, 1])},
        {"event_kind": np.array([0, EVENT_SUBSTEP])},
    ):
        with pytest.raises(ValueError, match="complete unsplit"):
            lane.push(schema | patch)
    lane.push(schema)
    with pytest.raises(ValueError, match="consecutive"):
        lane.push(schema)
    lane.finish()
    with pytest.raises(ValueError, match="open lane"):
        lane.finish()


def test_batched_pilot_matches_per_lane_flushes(monkeypatch):
    calls = []

    def pilot(rows, directions, omega):
        calls.append(len(rows["flight_id"]))
        return _pilot(rows, directions, omega)

    monkeypatch.setattr(stream.flight, "pilot_weights", pilot)
    histories = [_rows(41), _rows(63), _rows(5)]
    histories[0]["L_ang"][::3] = 2
    histories[2]["L_ang"][:] = 0
    d, omega = stream.flight.sphere(2)
    seeds = [421, 422, 423]
    expected = stream.replay(histories, seeds, d, omega, 48, 9, batched=False)
    per_lane = len(calls)
    calls.clear()
    for quantum, reverse in ((16, False), (1, True), (7, False)):
        actual = stream.replay(histories, seeds, d, omega, 48, 9, quantum=quantum, reverse=reverse)
        for key in ("flight_id", "L_ang"):
            np.testing.assert_array_equal(expected[0][key], actual[0][key])
        for before, after in zip(expected[1], actual[1], strict=True):
            np.testing.assert_array_equal(before, after)
        assert [lane.seen for lane in actual[2]] == [41, 63, 5]
        assert all(lane.closed for lane in actual[2])
    assert per_lane == 3 + 4 + 1  # ceil(n / 16) blocks per lane
    assert sum(calls) == 3 * (41 + 63 + 5)
    assert len(calls) < 3 * per_lane
