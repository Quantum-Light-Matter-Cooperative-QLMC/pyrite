"""Regression anchors for the hard-brem replay screen's root accounting."""

import runpy
from pathlib import Path

import numpy as np
import pytest

from pyrite.montecarlo.transport.events import EVENT_ELASTIC, EVENT_EXIT_BOTTOM, EVENT_SUBSTEP

_CHECK = Path(__file__).resolve().parents[2] / "checks/hard_brem_suffix_1902.py"
_SCREEN = runpy.run_path(str(_CHECK))


def test_first_elastic_endpoint_keeps_prefix_and_missing_roots():
    rows = {
        "Ne": 4,
        "electron_id": np.array([0, 0, 0, 0, 1, 3, 3]),
        "event_kind": np.array(
            [
                EVENT_SUBSTEP,
                EVENT_ELASTIC,
                EVENT_ELASTIC,
                EVENT_EXIT_BOTTOM,
                EVENT_EXIT_BOTTOM,
                EVENT_ELASTIC,
                EVENT_EXIT_BOTTOM,
            ]
        ),
        "E_end_keV": np.array([15, 14, 13, 12, 11, 10, 9]),
        "L_ang": np.arange(7, dtype=float) + 1.0,
    }
    roots, events = _SCREEN["first_collisions"](rows, 11.0)
    np.testing.assert_array_equal(roots, [0])
    np.testing.assert_array_equal(events, [1])
    pre, post = _SCREEN["split_rows"](rows, roots, events)
    np.testing.assert_array_equal(pre["L_ang"], [1, 2, 5, 6, 7])
    np.testing.assert_array_equal(post["L_ang"], [3, 4])
    assert pre["Ne"] == post["Ne"] == 4


def test_missing_outgoing_state_fails_closed():
    rows = {
        "electron_id": np.array([0, 1]),
        "event_kind": np.array([EVENT_ELASTIC, EVENT_EXIT_BOTTOM]),
        "E_end_keV": np.array([15, 15]),
    }
    with pytest.raises(RuntimeError, match="no outgoing"):
        _SCREEN["first_collisions"](rows, 11.0)


def test_within_state_variance_includes_zero_mass_untriggered_roots():
    prefix = np.array([1.0, 2.0, 3.0, 0.0])
    suffix = np.array([4.0, 4.0, 0.0, 0.0])
    triggered = np.array([True, True, False, False])
    replays = np.array([[2.0, 6.0, 2.0, 6.0], [4.0, 4.0, 4.0, 4.0], [0.0] * 4, [0.0] * 4])
    report = _SCREEN["summarize"](prefix, suffix, triggered, replays, 1.0, np.ones(4))
    assert report["trigger_fraction"] == 0.5
    assert report["before_trigger_yield_fraction"] == pytest.approx(6 / 14)
    assert report["within_state_variance"] == pytest.approx(4 / 3)
    assert report["between_prefix_and_outgoing_state_variance"] == pytest.approx(20 / 3)
    assert report["replay_minus_analog_mean"] == 0.0
    assert report["equal_weight"]["4"]["projected_fom_ratio"] == pytest.approx(0.25)
