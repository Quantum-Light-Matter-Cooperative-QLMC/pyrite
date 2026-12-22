"""The #1851 automatic arm must reach the same transport path as #1533."""

import numpy as np
import pytest

from checks.detector_cone_grid_1851 import compare
from checks.detector_cone_pilot_1851 import schedule, setup
from pyrite.montecarlo.runner.transport_options import split_transport_kwargs


@pytest.mark.parametrize("cell", range(6))
def test_automatic_arm_and_fixed_control(cell):
    i, obs, widths, seeds, n = schedule("auto", cell * 16)
    assert i == cell and widths == [0, 8, "auto"]
    assert len(seeds) == 1
    auto, *_ = setup(i, obs, seeds[0], "auto", n)
    fixed, *_ = setup(i, obs, seeds[0], 8, n)
    assert auto["cone_split"]["cone_factor"] is auto["cone_split"]["target_weight"] is None
    policy = split_transport_kwargs(auto)["_cone_split"]
    control = split_transport_kwargs(fixed)["_cone_split"]
    assert control.target_weight == 3.125e-5
    assert policy.target_weight != control.target_weight
    assert policy.half_angle_rad / control.half_angle_rad == pytest.approx(
        6.697240183 / 8 if i < 3 else 1
    )


def test_disjoint_stages_and_paired_controls():
    seen = set()
    for stage, count in (("pilot", 12), ("fresh", 48), ("auto", 96)):
        for task in range(count):
            _, obs, widths, seeds, _ = schedule(stage, task)
            assert {0, 8} <= set(widths)
            for seed in seeds:
                assert (obs, seed) not in seen
                seen.add((obs, seed))
        with pytest.raises(ValueError, match="invalid stage"):
            schedule(stage, count)


def test_auto_compared_to_fixed_at_same_width():
    rows = {}
    for seed in range(8):
        for k, weight, wall in [(8, 3.125e-5, 2.0), ("auto", 1.21e-4, 1.0)]:
            record = dict(
                job="test",
                wall_s=wall,
                copies=1,
                killed=0,
                resolved_policy=dict(cone_factor=8, target_weight=weight),
            )
            rows[seed, k] = record, np.array([1.0, 2.0, 3.0])
    result = compare(rows, "auto", 8)
    assert result["gain90"] == pytest.approx([2, 2])
    assert result["yield90"] == pytest.approx([1, 1])
    assert result["candidate"]["resolved_policy"]["target_weight"] == 1.21e-4
    rows[7, "auto"][0]["resolved_policy"]["target_weight"] = 0.1
    with pytest.raises(ValueError, match="Inconsistent policy"):
        compare(rows, "auto", 8)
