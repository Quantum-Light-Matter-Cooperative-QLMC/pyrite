"""The #379 reference and #1533 screen use different detector angles."""

import math
import sys

import pytest

from checks import detector_cone_acceptance_379 as acceptance
from checks import detector_cone_fom_379 as fom
from pyrite.montecarlo.runner._case_geometry import cone_geometry


@pytest.mark.parametrize("driver,mode", [(acceptance, ["adaptive"]), (fom, [])])
@pytest.mark.parametrize("flags,angle", [([], 90), (["--detector-deg", "15"], 15)])
def test_detector_angle_is_independent_of_sample_tilt(monkeypatch, driver, mode, flags, angle):
    monkeypatch.setattr(sys, "argv", ["check", *mode, *flags, "--out", "unused"])
    args = driver.parse_args()
    for split in (False, True):
        case = driver.build(args, ne=2, seed=1533, split=split)
        assert (case["tilt_deg"], case["tilt_azim_deg"]) == (10, 100)
        assert cone_geometry(case)[1] == pytest.approx(math.radians(angle))
        assert ("cone_split" in case) is split
