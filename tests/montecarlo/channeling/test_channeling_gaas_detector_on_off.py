"""Unmocked channeling on/off detector yields against measured GaAs shapes (#1198).

The production runner transports 400 keV electrons through GaAs with and
without the planar zone and scores ``spec_characteristic`` at 155 deg. The
wedge-averaged on/off K/L shape against tilt is compared with Nuchter & Sigle,
Philos. Mag. A 71, 165 (1995), Fig. 6, with one free scale per ratio; see
``checks/channeling_gaas_detector_on_off.py``.

The criterion is that of ``test_channeling_gaas_systematic_row.py``: ``chi^2``
per point <= 1.5. The channeling-off shape is flat in tilt and must fail it.
Cross-element ratios are a recorded discrepancy (#1178), not asserted here:
their ``chi^2`` depends on the coarse tilt set used to keep this test short.

Validation: cr-channeling-detector-components
"""

import runpy
from pathlib import Path

import numpy as np
import pytest

CHECK = Path(__file__).resolve().parents[3] / "checks/channeling_gaas_detector_on_off.py"
TILTS = np.array([0.0, 0.25, 0.375, 0.5, 0.625, 1.0, 1.625])


@pytest.mark.parametrize(("xi", "channeling"), [(0.0, False), (0.625, True)])
def test_limited_scoring_keeps_characteristic_inputs(xi, channeling):
    check = runpy.run_path(str(CHECK))
    depth = float(check["wedge_nodes"](3)[0][1])
    build = check["build_case"]
    full = build(xi, depth, channeling=channeling, histories=40)
    limited = build(xi, depth, channeling=channeling, histories=40, limit_unused_scoring=True)
    for key in ("dtheta_obs_rad", "domega_sr"):
        assert full.pop(key) > 0
        assert limited.pop(key) == 0
    if not channeling:
        assert full.pop("reflection_selection")["automatic"]
    np.testing.assert_equal(limited, full)


@pytest.mark.slow
def test_on_off_k_to_l_shapes_match_measurement():
    check = runpy.run_path(str(CHECK))
    yields = check["on_off_ratios"](TILTS, order=3, histories=40, limit_unused_scoring=True)
    assert np.isfinite(yields).all()
    ratios = check["compare"](TILTS, yields)
    for name in ("Ga-K/Ga-L", "As-K/As-L"):
        row = ratios[name]
        assert row["chi2_per_point"] <= 1.5, (name, row)
        assert row["flat_chi2_per_point"] > 1.5, (name, row)
        assert TILTS[np.argmin(row["curve"])] == 0.625, (name, row)
