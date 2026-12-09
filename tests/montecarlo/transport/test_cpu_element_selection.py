"""Seeded CPU-core element selection on a three-element layer.

The cores stop the cumulative element scan at ``n_el - 1`` and fall back to the
last element. Each element has its own angular law, so a different pick changes
the scattered direction and the later history. The SR pins predate the shortcut
and factored SR rate (#1877). The ELSEPA pins use geometric energy interpolation
(#1426). Segment counts are exact and sums are compared at ``RTOL``.
"""

import numpy as np
import pytest

from pyrite.montecarlo.transport import TransportLUTConfig
from pyrite.montecarlo.transport import _simulate_trajectories as simulate

RTOL = 1e-9
LAYERS = [(0.0, 3.0e4, [("Mo", 0.0186), ("Se", 0.0372), ("O", 0.0441)])]

# (core, elastic model, LUT) -> (segments, sum v_x, sum |v|, sum E [keV], sum L [A]).
# The LUT interpolates the rates, so it has its own pins.
PINS = {
    ("lockstep", "sr", False): (
        13847,
        617.3237581339246,
        20654.36854414658,
        239982.96835221635,
        645592.0395916007,
    ),
    ("lockstep", "sr", True): (
        13847,
        617.3236498463209,
        20654.368608791956,
        239982.99631177477,
        645591.8624089282,
    ),
    ("per-electron", "sr", False): (
        13871,
        56.224915353355414,
        20616.907479668156,
        240293.240595698,
        653185.4999543978,
    ),
    ("per-electron", "sr", True): (
        13871,
        56.22477431656358,
        20616.90758646493,
        240293.26938467438,
        653185.3416231767,
    ),
    ("lockstep", "elsepa", False): (
        13911,
        127.20538174619665,
        20835.927602548378,
        253065.67482355546,
        658811.8409061274,
    ),
    ("per-electron", "elsepa", False): (
        13326,
        57.624014478768515,
        19765.61086836657,
        242595.42070425957,
        632291.3765009306,
    ),
}


@pytest.mark.slow  # Cold compilation of each CPU core variant exceeds five seconds.
@pytest.mark.parametrize(("core", "model", "lut"), list(PINS))
def test_three_element_selection_matches_seeded_baseline(core, model, lut):
    out = simulate(
        E0_keV=30.0,
        Ne=24,
        seed=11,
        thickness_ang=3.0e4,
        element="Si",
        n_atoms_per_ang3=0.04996,
        transport_core=core,
        energy_model="midpoint",
        radiative_model="uncoupled",
        layers=LAYERS,
        elastic_model=model,
        transport_lut_config=TransportLUTConfig(enabled=lut),
    )
    v = np.asarray(out["v_hat"])
    got = (
        len(out["E_keV"]),
        v[:, 0].sum(),
        np.abs(v).sum(),
        np.asarray(out["E_keV"]).sum(),
        np.asarray(out["L_ang"]).sum(),
    )
    expected = PINS[core, model, lut]
    assert got[0] == expected[0]
    np.testing.assert_allclose(got[1:], expected[1:], rtol=RTOL, atol=1e-9)
