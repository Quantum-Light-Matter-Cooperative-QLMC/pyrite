"""Offline paired observables on the fixed #1535 pilot grid."""

import numpy as np
import pytest

from checks.orientation_observables_1535 import GRID, analyze, observables
from pyrite.detectors.eaglexo_response import get_response


def test_windows_and_charge_use_bin_means():
    spec = np.zeros_like(GRID)
    spec[GRID == 2200] = 1
    spec[GRID == 2220] = 3
    spec[GRID == 2750] = 100
    spec[GRID == 4930] = 0.25
    values = observables(spec, 300)
    assert values["main_yield"] == 40
    assert values["main_centroid_eV"] == pytest.approx(2215)
    assert values["main_rms_eV"] == pytest.approx(np.sqrt(75))
    assert values["weak_yield"] == 2.5
    assert values["eagle_charge_e"] == pytest.approx(get_response(GRID).integrated_charge(spec))


def test_full_endpoint_bins_and_empty_window():
    spec = np.ones_like(GRID)
    response = get_response(GRID)
    edge = response.charge_density(spec)[[0, -1]].sum() * 5
    assert observables(spec, 30)["eagle_charge_e"] == pytest.approx(
        response.integrated_charge(spec) + edge
    )
    spec[GRID >= 1700] = 0
    with pytest.raises(ValueError, match="empty weak"):
        observables(spec, 30)


def test_seed_pairing_and_missing_arm():
    rows = []
    for arm in ("analog", "roulette", "split", "combined"):
        for seed in [17, 18] if arm == "analog" else [18, 17]:
            spec = np.ones_like(GRID) * (seed + (arm == "split"))
            rows.append(
                dict(arm=arm, seed=seed, seconds=1, spectrum=spec, yield_band=spec.sum() * 10)
            )
    config = dict(energy_keV=30, first_seed=17, seeds=2)
    payload = dict(config=config, rows=rows, warmup_seed=0)
    result = analyze(payload)
    assert result["split"]["main_yield"]["paired_se"] == 0
    assert result["split"]["main_yield"]["projected_gain"] == 1
    rows[-1] = rows[-2]
    with pytest.raises(ValueError, match="seed"):
        analyze(payload)
