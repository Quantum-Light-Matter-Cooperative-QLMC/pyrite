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


def test_stop_uses_common_targets_and_censors_unresolved_arms(monkeypatch):
    from checks import orientation_observables_1535 as obs

    def sample(base, arm, seed):
        scale = 0.01 if arm == "analog" else 1
        return dict(arm=arm, seed=seed, yield_band=10 + scale * (-1) ** seed, copies=0)

    monkeypatch.setattr(obs, "_sample", sample)
    data = obs.benchmark({}, 101, 20, {"yield_band": 0.2}, 16)
    assert len(data["arms"]["analog"]["rows"]) == 16
    assert data["arms"]["analog"]["reached"]
    for arm in ("combined", "roulette", "split"):
        result = data["arms"][arm]
        assert not result["reached"]
        assert result["metrics"]["yield_band"]["se"] == pytest.approx(1 / np.sqrt(19))
        assert [r["seed"] for r in result["rows"]] == list(range(101, 121))
        assert result["seconds"] > 0


@pytest.mark.parametrize("energy,minimum", [(30, 16), (5000, 64)])
def test_benchmark_seed_exclusion_and_targets(monkeypatch, tmp_path, energy, minimum):
    import json
    import sys

    from checks import orientation_observables_1535 as obs

    calls = []

    def measure(base, arm, seed, *, lines):
        assert lines == (energy == 30)
        calls.append((arm, seed))
        level = 1 + (-1) ** seed * 0.01
        return dict(
            arm=arm,
            seed=seed,
            yield_band=level * 1e-7,
            centroid_eV=level,
            rms_width_eV=level,
            spectrum=np.ones_like(GRID).tolist(),
            **({"002_yield": level} if lines else {}),
        )

    out = tmp_path / "result.json"
    monkeypatch.setattr(obs, "measure", measure)
    monkeypatch.setattr(obs, "scene", lambda *_: {"E0_keV": energy})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "test",
            "--benchmark",
            str(energy),
            "--sha",
            "test",
            "--out",
            str(out),
            "--cap",
            str(minimum + 1),
        ],
    )
    obs.main()
    data = json.loads(out.read_text())
    assert calls[:4] == [(arm, 0) for arm in obs.ARMS]
    if energy == 30:
        assert calls[4:12] == [("analog", seed) for seed in range(81, 89)]
        assert data["targets"]["002_yield"] == pytest.approx(0.02)
        assert "weak_rms_eV" in data["targets"]
        # Identical spectra leave charge constant. Zero SE cannot certify it.
        assert all(not a["reached"] for a in data["arms"].values())
    else:
        assert data["targets"] == {"yield_band": 1e-8}
        assert all(a["reached"] for a in data["arms"].values())
    for result in data["arms"].values():
        assert [r["seed"] for r in result["rows"]] == list(
            range(145, 145 + minimum + (energy == 30))
        )
