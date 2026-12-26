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


@pytest.mark.parametrize("energy,minimum,holdout", [(30, 16, 0), (5000, 64, 0), (5000, 64, 3)])
def test_benchmark_seed_exclusion_and_targets(monkeypatch, tmp_path, energy, minimum, holdout):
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
            *(["--holdout-seeds", str(holdout)] if holdout else []),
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
        if holdout:
            extra = result["continuation"]["rows"]
            assert [r["seed"] for r in extra] == list(range(209, 213))
            assert result["continuation"]["holdout_metrics"] == obs._precision(
                extra[-holdout:], data["targets"]
            )
        else:
            assert "continuation" not in result


def test_disjoint_confirmation_and_holdout():
    from checks.orientation_observables_1535 import stopping_audit

    # First two seeds agree, then a rare event breaks the apparent precision.
    rows = [dict(x=value, y=i % 2) for i, value in enumerate([1, 2, 1, 20, 8, 9])]
    targets = dict(x=1.0, y=0.5)
    report = stopping_audit(rows, targets, 2)
    assert report["first_crossing"] == 2
    assert report["first_loss"] == 4
    assert report["confirmed"] is False
    assert report["holdout"]["x"]["mean"] == 8.5
    assert report["first_drift"]["x"] == pytest.approx(7)
    assert report["confirmed_drift"] is None
    assert report["full"]["x"]["se"] > 1

    # Two individually quiet blocks can disagree when combined.
    rows[2:4] = [dict(x=10, y=0), dict(x=11, y=1)]
    assert not stopping_audit(rows, targets, 2)["confirmed"]
    # A late outlier in the independent holdout cannot change the decision.
    rows[2:4] = rows[:2]
    rows[-1]["x"] = 100
    report = stopping_audit(rows, targets, 2)
    assert report["confirmed"] is True
    assert report["confirmed_drift"]["x"] == pytest.approx(52.5)
    assert report["first_loss"] == 5
    assert report["holdout"]["x"]["se"] == pytest.approx(46)


def test_no_crossing_is_distinct_from_no_confirmation():
    from checks.orientation_observables_1535 import stopping_audit

    rows = [dict(x=1)] * 4 + [dict(x=2), dict(x=3)]
    report = stopping_audit(rows, {"x": 1}, 2)
    assert report["first_crossing"] is report["first_drift"] is report["first_loss"] is None
    assert not report["confirmed"]
    with pytest.raises(ValueError, match="holdout"):
        stopping_audit(rows[:-1], {"x": 1}, 2)
    with pytest.raises(ValueError, match="finite"):
        stopping_audit([*rows, dict(x=np.nan)], {"x": 1}, 2)


@pytest.mark.parametrize("energy,minimum", [(30, 16), (5000, 64)])
def test_replay_frozen_targets_on_paired_fixed_pilot(
    energy, minimum, tmp_path, monkeypatch, capsys
):
    import json
    import sys

    from checks import orientation_observables_1535 as obs

    hopg = energy == 30
    route = "joint" if hopg else "control"
    scene = dict(energy_keV=energy, route=route, histories=128)
    keys = ["centroid_eV", "rms_width_eV"]
    for label in ("basal", "nonbasal", "002", "004", "100", "101", "102"):
        keys.extend(f"{label}_{metric}" for metric in ("yield", "centroid_eV", "rms_eV"))

    # Small alternating changes in both intensity and shape. Reverse the
    # records so that a rare event at the last seed must stay in the holdout.
    def row(arm, seed):
        scale = 1 + 0.001 * (-1) ** seed
        spectrum = np.full_like(GRID, 1e-10)
        spectrum[GRID == 900] *= scale
        spectrum[GRID == 1800] *= scale
        if not hopg:
            # Only the band integral is targeted. The control window can be empty.
            spectrum[(GRID >= 3300) & (GRID < 4000)] = 0
        if seed == 1000 + 3 * minimum:
            spectrum *= 100
        return dict(
            arm=arm,
            seed=seed,
            seconds=1,
            spectrum=spectrum.tolist(),
            yield_band=float(10 * spectrum.sum()),
            **(dict.fromkeys(keys, scale) if hopg else {}),
        )

    calibration = []
    if hopg:
        for seed in range(81, 89):
            sample = row("analog", seed)
            sample.update(observables(sample["spectrum"], energy))
            calibration.append(sample)
    reference = dict(
        **scene, minimum=minimum, calibration=calibration, targets=obs._targets(calibration)
    )
    pilot = dict(
        config=dict(**scene, first_seed=1001, seeds=3 * minimum, lines=hopg),
        warmup_seed=0,
        rows=[row(a, s) for s in range(1000 + 3 * minimum, 1000, -1) for a in obs.ARMS],
    )
    stop = tmp_path / "stop.json"
    fixed = tmp_path / "fixed.json"
    stop.write_text(json.dumps(reference))
    fixed.write_text(json.dumps(pilot))
    monkeypatch.setattr(sys, "argv", ["test", "--stopping-targets", str(stop), str(fixed)])
    obs.main()
    result = json.loads(capsys.readouterr().out)["stopping"]
    assert len(result["targets"]) == (31 if hopg else 1)
    assert set(result["arms"]) == set(obs.ARMS)
    for audit in result["arms"].values():
        assert audit["first_crossing"] == minimum
        assert audit["confirmed"]
        assert audit["confirmed_loss"] == 3 * minimum
        assert audit["confirmed_drift"]["yield_band"] > 1
    pilot["config"]["first_seed"] = 81
    with pytest.raises(ValueError, match="fresh seeds"):
        obs.audit_pilot(pilot, reference)
    pilot["config"]["first_seed"] = 1001
    reference["targets"]["yield_band"] *= 2
    with pytest.raises(ValueError, match="calibration"):
        obs.audit_pilot(pilot, reference)


def test_timed_holdout_preserves_first_decision_and_exposes_later_loss(monkeypatch):
    from itertools import count

    from checks import orientation_observables_1535 as obs

    histories = {
        "analog": [1, 2, 1, 2, 11, 12],  # first loss in the holdout
        "roulette": [1, 2, 8, 2, 1, 2],  # loss before the cap
        "split": [1, 1, 1, 1, 2, 1],  # zero SE at cap, first pass too late
        "combined": [1, 3, 2, 2, 1, 3],  # first crossing exactly at the cap
    }

    def sample(base, arm, seed):
        return dict(seed=seed, arm=arm, x=histories[arm][seed - 145], y=seed % 2)

    monkeypatch.setattr(obs, "_sample", sample)
    monkeypatch.setattr(obs, "perf_counter", count().__next__)
    targets = dict(x=0.5, y=0.5)
    run = obs.benchmark({}, 145, 4, targets, 2, holdout_seeds=2)
    assert run["holdout_seeds"] == 2
    for arm, result in run["arms"].items():
        audit = result["continuation"]
        rows = result["rows"] + audit["rows"]
        assert [row["seed"] for row in rows] == list(range(145, 151))
        assert [row["x"] for row in rows] == histories[arm]
        assert result["metrics"] == obs._precision(result["rows"], targets)
        assert audit["cap_metrics"] == obs._precision(rows[:4], targets)
        assert audit["holdout_metrics"] == obs._precision(rows[4:], targets)
        assert audit["full_metrics"] == obs._precision(rows, targets)
        assert result["seconds"] == len(result["rows"])
        assert audit["cap_seconds"] == 4
        assert audit["full_seconds"] == 6
    arms = run["arms"]
    assert arms["analog"]["seconds"] == 2
    assert arms["analog"]["continuation"]["first_loss"] == 5
    assert arms["analog"]["continuation"]["drift"]["x"] == 20
    assert arms["roulette"]["continuation"]["first_loss"] == 3
    assert not arms["split"]["reached"]
    assert arms["split"]["continuation"]["first_loss"] is None
    assert arms["split"]["continuation"]["drift"] is None
    assert arms["combined"]["seconds"] == 4
    assert arms["combined"]["reached"]
    assert arms["combined"]["continuation"]["first_loss"] is None
    with pytest.raises(ValueError, match="holdout"):
        obs.benchmark({}, 145, 4, targets, 2, holdout_seeds=1)
