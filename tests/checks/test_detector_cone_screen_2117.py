"""Family accounting for the private #2117 shared cone screen."""

import json

import numpy as np
import pytest

from checks.detector_cone_screen_2117 import REFERENCE, decode, families, matched_replay, policy_for


def test_union_with_rejections_shared_and_disjoint_copies():
    parent = np.array([0, 0, 0, 0, 2, 2])
    proposals, masks = decode(parent, np.array([4, 13, 14, 15, 8, 10]), 3)
    block = {
        "elec_id": np.array([128, 129, 129, 130]),
        "cone_split": {
            "electron_start": 128,
            "killed": np.zeros(3, dtype=bool),
            "parent": parent[masks != 0],
            "weight": masks[masks != 0].astype(float),
            "copies": {"elec_id": np.array([0, 1, 1, 2, 2, 2, 3])},
        },
    }
    np.testing.assert_array_equal(
        families(block, proposals, True),
        [
            [[4, 2, 1, 4], [0, 0, 2, 0], [0, 0, 1, 0]],
            [[3, 2, 1, 5], [0, 0, 2, 0], [2, 1, 1, 1]],
        ],
    )


def test_all_rejected_and_invalid_ladder():
    parent = np.array([0])
    with pytest.raises(ValueError, match="invalid shared"):
        decode(parent, np.array([-1.0]), 1)
    proposals, masks = decode(parent, np.array([12.0]), 1)
    assert masks.tolist() == [0]
    block = dict(
        elec_id=np.array([0]),
        cone_split=dict(
            electron_start=0, killed=[False], parent=parent[:0], weight=masks[:0], copies=None
        ),
    )
    assert families(block, proposals, True).tolist() == [[[1, 0, 1, 0]]] * 2


def test_historical_replay_requires_exact_roots_before_debiting_screen(tmp_path):
    weights = tmp_path / "21853.jsonl"
    stress = tmp_path / "23585.jsonl"
    device = "NVIDIA GeForce RTX 5080"
    records = []
    for seed, reference in REFERENCE.items():
        arms = []
        for index, (total, peak, seconds) in enumerate(reference):
            counts = np.zeros((2048 if seed == 153323 else 32, 4), dtype=int)
            full, remainder = divmod(total, peak)
            counts[:full, 1] = peak
            counts[full, 1] = remainder
            counts[:, 0] = counts[:, 1]
            if seed == 153323:
                counts[0, 0] = 1192
            counts[:, 2] = 1
            counts[:, 3] = counts[:, 1]
            arms.append(
                dict(
                    policy=policy_for(seed, index).to_dict(),
                    screen=counts.tolist(),
                    replay=counts.tolist(),
                    mismatched_roots=0,
                    historical_match=True,
                    weighted_s=seconds,
                    copies=total,
                    peak=peak,
                    proposal_peak=int(counts[:, 0].max()),
                    rows=len(counts) + total,
                    peak_rows=1 + peak,
                )
            )
        records.append(
            dict(
                seed=seed,
                arms=arms,
                screen_s=2,
                columns=["proposals", "survivors", "primary_rows", "copy_rows"],
            )
        )

    def write(path, code, runs):
        path.write_text("\n".join(map(json.dumps, [dict(device=device, code=code), *runs])))

    write(weights, "75354bf1bf55", records[:-1])
    write(stress, "11a341f9a951", records[-1:])
    summary = matched_replay(weights, stress)
    assert summary["rows"] == [239, 193]
    assert summary["finalist"]["target_weight"] == 6.25e-5
    assert summary["retrospective_net_s"] == pytest.approx(426.356257 - 8)

    # Each arm still matches its own replay and row totals, but primary rows
    # moved between roots in just one arm. The pair cannot be ranked.
    high = records[0]["arms"][1]
    for rows in (high["screen"], high["replay"]):
        rows[-1][2] += 1
        rows[-2][2] -= 1
    write(weights, "75354bf1bf55", records[:-1])
    with pytest.raises(ValueError, match="primary rows for 153307"):
        matched_replay(weights, stress)
    for rows in (high["screen"], high["replay"]):
        rows[-1][2] -= 1
        rows[-2][2] += 1
    write(weights, "75354bf1bf55", records[:-1])

    write(stress, "75354bf1bf55", records[-1:])
    with pytest.raises(ValueError, match="deployment"):
        matched_replay(weights, stress)
    write(stress, "11a341f9a951", records[-1:])
    arm = records[0]["arms"][0]
    arm["replay"].reverse()
    write(weights, "75354bf1bf55", records[:-1])
    with pytest.raises(ValueError, match="root replay"):
        matched_replay(weights, stress)
    arm["replay"].reverse()
    arm["screen"][0][1] -= 1
    arm["replay"][0][1] -= 1
    write(weights, "75354bf1bf55", records[:-1])
    with pytest.raises(ValueError, match="calibration failed"):
        matched_replay(weights, stress)


def test_weighted_holdout_veto(tmp_path, monkeypatch):
    from hashlib import sha256

    from checks import detector_cone_screen_2117 as screen

    weight = 6.25e-5
    receipt = tmp_path / "split-high.json"
    stats = dict(
        n_electrons=512, relative_se=0.3130289739157201, max_electron_share=0.2931579566048419
    )
    audit = dict(cxr_yield_statistics=stats, upper_fraction_bound=5e-5, truncation_limit=1e-4)
    data = dict(
        seed=168902,
        settings=dict(target_weight=weight),
        records=dict(line_grid_resolved=dict(truncation_audit=audit)),
    )

    def pin():
        receipt.write_text(json.dumps(data))
        monkeypatch.setitem(screen.HOLDOUT_SHA256, weight, sha256(receipt.read_bytes()).hexdigest())

    pin()
    result = screen.weighted_veto(weight, receipt)
    assert result["failed"] == ["rse", "ess", "max_share", "vov_lower_bound"]
    assert result["ess"] == pytest.approx(10.025175)
    assert result["vov_lower_bound"] == pytest.approx(0.74997138)
    with pytest.raises(ValueError, match="receipt"):
        screen.weighted_veto(3.125e-5, receipt)
    data["seed"] = 153307
    pin()
    with pytest.raises(ValueError, match="independent"):
        screen.weighted_veto(weight, receipt)
    data["seed"] = 168902
    stats.pop("relative_se")
    pin()
    with pytest.raises(ValueError, match="diagnostics"):
        screen.weighted_veto(weight, receipt)
