"""Independent bin sums for the offline HOPG width audit."""

import numpy as np
import pytest

from tests.helpers import host_backend_only
from tests.helpers.runner import interpreted_cpu


def test_pool_spectra_before_measuring_width():
    from checks.orientation_widths_1535 import widths

    grid = np.array([200.0, 210.0, 220.0])
    spectra = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 4.0]])

    def moments(counts):
        c = np.average(grid, weights=counts)
        return np.sqrt(np.average((grid - c) ** 2, weights=counts))

    rows = [
        dict(seed=i, **{"002_yield": y, "002_centroid_eV": c, "002_rms_eV": w})
        for i, (y, c, w) in enumerate([(2, 200, 0), (2, 215, 5), (4, 220, 0)])
    ]
    result = widths(rows, "002")
    pooled = spectra.sum(0)
    assert result["pooled_rms_eV"] == pytest.approx(moments(pooled))
    assert result["mean_rms_eV"] == pytest.approx(5 / 3)
    deleted = np.array([moments(pooled - spec) for spec in spectra])
    assert result["jackknife_se_eV"] == pytest.approx(np.sqrt(2) * deleted.std())
    assert result["largest_seed"] == 0
    assert result["largest_share"] == pytest.approx(
        2 * (200 - 213.75) ** 2 / (pooled.sum() * moments(pooled) ** 2)
    )
    assert result["between_centroids_fraction"] == pytest.approx(
        1 - 2 * 5**2 / (pooled.sum() * moments(pooled) ** 2)
    )


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan])
def test_invalid_group_yields_are_not_silently_dropped(bad):
    from checks.orientation_widths_1535 import widths

    row = {"004_yield": 1.0, "004_centroid_eV": 350.0, "004_rms_eV": 11.0}
    with pytest.raises(ValueError, match="moment"):
        widths([dict(row, seed=1), dict(row, seed=2, **{"004_yield": bad})], "004")


@pytest.mark.slow
@host_backend_only("replay uses exact host bin masses")
def test_combined_replay_preserves_the_full_domain_decision():
    from checks.orientation_roulette_1535 import measure, scene
    from checks.orientation_widths_1535 import trace

    # Keep the Fourier scorer for the comparison with exact bin integrals.
    # The first eight histories include split parents 0, 2 and 7 and both
    # retained and rejected roulette decisions at the probability floor.
    histories = 8 if interpreted_cpu() else 16
    row = measure(scene(30, "joint", histories), "combined", 1, lines=True)
    assert row["copies"] > 0 and row["at_floor"] > 0
    result = trace(row, 30, histories)
    for label in ("002", "004"):
        group = result[label]
        assert 0 <= group["primary"] < histories
        assert 0 < group["moment_share"] <= 1
        assert 0 < group["all_copies_share"] <= 1
        assert group["rms_eV"] == pytest.approx(row[label + "_rms_eV"], rel=1e-6)


def test_audit_keeps_each_arms_stopping_prefix():
    from checks.orientation_roulette_1535 import ARMS
    from checks.orientation_widths_1535 import audit

    arms = {}
    for arm in ARMS:
        n = 2 if arm == "analog" else 3
        step = 1 if arm == "analog" else 2
        rows = [dict(seed=145 + i, arm=arm) for i in range(n)]
        metrics = {}
        for label in ("002", "004"):
            for i, row in enumerate(rows):
                row[label + "_yield"] = 1
                row[label + "_centroid_eV"] = 2000
                row[label + "_rms_eV"] = 100 + i * step
            metrics[label + "_rms_eV"] = dict(
                mean=100 + step * (n - 1) / 2, se=step * np.sqrt((n + 1) / 12)
            )
        arms[arm] = dict(rows=rows, metrics=metrics, reached=n == 2)
    data = dict(
        route="joint",
        energy_keV=300,
        first_seed=145,
        minimum=2,
        cap=3,
        arms=arms,
        targets={"002_rms_eV": 0.5, "004_rms_eV": 0.5},
    )
    result = audit(data)
    assert result["analog"]["seeds"] == 2
    assert result["combined"]["seeds"] == 3
    assert not result["combined"]["reached"]
    arms["split"]["rows"][1]["seed"] = 145
    with pytest.raises(ValueError, match="split stopping prefix"):
        audit(data)


def test_paired_widths_compare_bin_sums_and_delete_seeds_together():
    from checks.orientation_widths_1535 import paired_widths

    grid = np.array([900.0, 1000.0, 1100.0])
    analog = np.array([[1, 1, 0], [0, 1, 2], [3, 0, 1]])
    split = np.array([[0, 1, 1], [1, 1, 1], [1, 0, 3]])

    def width(counts):
        center = np.average(grid, weights=counts)
        return np.sqrt(np.average((grid - center) ** 2, weights=counts))

    def rows(spectra):
        return [
            {
                "seed": i,
                "002_yield": counts.sum(),
                "002_centroid_eV": np.average(grid, weights=counts),
                "002_rms_eV": width(counts),
            }
            for i, counts in enumerate(spectra)
        ]

    result = paired_widths({"analog": rows(analog), "split": rows(split)}, "002", 1050)
    pair = result["split"]
    differences = np.array([width(b) - width(a) for a, b in zip(analog, split, strict=True)])
    assert pair["mean_rms_eV"]["delta"] == pytest.approx(differences.mean())
    assert pair["mean_rms_eV"]["se"] == pytest.approx(differences.std(ddof=1) / np.sqrt(3))
    assert pair["yield"]["se"] == 0
    assert pair["yield"]["top_three_variance_share"] is None
    first = (split - analog) @ (grid - 1050)
    assert pair["first_moment"]["delta"] == pytest.approx(first.mean())
    assert pair["first_moment"]["se"] == pytest.approx(first.std(ddof=1) / np.sqrt(3))
    additive = (split - analog) @ (grid - 1050) ** 2
    assert pair["second_moment"]["delta"] == pytest.approx(additive.mean())
    assert pair["second_moment"]["se"] == pytest.approx(additive.std(ddof=1) / np.sqrt(3))
    a, b = analog.sum(0), split.sum(0)
    deleted = [width(b - y) - width(a - x) for x, y in zip(analog, split, strict=True)]
    assert pair["pooled_rms_eV"]["delta"] == pytest.approx(width(b) - width(a))
    assert pair["pooled_rms_eV"]["se"] == pytest.approx(np.sqrt(2) * np.std(deleted))


def test_paired_cohort_requires_complete_disjoint_runs(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from checks.orientation_observables_1535 import GRID
    from checks.orientation_roulette_1535 import ARMS
    from checks.orientation_widths_1535 import main, paired_audit

    def pilot(first):
        rows = []
        for arm in ARMS:
            for seed in (first + 1, first):
                row = dict(
                    arm=arm,
                    seed=seed,
                    seconds=1,
                    spectrum=np.ones_like(GRID).tolist(),
                    yield_band=10 * len(GRID),
                )
                for label in ("002", "004"):
                    row[label + "_yield"] = 1
                    row[label + "_centroid_eV"] = 1000
                    row[label + "_rms_eV"] = seed + (arm == "combined") * (seed - 1000)
                rows.append(row)
        config = dict(
            route="joint",
            energy_keV=30,
            histories=128,
            lines=True,
            first_seed=first,
            seeds=2,
            sha="test",
        )
        return dict(config=config, rows=rows, warmup_seed=0)

    one, two = pilot(1001), pilot(1003)
    paths = [tmp_path / f"{i}.json" for i in range(2)]
    for path, payload in zip(paths, (two, one), strict=True):
        path.write_text(json.dumps(payload))
    monkeypatch.setattr(sys, "argv", ["test", "--paired", *map(str, paths)])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["seeds"] == 4
    assert len(result["sha256"]) == 2
    metric = result["groups"]["002"]["combined"]["mean_rms_eV"]
    assert metric["delta"] == 2.5
    assert metric["top_three_variance_share"] == pytest.approx(4.75 / 5)
    with pytest.raises(ValueError, match="outside"):
        paired_audit([one], trace_arm="split", seed=1003)
    with pytest.raises(ValueError, match="overlap"):
        paired_audit([one, pilot(1002)])
    two["config"]["energy_keV"] = 300
    with pytest.raises(ValueError, match="same"):
        paired_audit([one, two])
    stop = dict(
        route="joint",
        energy_keV=30,
        histories=128,
        first_seed=1001,
        cap=2,
        sha="test",
        arms={arm: dict(rows=[r for r in one["rows"] if r["arm"] == arm][::-1]) for arm in ARMS},
    )
    assert paired_audit([stop])["seeds"] == 2
    with pytest.raises(ValueError, match="same"):
        paired_audit([stop, one])
    stop["arms"]["combined"]["rows"].pop()
    with pytest.raises(ValueError, match="cap"):
        paired_audit([stop])


def test_paired_continuation_requires_every_seed_and_preserves_stops():
    from checks.orientation_roulette_1535 import ARMS
    from checks.orientation_widths_1535 import paired_audit

    arms = {}
    for arm in ARMS:
        rows = []
        for seed in range(145, 150):
            row = dict(arm=arm, seed=seed)
            for label in ("002", "004"):
                row[label + "_yield"] = 1.0
                row[label + "_centroid_eV"] = 2500.0
                row[label + "_rms_eV"] = 50.0 + (arm == "split" and seed == 149) * 10
            rows.append(row)
        stop = 2 if arm == "analog" else 3
        arms[arm] = dict(reached=stop == 2, rows=rows[:stop], continuation=dict(rows=rows[stop:]))
    data = dict(
        route="joint",
        energy_keV=300,
        histories=128,
        first_seed=145,
        minimum=2,
        cap=3,
        holdout_seeds=2,
        sha="test",
        arms=arms,
    )
    with pytest.raises(ValueError, match="cap"):
        paired_audit([data])
    result = paired_audit([data], include_continuation=True)
    assert result["source"] == "continuation"
    assert result["seeds"] == 5
    assert result["groups"]["002"]["split"]["mean_rms_eV"]["delta"] == 2
    assert len(arms["analog"]["rows"]) == 2
    assert len(arms["split"]["rows"]) == 3
    with pytest.raises(ValueError, match="holdout"):
        paired_audit([{**data, "holdout_seeds": 0}], include_continuation=True)
    arms["split"]["continuation"]["rows"].pop()
    with pytest.raises(ValueError, match="identical seeds"):
        paired_audit([data], include_continuation=True)
