"""Independent bin sums for the offline HOPG width audit."""

import numpy as np
import pytest

from tests.helpers import host_backend_only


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

    row = measure(scene(30, "joint", 16), "combined", 1, lines=True)
    assert row["copies"] > 0 and row["at_floor"] > 0
    result = trace(row, 30, 16)
    for label in ("002", "004"):
        group = result[label]
        assert 0 <= group["primary"] < 16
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
