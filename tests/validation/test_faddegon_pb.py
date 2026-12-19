"""Independent integrated-yield checks for the Pb measurement at 4° (#1042)."""

import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "checks" / "faddegon_pb"
BANDS_MEV = np.array([0.145, 0.760, 1.780, 4.200, 8.540, 12.580, 15.630])


def test_reference_spheres():
    pilot = runpy.run_path(str(BENCH / "pilot.py"))
    # Central 4° ray, then an offset axial ray. A 6.5 cm offset gives
    # 3.73° at 1 m and 1.10° at 3.4 m. The last ray is below threshold.
    angle = math.radians(4)
    central = [math.sin(angle), 0, math.cos(angle)]
    exits = {
        "position_ang": np.array([[0, 0, 0], [6.5e8, 0, 0], [0, 0, 0]]),
        "direction": np.array([central, [0, 0, 1], central]),
        "energy_eV": np.array([1e6, 2e6, 144e3]),
        "history_id": np.array([0, 0, 1]),
        "weight": np.ones(3),
    }
    counts = pilot["score_rings"](exits, 2)
    np.testing.assert_array_equal(counts.sum(axis=2), [[2, 0], [1, 0], [1, 0]])


def test_cylinder_charged_streams():
    # Arrays 22031 and 23449 reused charged keys despite different beam seeds.
    launch = runpy.run_path(str(BENCH / "pilot.py"))["launch_batch"]
    keys = [launch(8, 104200 + 2 * batch)["key"] for batch in range(128, 9344)]
    assert np.unique(np.concatenate(keys)).size == 73728


@pytest.mark.parametrize(
    ("job", "digest", "multiplicity", "mean", "se", "pull"),
    [
        (
            23591,
            "bf34624bf564c23f6a61e3a9148ab09fefe4cdb48b69f3905c3675de8db2bd1c",
            [8052, 138, 2],
            2.2660,
            0.1912,
            1.28,
        ),
        (
            24113,
            "9d1c753e992dc88c43d5302b24b213ac40e776157932cf06a322481dc22f5631",
            [64546, 986, 4],
            1.9828,
            0.0627,
            -0.06,
        ),
    ],
    ids=["original", "repeat"],
)
def test_cylinder_integrated_yield(job, digest, multiplicity, mean, se, pull):
    archive = BENCH / f"cylinder-{job}.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == digest
    with np.load(archive) as data:
        np.testing.assert_array_equal(data["rings"][0], [100, 3.5, 4.5])
        np.testing.assert_array_equal(data["edges_MeV"][[0, -1]], [0.145, 15.63])
        counts = data["counts"][0].sum(axis=1)
    np.testing.assert_array_equal(np.bincount(counts.astype(int)), multiplicity)
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    samples = counts / omega
    error = samples.std(ddof=1) / math.sqrt(samples.size)
    # LA-13440 Table I, Pb at 4°. Tolerances are half the last reported digit.
    residual = (samples.mean() - 1.99) / math.hypot(error, 0.05 * 1.99)
    assert samples.mean() == pytest.approx(mean, abs=0.00005)
    assert error == pytest.approx(se, abs=0.00005)
    assert residual == pytest.approx(pull, abs=0.005)


@pytest.mark.parametrize(
    ("job", "expected_differences", "expected_errors", "total"),
    [
        (
            23591,
            [-0.022, 0.029, 0.246, 0.113, 0.068, -0.005],
            [0.070, 0.099, 0.112, 0.082, 0.053, 0.016],
            0.429,
        ),
        (
            24113,
            [0.026, 0.112, -0.053, 0.047, 0.016, -0.003],
            [0.028, 0.038, 0.033, 0.028, 0.017, 0.006],
            0.146,
        ),
    ],
)
def test_matched_cylinder_bands(job, expected_differences, expected_errors, total):
    archive = BENCH / "geant4-23631.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "f90542de071be1579242e3c61d43ca7f182f2157335821c155ffe610d42312fe"
    )
    with np.load(archive) as geant, np.load(BENCH / f"cylinder-{job}.npz") as pilot:
        np.testing.assert_array_equal(geant["rings"], pilot["rings"])
        edges = pilot["edges_MeV"]
        counts = pilot["counts"][0]
        hits = geant["hits"]
        hits = hits[hits["ring"] == 0]
        n = int(geant["shard_histories"]) * len(geant["shard_seeds"])

    indices = np.searchsorted(edges, BANDS_MEV)
    np.testing.assert_array_equal(edges[indices], BANDS_MEV)
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    differences = []
    errors = []
    for left, right in zip(indices[:-1], indices[1:], strict=True):
        selected = (hits["energy_eV"] >= edges[left] * 1e6) & (
            hits["energy_eV"] < edges[right] * 1e6
        )
        geant_yield = np.bincount(hits["event"][selected], minlength=n) / omega
        pilot_yield = counts[:, left:right].sum(axis=1) / omega
        differences.append(pilot_yield.mean() - geant_yield.mean())
        errors.append(
            math.sqrt(pilot_yield.var(ddof=1) / len(pilot_yield) + geant_yield.var(ddof=1) / n)
        )

    # Published precision of the archived comparison, independent of the CERN grid.
    np.testing.assert_allclose(differences, expected_differences, atol=0.0005)
    np.testing.assert_allclose(errors, expected_errors, atol=0.0005)
    assert sum(differences) == pytest.approx(total, abs=0.0005)


def test_provisional_reference_reconstructions():
    record = BENCH / "geant-val-348438.json"
    assert hashlib.sha256(record.read_bytes()).hexdigest() == (
        "52e2fbfb3cc430af52b3b09aca0c2ae75399842776a18bdc147d89d32de0bfaf"
    )
    chart = json.loads(record.read_text())["chart"]
    centers = np.array(chart["xValues"])
    density = np.array(chart["yValues"])
    with np.load(BENCH / "cylinder-23591.npz") as data:
        edges = data["edges_MeV"]

    # Exclude the band straddling the endpoint. Neither reconstruction is a
    # source for the original edges or an experimental uncertainty estimate.
    linear = []
    candidate = []
    for lo, hi in zip(BANDS_MEV[:-2], BANDS_MEV[1:-1], strict=True):
        grid = np.r_[lo, centers[(centers > lo) & (centers < hi)], hi]
        linear.append(np.trapezoid(np.interp(grid, centers, density), grid))
        i, j = np.searchsorted(edges, [lo, hi])
        candidate.append(np.diff(edges[i : j + 1]) @ density[i:j])
    np.testing.assert_allclose(linear, [0.3452, 0.5903, 0.5734, 0.3463, 0.1184], atol=0.00005)
    np.testing.assert_allclose(linear, candidate, atol=0.0007)


def test_air_only_escape():
    archive = BENCH / "air-24546-24548.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "15abd0fe40fb51aa977d74a742db66b23cf325aaef4ff62aa83a5b1197923d30"
    )
    with np.load(archive) as data:
        assert data["primaries"] == 32 * 262144
        np.testing.assert_array_equal(data["rings"], [[100, 3.5, 4.5], [100, 0, 10], [100, 0, 180]])
        # PyRITE stores sparse ring, primary, bin, count tuples. Geant4
        # stores one primary, ring, energy (eV) tuple per crossing.
        ring, _, bins, counts = data["pyrite"].T
        event, g4_ring, energy = data["geant4"].T
        edges = data["edges_MeV"]
        np.testing.assert_array_equal(edges[[0, 10, 18]], [0.145, 0.760, 1.780])
        assert np.all((event >= 0) & (event < data["primaries"]))
        assert np.all(energy > 145000)
        np.testing.assert_array_equal(np.bincount(ring, weights=counts), [210, 2359, 2507])
        np.testing.assert_array_equal(np.bincount(g4_ring.astype(int)), [214, 2196, 2382])
        selected = (ring == 0) & (bins >= 10) & (bins < 18)
        assert counts[selected].sum() == 42
        assert np.count_nonzero((g4_ring == 0) & (energy >= 760000) & (energy < 1780000)) == 57


def test_birth_layer_follows_scatter_and_resets_on_feedback():
    from types import SimpleNamespace

    pilot = runpy.run_path(str(BENCH / "pilot.py"))
    daughter = pilot["daughter_stream_key"]
    # The root is produced in air. A charged descendant radiates in lead.
    photons = {
        "parent": np.array([0]),
        "ordinal": np.array([0]),
        "energy_eV": np.array([1e6]),
        "position_ang": np.array([[0, 0, 0.2e8]]),
    }
    trace = pilot["LayerTrace"](lambda rows, seed: SimpleNamespace(photons=photons))
    root = np.uint64(11)
    trace.record([root], np.array([[0, 0, -3.1e8]]))
    scattered = daughter(root, 0)
    recoil = daughter(scattered, 1)
    trace({"key": np.array([recoil])}, 21)
    feedback = daughter(recoil, 0)
    trace.scatter({"key": [root, scattered, feedback]})
    assert trace.birth[daughter(scattered, 0)] == 1
    assert trace.birth[daughter(feedback, 0)] == 5
    with pytest.raises(ValueError, match="ambiguous emission"):
        trace.record([np.uint64(13)], np.array([[0, 0, -1e8]]))
