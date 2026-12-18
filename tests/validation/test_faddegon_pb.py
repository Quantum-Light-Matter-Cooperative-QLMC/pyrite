"""Independent integrated-yield checks for the Pb measurement at 4° (#1042)."""

import hashlib
import math
import runpy
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parents[2] / "checks" / "faddegon_pb"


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
    keys = [launch(8, 104200 + 2 * batch)["key"] for batch in range(128, 1152)]
    assert np.unique(np.concatenate(keys)).size == 8192


def test_cylinder_integrated_yield():
    archive = BENCH / "cylinder-23591.npz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == (
        "bf34624bf564c23f6a61e3a9148ab09fefe4cdb48b69f3905c3675de8db2bd1c"
    )
    with np.load(archive) as data:
        np.testing.assert_array_equal(data["rings"][0], [100, 3.5, 4.5])
        np.testing.assert_array_equal(data["edges_MeV"][[0, -1]], [0.145, 15.63])
        counts = data["counts"][0].sum(axis=1)
    np.testing.assert_array_equal(np.bincount(counts.astype(int)), [8052, 138, 2])
    omega = 4 * math.pi * math.sin(math.radians(4)) * math.sin(math.radians(0.5))
    samples = counts / omega
    error = samples.std(ddof=1) / math.sqrt(samples.size)
    # LA-13440 Table I, Pb at 4°. Tolerances are half the last reported digit.
    residual = (samples.mean() - 1.99) / math.hypot(error, 0.05 * 1.99)
    assert samples.mean() == pytest.approx(2.2660, abs=0.00005)
    assert error == pytest.approx(0.1912, abs=0.00005)
    assert residual == pytest.approx(1.28, abs=0.005)
