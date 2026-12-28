"""Measure Ferrite in the production DBR and Kossel depth accumulator (#1789)."""

import json
import os
import platform
import resource
from statistics import median
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

import pyrite as pr
from pyrite.api import build_case
from pyrite.config import CxrReflections, FixedSampling, RadiationNumerics
from pyrite.detectors import EnergyBins, PointDetector
from pyrite.materials.crystal import CRYSTALS, HBARC_EV_ANG, reciprocal_g_vector
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner.diffracted_brem import DiffractedDepthAccumulator
from pyrite.montecarlo.spectrum import diffracted_brem as db
from pyrite.montecarlo.spectrum.characteristic import load_characteristic_cross_sections
from pyrite.validation.check_records import current_revision

FLAG = "PYRITE_FERRITE_LAUE_MODES"
REPEATS = 21
RTOL = 5e-13
SCALED_ATOL = 5e-15


def fixture():
    grid = np.linspace(9e3, 11.5e3, 501)
    scene = pr.Scene(
        pr.Beam(energy_keV=100.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("ge", thickness_ang=20_000.0, footprint=pr.geometry.Footprint(5.0, 5.0)),
        PointDetector(),
        physics=pr.Physics(
            radiative_model="uncoupled", inelastic_model="continuous", straggling=False
        ),
    )
    case = build_case(
        scene,
        pr.Numerics(
            seed=1789,
            sampling=FixedSampling(cxr_histories=20, brem_histories=20),
            radiation=RadiationNumerics(
                cxr_reflections=CxrReflections(n_families=4), energy_bins=EnergyBins(cxr=grid)
            ),
        ),
    )
    table = load_characteristic_cross_sections("Ge")
    energy = float(table.line_energy_eV[list(table.line_labels).index("Ka1")])
    lattice = CRYSTALS["ge"]["lattice"]
    g = np.asarray(reciprocal_g_vector((-4, 0, 0), lattice)[0])
    gh = g / np.linalg.norm(g)
    z_hat = np.array([0.0, 0.0, 1.0])
    t = z_hat - gh[2] * gh
    t /= np.linalg.norm(t)
    sin_b = HBARC_EV_ANG * np.linalg.norm(g) / (2 * energy)
    direction = -sin_b * gh + np.sqrt(1 - sin_b**2) * t
    transport = runner._transport_case(case, transport_core="per-electron")

    def prepare():
        acc = DiffractedDepthAccumulator(case, grid, direction)
        acc.add(transport["segs"], transport["Ne_brem"])
        return acc

    return prepare, energy, len(transport["segs"]["L_ang"]), transport["Ne_brem"]


def check_parity(acc, native):
    with patch.dict(os.environ, {FLAG: "0"}):
        expected = acc.spectra()
        with patch.object(acc, "reflections", [r[:3] for r in acc.reflections]):
            _, intensity_only = acc.spectra()
    assert np.max(np.abs(expected[1] - intensity_only)) > 1e-3 * np.max(np.abs(expected[1]))
    kernel = native.spectrum_host_laue_modes
    calls = []

    def trace(depth, terms, transmitted, cross):
        result = kernel(depth, terms, transmitted, cross)
        assert result is not None
        calls.append([depth.size, terms.shape[1], transmitted, cross])
        return result

    with (
        patch.dict(os.environ, {FLAG: "1"}),
        patch.object(native, "spectrum_host_laue_modes", trace),
    ):
        actual = acc.spectra()
    assert any(cross for _, _, _, cross in calls)
    assert any(not transmitted for _, _, transmitted, _ in calls)
    results = {}
    for name, want, got in zip(("DBR", "Kossel"), expected, actual, strict=True):
        peak = float(np.max(np.abs(want)))
        assert peak > 0
        assert got.shape == want.shape == acc.grid.shape
        assert got.dtype == want.dtype == np.float64
        np.testing.assert_array_equal(got[want == 0.0], 0.0)
        np.testing.assert_allclose(got, want, rtol=RTOL, atol=SCALED_ATOL * peak)
        results[name] = {
            "byte_equal": got.tobytes() == want.tobytes(),
            "max_absolute_error": float(np.max(np.abs(got - want))),
            "peak_density": peak,
        }
    return calls, results


def measure(action):
    samples = [[], []]
    for repeat in range(REPEATS):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for arm in order:
            os.environ[FLAG] = str(arm)
            cpu = process_time_ns()
            wall = perf_counter_ns()
            action()
            samples[arm].append([(perf_counter_ns() - wall) / 1e6, (process_time_ns() - cpu) / 1e6])
    return {
        name: {
            "median_ms": median(wall for wall, _ in arm),
            "samples_wall_cpu_ms": arm,
        }
        for name, arm in zip(("NumPy", "Ferrite"), samples, strict=True)
    }


def main():
    assert db.BACKEND.name == "cpu"
    native = db.load_native_cpu(force=True)
    with patch.dict(os.environ, {FLAG: "0"}):
        prepare, energy, segments, histories = fixture()
        acc = prepare()
        calls, parity = check_parity(acc, native)
        for flag in ("0", "1"):
            os.environ[FLAG] = flag
            for _ in range(3):
                acc.spectra()
                prepare().spectra()
        result = {
            "revision": current_revision(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "thread_pools": threadpool_info(),
            "binding": native.__file__,
            "histories": histories,
            "segments": segments,
            "ge_ka1_eV": energy,
            "native_calls_depth_energy_transmitted_cross": calls,
            "parity": parity,
            "setup": measure(prepare),
            "scorer": measure(acc.spectra),
            "setup_plus_scorer": measure(lambda: prepare().spectra()),
            "process_peak_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
