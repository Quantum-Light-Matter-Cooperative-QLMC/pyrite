"""Silicon depth and host scoring diagnostics. Validation: electron-local-dose."""

import argparse
import tempfile
import tracemalloc
from pathlib import Path
from time import perf_counter

import numpy as np

from pyrite import Physics
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.config import FixedSampling, KernelTuning, Numerics, TransportKernelTuning
from pyrite.geometry import Footprint, Slab
from pyrite.storage import load_trajectories, save_trajectories
from pyrite.transport import score_dose, simulate_trajectories


def measure(label, operation):
    operation()
    times = []
    for _ in range(3):
        start = perf_counter()
        result = operation()
        times.append(perf_counter() - start)
    tracemalloc.start()
    try:
        operation()
        print(label, "seconds", times, "peak MB", tracemalloc.get_traced_memory()[1] / 1e6)
    finally:
        tracemalloc.stop()
    return result


def score(tracks):
    return score_dose(
        tracks,
        x_ang=[-25e6, 25e6],
        y_ang=[-25e6, 25e6],
        z_ang=[0, 8000, 16000, 24000, 32000, 100000],
        max_rows=65536,
    )


def check_storage(tracks, directory):
    path = save_trajectories(tracks, directory / "tracks.h5")
    a = measure("resident", lambda: score(tracks))
    b = measure("stream", lambda: score(load_trajectories(path, stream=True)))
    for key in ("energy_keV", "stderr_keV", "mass_kg", "dose_Gy", "layer_keV"):
        np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=1e-10)
    for key, values in a.ledger.items():
        np.testing.assert_allclose(values, b.ledger[key], rtol=1e-10, atol=1e-10)
    archive = directory / "dose.npz"
    a.save(archive)
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_allclose(a.scaled_dose(1.602176634e-10), data["dose_Gy"] * 1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", choices=["per-electron", "cuda"], default="per-electron")
    parser.add_argument("--histories", type=int, default=4096)
    parser.add_argument("--cutoff-keV", type=float, default=1.0)
    parser.add_argument("--secondary-eV", type=float)
    parser.add_argument("--reference", type=Path, help="Geant4 per-event tally")
    args = parser.parse_args()
    n = args.histories
    physics = Physics(radiative_model="uncoupled", inelastic_model="continuous", straggling=False)
    if args.secondary_eV is not None:
        physics = Physics(
            radiative_model="uncoupled",
            inelastic_model="shell-soft-hard",
            secondary_threshold_eV=args.secondary_eV,
            straggling=False,
        )
    tracks = simulate_trajectories(
        Beam(20.0, transverse=Spot(), longitudinal=PointBunch()),
        Slab(
            "silicon",
            100000.0,
            tilt_deg=0,
            allow_normal_incidence=True,
            footprint=Footprint(5.0, 5.0),
        ),
        physics=physics,
        numerics=Numerics(
            sampling=FixedSampling(cxr_histories=n, brem_histories=n),
            seed=488,
            execution=KernelTuning(
                transport_core=args.core, transport=TransportKernelTuning(precision="fp64")
            ),
        ),
        E_cut_keV=args.cutoff_keV,
    )
    result = score(tracks)
    print(args, tracks.segment_count, "rows", result.totals_keV)
    print("PyRITE mean and SEM in keV, depth bins then total")
    print(result.depth_keV, result.depth_keV.sum())
    print(result.stderr_keV.ravel(), result.ledger["deposited"].std(ddof=1) / np.sqrt(n))
    if args.reference:
        data = np.loadtxt(args.reference)
        if data.shape != (65536, 5) or not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("expected 65536 complete five-bin Geant4 histories")
        scores = np.column_stack((data, data.sum(axis=1)))
        print("Geant4 mean and SEM in keV, depth bins then total")
        print(scores.mean(axis=0))
        print(scores.std(axis=0, ddof=1) / np.sqrt(len(scores)))
    if args.secondary_eV is None and args.cutoff_keV == 1:
        with tempfile.TemporaryDirectory() as directory:
            check_storage(tracks, Path(directory))


if __name__ == "__main__":
    main()
