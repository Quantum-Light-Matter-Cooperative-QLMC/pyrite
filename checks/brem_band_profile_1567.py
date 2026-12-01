"""Run the #1567 sweep against one actual adaptive monitor batch.

Usage: PROFILE=<adaptive profile> python checks/brem_band_profile_1567.py       MATERIAL E0_KEV TILT_DEG BLOCK OUT_JSON [--reps 3]

Resolves a real case through the existing #1252 profile helper. The first
continuum monitor batch with at least MIN_ROWS (default 65536) is frozen
in place and replayed, using the same adapter, segments, grid, weights and
normalization. Stop after that sweep; do not run the remainder of the case.
Select a BremsLib adaptive profile with the brem observable enabled.
Run within a bounded serial GPU allocation. The audit must show nonzero
preparations/launches before treating any arm as evidence of activation.
--stopping applies the adaptive stopping rule to each matched pair of frozen
per-primary vectors; --oom-rows caps the device pool just above the default
arm's sampled batch peak and forces that row cap to fail (bounded failure).
"""

import argparse
import os
import runpy
from contextlib import contextmanager, suppress
from pathlib import Path
from unittest.mock import patch


class SweepFinished(Exception):
    """Terminate the diagnostic case once its frozen batch has been replayed."""


def memory_snapshot(cp):
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    return {
        "device_free_bytes": int(free),
        "device_total_bytes": int(total),
        "pool_used_bytes": int(pool.used_bytes()),
        "pool_total_bytes": int(pool.total_bytes()),
    }


@contextmanager
def pool_limit(cp, limit):
    """Cap the device pool at ``limit`` bytes after dropping its cached blocks."""
    pool = cp.get_default_memory_pool()
    previous = pool.get_limit()
    pool.free_all_blocks()
    pool.set_limit(size=int(limit))
    try:
        yield
    finally:
        pool.set_limit(size=previous)


def run(args):
    import cupy as cp

    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter
    from pyrite.montecarlo.runner.scheduling import run_cases

    here = Path(__file__).parent
    helper = runpy.run_path(str(here / "adaptive_block_size_1252.py"))
    sweep = runpy.run_path(str(here / "score_qualification_1567_1568.py"))["run_sweep"]
    case, precision, _ = helper["profile_case"](args.material, args.energy, args.tilt, args.block)
    original = EmissionAdapter.evaluate
    min_rows = int(os.environ.get("MIN_ROWS", "65536"))
    if min_rows < 1:
        raise ValueError("MIN_ROWS must be positive")
    complete = False

    def evaluate(adapter, batch, slot, *, native=False):
        nonlocal complete
        if complete:
            raise SweepFinished
        if (
            not native
            and slot == "brem_wide"
            and batch.electron_band_weights is not None
            and batch.segments["E_keV"].size >= min_rows
        ):
            fixture = {
                "score": lambda: original(adapter, batch, slot, native=native).values,
                "synchronize": cp.cuda.Device().synchronize,
                "memory": lambda: memory_snapshot(cp),
                "pool_bytes": lambda: int(cp.get_default_memory_pool().used_bytes()),
                "pool_limit": lambda limit: pool_limit(cp, limit),
                "metadata": {
                    "profile": os.environ.get("PROFILE"),
                    "material": args.material,
                    "energy_keV": args.energy,
                    "tilt_deg": args.tilt,
                    "block": args.block,
                    "precision": precision.to_dict(),
                    "rows": int(batch.segments["E_keV"].size),
                    "primaries": int(batch.segments["Ne"]),
                    "photon_nodes": int(batch.energy_eV.size),
                    "backend": "rocm" if cp.cuda.runtime.is_hip else "cuda",
                },
            }
            sweep(
                "band",
                fixture,
                args.output,
                reps=args.reps,
                stopping=args.stopping,
                oom_rows=args.oom_rows,
            )
            complete = True
            raise SweepFinished
        return original(adapter, batch, slot, native=native)

    with patch.object(EmissionAdapter, "evaluate", evaluate), suppress(SweepFinished):
        run_cases([case], max_workers=0, progress=False)
    if not complete:
        raise RuntimeError("no eligible BremsLib band monitor batch; check profile and MIN_ROWS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("energy", type=float)
    parser.add_argument("tilt", type=float)
    parser.add_argument("block", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--stopping", help="Precision keywords (JSON) for stopping checks")
    parser.add_argument("--oom-rows", type=int, help="force a capped-pool OOM at this row cap")
    args = parser.parse_args()
    if args.block < 1 or args.reps < 1:
        parser.error("block and reps must be positive")
    run(args)


if __name__ == "__main__":
    main()
