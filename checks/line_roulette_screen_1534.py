"""Resume a fixed #1295 MoS₂ mass screen across bounded CUDA allocations.

Only use a private, trusted scratch directory. Transport replays from the
start. Cache the measured selection and complete block audits, then let
LineScreen reconstruct the pilot threshold, draws and aggregate truncation
audit in primary order. Suppress weighted line reduction and discard all
spectra. Neither the cache nor its timings qualify production block restart,
resolved spectra, or FOM.
"""

import argparse
import hashlib
import json
import os
import runpy
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyrite._backend import BACKEND, REAL, _to_cpu
from pyrite._line_roulette import LineRoulette
from pyrite._util.hashing import file_sha256
from pyrite._util.io import atomic_write_text
from pyrite.montecarlo.runner import cxr_grid, stream_checkpoint, streamed_selection
from pyrite.montecarlo.runner.case_tables import case_table_markers
from pyrite.montecarlo.runner.electron_blocks import (
    _SEG_ARRAYS,
    _electron_ids,
    iter_electron_blocks,
)
from pyrite.montecarlo.runner.line_grid_spill import GridSpillPolicy
from pyrite.montecarlo.runner.line_roulette import LineScreen, roulette_uniforms
from pyrite.montecarlo.runner.shard_scoring import _canonical, _plan_digest
from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
from pyrite.montecarlo.spectrum import diffracted_brem

BENCH = runpy.run_path(str(Path(__file__).with_name("line_roulette_selection_1295.py")))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _segments(blocks):
    """Bind cached work to the replayed trajectories, including row order."""
    digest = hashlib.sha256()
    for block in blocks:
        for name in _SEG_ARRAYS:
            if name in block and block[name] is not None:
                data = np.ascontiguousarray(_to_cpu(block[name]))
                digest.update(_canonical((name, data.shape, data.dtype.str)).encode())
                digest.update(data.view(np.uint8))
    return digest.hexdigest()


class _Capture:
    def __init__(self, out, identity, case, block, core, revision, workload):
        self.out = out
        self.path = out / "screen.json"
        self.state = dict(
            identity=identity,
            sha=revision,
            seed=case["seed"],
            policy=case["line_roulette"],
            grid_policy=case.get("line_grid_policy"),
            workload=workload,
            histories=case["Ne"],
            block=block,
            core=core,
            passes=[],
            complete=False,
        )
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
            if self.state["identity"] != identity:
                raise ValueError("screen identity changed, use a separate output directory")
            if self.state["complete"]:
                raise FileExistsError("screen already complete")
        self.select = streamed_selection._select_on_blocks
        self.measure = LineScreen._screen_parts
        self.screen = None
        self.axis = None
        self.save()

    def save(self):
        atomic_write_text(self.path, _canonical(self.state) + "\n")

    def cached(self, name, inputs, compute):
        """Publish the checksum only after the entire trusted record is durable."""
        path = self.out / name
        records = self.axis["records"]
        if name in records:
            meta = records[name]
            if meta["inputs"] != inputs or file_sha256(path) != meta["sha256"]:
                raise ValueError(f"screen input or checksum mismatch for {name}")
            print("reusing", name, flush=True)
            return stream_checkpoint.read_state(path)
        value, elapsed = BENCH["_timed"](compute)
        stream_checkpoint.atomic_state(path, value)
        records[name] = dict(inputs=inputs, sha256=file_sha256(path), seconds=elapsed)
        self.save()
        print("saved", name, elapsed, flush=True)
        return value

    def selection(self, case, inputs, blocks, rows):
        grid = inputs["E_grid"]
        key = _plan_digest(grid, None)
        # A genuine production axis extension owns a fresh set of records.
        if self.axis is None or self.axis["grid"] != key:
            passes = self.state["passes"]
            index = 0 if self.axis is None else self.axis["index"] + 1
            if index == len(passes):
                passes.append(dict(index=index, grid=key, records={}))
            self.axis = passes[index]
            if self.axis["grid"] != key:
                raise ValueError("screen grid changed on replay")
        selected = self.cached(
            f"selection-{self.axis['index']}",
            _digest((self.state["identity"], key, rows, _segments(blocks))),
            lambda: self.select(case, inputs, blocks, rows),
        )
        plan = _plan_digest(grid, selected)
        if self.axis.setdefault("plan", plan) != plan:
            raise ValueError("selected domain changed on replay")
        self.axis["selection"] = selected[1]
        self.save()
        return selected

    def masses(self, screen, batch, parts, band, caller, *, single):
        self.screen = screen
        ids = _electron_ids(batch.segments)
        start, stop = int(ids.min()), int(ids.max()) + 1
        key = _digest((self.axis["plan"], band, _segments([batch.segments])))
        audit = self.cached(
            f"mass-{self.axis['index']}-{start}-{stop}",
            key,
            lambda: self.measure(screen, batch, parts, band, caller, single=single),
        )
        # On a hit _screen never ran to set its provenance.
        if screen._grid is None:
            screen._grid = np.array(band, dtype=float)
        return audit

    def finish(self, result):
        screen = self.screen
        if screen is None or not (screen.rows > 0).all():
            raise ValueError("incomplete primary population")
        mass, p, kept = screen.mass, screen.probability, screen.kept
        if not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("invalid primary mass")
        if result["line_roulette"] != screen.record():
            raise ValueError("screen summary mismatch")
        draws = roulette_uniforms(screen.seed, np.arange(screen.n))
        np.testing.assert_array_equal(kept, (mass > 0) & (draws < p))
        path = self.out / "population.npz"
        temporary = self.out / "pending.npz"
        np.savez(temporary, mass=mass, rows=screen.rows, p=p, kept=kept, grid=result["E_grid"])
        temporary.replace(path)
        self.state.update(
            complete=True,
            population_sha256=file_sha256(path),
            screen=screen.record(),
            selection=result["reflection_selection"],
            grid_pass=result.get("_streamed_line_grid_pass"),
            grid_audit=(result.get("line_grid_resolved") or {}).get("truncation_audit"),
            analog_tail=BENCH["diagnostics"](mass),
            roulette_tail=BENCH["diagnostics"](mass * kept / p),
        )
        self.save()
        return self.state


@contextmanager
def _screen_resources(case):
    """Keep the separate uniform ceiling experiment within host and device memory."""
    policy = case.get("line_grid_policy") or {}
    if policy.get("bandwidth", {}).get("policy") != "kinematic-ceiling":
        yield None
        return
    if (
        policy["resolution"]["policy"] != "sinc-oversampled"
        or policy.get("quadrature") != "bin-mean"
    ):
        raise ValueError("ceiling screen requires sinc-oversampled bin means")

    over_budget = cxr_grid.uniform_over_budget
    depth_weights = diffracted_brem.dbr_depth_weights

    def require_uniform(*args, **kwargs):
        if (count := over_budget(*args, **kwargs)) is not None:
            raise ValueError(f"uniform ceiling requires {count} points, refusing local refinement")

    def bounded_depth_weights(segments, *args, **kwargs):
        # Job 25636 exhausted the GPU pool in the DBR angular gather. Keep
        # the incident normalization and the line screen's block boundaries.
        total = None
        for part in iter_electron_blocks(segments, 4):
            values = depth_weights(part, *args, **kwargs)
            total = values if total is None else [a + b for a, b in zip(total, values, strict=True)]
        return total

    with (
        patch.object(cxr_grid, "uniform_over_budget", require_uniform),
        patch.object(diffracted_brem, "dbr_depth_weights", bounded_depth_weights),
    ):
        yield GridSpillPolicy(threshold_bytes=0)


def capture(case, block, core, out, revision, *, workload=None):
    """One writer per pinned population. Only the final archive is portable."""
    identity = _digest(
        (
            revision,
            workload,
            case,
            case_table_markers(case),
            block,
            core,
            BACKEND.name,
            str(REAL),
            np.__version__,
        )
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a+b") as lock:
        stream_checkpoint._lock(lock)
        cache = _Capture(out, identity, case, block, core, revision, workload)

        def measure(screen, *args, **kwargs):
            return cache.masses(screen, *args, **kwargs)

        with (
            _screen_resources(case) as spill,
            patch.object(cxr_grid, "cached_coordinates", return_value=None),
            patch.object(streamed_selection, "_select_on_blocks", cache.selection),
            patch.object(LineScreen, "_screen_parts", measure),
            patch.object(LineScreen, "_score_selected", return_value=None),
        ):
            result = run_case_streamed(case, block, transport_core=core, spill=spill)
        return cache.finish(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("offset", type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not args.out.resolve().is_relative_to(root / "scratch"):
        parser.error("use a private directory under scratch/")
    revision = json.loads((root / ".pyrite-deployment.json").read_text())["revision"]
    if BACKEND.name != "cuda" or np.dtype(REAL) != np.float64:
        parser.error("requires FP64 CUDA")
    if os.environ["PROFILE"] != "thick_hiE_1295_45deg":
        parser.error("requires the thick_hiE_1295_45deg fixture")
    case = BENCH["_production_pair_case"]("mos2", 1000, 15, 2048, args.offset)
    case["line_roulette"] = LineRoulette(
        keep_fraction=0.25, floor=0.25, pilot_histories=16
    ).to_dict()
    workload = dict(
        profile=os.environ["PROFILE"],
        material="mos2",
        energy_keV=1000,
        tilt_deg=15,
        offset=args.offset,
    )
    state = capture(case, 128, "cuda", args.out, revision, workload=workload)
    print(state["analog_tail"], state["roulette_tail"], flush=True)


if __name__ == "__main__":
    main()
