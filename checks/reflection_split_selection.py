"""Paired CPU FP64 selector probes for #1774 and #1776 on the #1689 scene.

Use a separate watchdog process for each population, for example:

    PYRITE_MC_BACKEND=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
      timeout -k 5s 95s pixi run --locked python \
      checks/reflection_split_selection.py reuse 168901 split

The first pass warms the selector. The next four alternate baseline/candidate
in ABBA order on the same frozen tracks. Peak RSS is process high-water RSS
in KiB. The reuse arm caches filtered stratum rows with a separate 64 MiB
payload cap. It evaluates only the requested shells, with no speculative
shells past the stopping point. The diagnostic final axis is for paired
scoring parity, with no resolved-grid or tail qualification.
"""

import argparse
import json
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from detector_cone_acceptance_379 import _small, build

from pyrite._backend import BACKEND, REAL
from pyrite.montecarlo.runner import case_driver as driver
from pyrite.montecarlo.runner import cone_split_strata as strata
from pyrite.montecarlo.runner import electron_blocks as eb
from pyrite.montecarlo.runner import emission_adapters as adapters
from pyrite.montecarlo.runner import reflection_cutoff as rc
from pyrite.montecarlo.runner._selection_profile import selection_profile
from pyrite.montecarlo.runner.emission import _brem_wide_from_segments
from pyrite.montecarlo.runner.lattice_share import SelectionContinuum, continuum_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["budget", "reuse"])
    parser.add_argument("seed", type=int)
    parser.add_argument("population", choices=["analog", "split", "multipart"])
    args = parser.parse_args()
    if BACKEND.xp is not np or REAL is not np.float64:
        parser.error("this probe requires the CPU FP64 backend")
    scene = SimpleNamespace(
        material="hbn",
        energy_keV=5000,
        thickness_ang=1e7,
        tilt=10,
        azimuth=100,
        cone_factor=8,
        target_weight=3.125e-5,
        min_energy_fraction=0.4,
        angle_scale=1.0,
        max_copies_per_electron=1024,
        line_resolution=None,
    )
    original_inputs = driver.case_spectrum_inputs

    def no_grid(case, segments, ne, ne_brem, **_):
        return original_inputs(case, segments, ne, ne_brem, resolve_grid=False)

    n = 8 if args.experiment == "budget" else 2
    case = build(scene, n, args.seed, args.population != "analog")
    with patch.object(driver, "case_spectrum_inputs", no_grid):
        tp = driver._transport_case(case, transport_core="per-electron")
    segments = tp["segs"]
    kwargs = (case.get("abs_layers"), tp.get("groove"))
    axis = np.array([50.0, 1000.0, 20000.0])
    batch = adapters.EmissionBatch(
        segments, axis, case, tp["n_hat"], *kwargs, electron_limit=n, table_cache={}
    )
    emission = adapters.select_emission(case)
    original_counts = eb.family_row_counts
    primary = np.bincount(segments["elec_id"], minlength=n)
    actual = original_counts(segments, n)
    threshold = max(1, int(primary.sum() * 0.75))
    print(
        json.dumps(
            dict(
                event="tracks",
                primary=primary.tolist(),
                actual=actual.tolist(),
                rows=threshold,
                seed=args.seed,
                population=args.population,
            )
        ),
        flush=True,
    )

    original_strata = strata.copy_strata
    original_share = SelectionContinuum.share
    parts = None
    if args.population == "multipart":
        frozen_parts = list(eb.iter_sized_electron_blocks(segments, lambda: int(primary[0])))
        parts = partial(iter, frozen_parts)
    reference = None
    choices = {}
    for arm in ("warm", "baseline", "candidate", "candidate", "baseline"):
        cache = {}
        shares = []
        extra_bytes = 0
        hits = 0

        def measured_share(self, layer, hkls, shares=shares):
            value = original_share(self, layer, hkls)
            shares.append((layer, len(hkls), value))
            return value

        def cached_strata(rows, norm, cache=cache):
            nonlocal extra_bytes, hits
            record = rows.get("cone_split")
            if record is None or record.get("copies") is None:
                return
            key = (id(record["copies"]), record.get("parent_range"), norm)
            if key in cache:
                hits += 1
                yield from cache[key]
                return
            views = list(original_strata(rows, norm))
            size = sum(
                v.nbytes
                for _, view, _ in views
                for k, v in view.items()
                if isinstance(v, np.ndarray) and v is not record["copies"].get(k)
            )
            if extra_bytes + size <= 64 * 1024**2:
                cache[key] = views
                extra_bytes += size
            yield from views

        t0 = perf_counter()
        before = getrusage(RUSAGE_SELF).ru_maxrss
        with ExitStack() as stack:
            stack.enter_context(patch.object(SelectionContinuum, "share", measured_share))
            if args.experiment == "budget" and arm in {"warm", "baseline"}:
                stack.enter_context(
                    patch.object(
                        eb,
                        "family_row_counts",
                        lambda block, cap: original_counts(
                            {k: v for k, v in block.items() if k != "cone_split"}, cap
                        ),
                    )
                )
            if args.experiment == "reuse" and arm == "candidate":
                stack.enter_context(patch.object(strata, "copy_strata", cached_strata))
            phases = stack.enter_context(selection_profile())
            chosen, record = rc.select_batch_reflections(
                emission,
                batch,
                n,
                rows=threshold if args.experiment == "budget" else None,
                parts=parts,
            )
        chosen_hkls = _small(chosen["hkl_list"])
        print(
            json.dumps(
                dict(
                    event=arm,
                    wall=perf_counter() - t0,
                    phases=phases,
                    rss_before_kib=before,
                    peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                    cache_bytes=extra_bytes,
                    hits=hits,
                    shares=shares,
                    selection=_small(record),
                    hkls=chosen_hkls,
                )
            ),
            flush=True,
        )
        if arm == "baseline":
            reference = chosen_hkls, shares
        if arm == "candidate" and args.experiment == "reuse":
            assert (chosen_hkls, shares) == reference

        if arm == "baseline" and "baseline_choice" not in choices:
            choices["baseline_choice"] = chosen, record
        if arm == "candidate" and "candidate_choice" not in choices:
            choices["candidate_choice"] = chosen, record

    if args.experiment == "reuse":
        grid = np.geomspace(50.0, 20000.0, 256)
        scored = []
        for chosen, record in choices.values():
            corrected = continuum_case(case, record)
            continuum = _brem_wide_from_segments(
                segments, grid, corrected, tp["n_hat"], *kwargs, Ne=n
            )
            lines = emission.cxr.evaluate(
                replace(batch, case=chosen, energy_eV=grid, table_cache={}), "spec"
            ).values
            scored.append((continuum, lines))
        for reference, candidate in zip(*scored, strict=True):
            np.testing.assert_array_equal(reference, candidate)
        print(json.dumps(dict(event="final-parity", nodes=grid.size, exact=True)), flush=True)


if __name__ == "__main__":
    main()
