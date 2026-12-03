"""Warm no-CXR continuum and characteristic scoring baselines (#1587).

Usage (allocated GPU; FP64 with PYRITE_FP64=1):
    python checks/no_cxr_scoring_1587.py au out.json --repeats 5

One transport per workload, lowered through ``Physics(cxr_source="none")``
from a scene, so the CXR adapter is ``_no_cxr``: no reflection selection,
no line pass. The script asserts that and evaluates the CXR slot once to
prove it scores zeros. On the frozen trajectory it times, separately and
in production form:

- ``brem_spectrum``: final continuum on the continuum grid;
- ``brem_band``: per-primary continuum band over the whole continuum grid;
- ``characteristic_case_grid``: characteristic lines on the case line grid
  (what production scores). Before #1616 that was the 50-150 eV
  placeholder axis; since then it is the continuum grid, so this stage
  repeats the next one;
- ``characteristic_brem_grid``: characteristic lines on the continuum grid,
  where the target's K/L lines fall;
- ``characteristic_band``: per-primary characteristic band over that grid.

Each stage is warmed once (its output kept as the replay reference), then
timed in ``--repeats`` matched pairs of two back-to-back calls, stage order
reversed on odd repeats. Every call is fenced by device synchronization and
records the fused FP64 dispatch counters (``fp64_fused_observe``, with
refusals) and allocator snapshots. Pair ratios bound run-to-run spread.
The catalog keys (au, cu, alpha_quartz, tungsten) are crystalline entries
used only as composition and density proxies for amorphous-like targets: the
public scene API refuses amorphous entrance media, and with no CXR (no lines
scored) the transport and scorers see only composition and density. The Au,
Cu and alpha-quartz workloads use the continuous inelastic model with Urban
straggling (no conduction-band data); the thick-W bridge keeps the #1576
shell-soft-hard default.
Measurement record only; no gate and no physics claim.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

WORKLOADS = {
    # name: (catalog key, keV, angstrom, histories, inelastic model)
    "au": ("au", 1000.0, 1e7, 128, "continuous"),
    "cu": ("cu", 1000.0, 1e7, 128, "continuous"),
    "alpha-quartz": ("alpha_quartz", 1000.0, 1e7, 128, "continuous"),
    "thick-w": ("tungsten", 1000.0, 1e7, 128, "shell-soft-hard"),
}
TRANSPORT_CORE = "per-electron"  # recorded in the report; not the "auto" default
STAGES = (
    "brem_spectrum",
    "brem_band",
    "characteristic_case_grid",
    "characteristic_brem_grid",
    "characteristic_band",
)


def build(workload, histories, seed, thickness_ang=None):
    """One ``cxr_source="none"`` case lowered from a scene, as ``simulate`` does."""
    from pyrite.campaign.geometry import Footprint, Slab
    from pyrite.campaign.lowering import build_case
    from pyrite.campaign.model import Numerics, Physics, Scene
    from pyrite.campaign.sweep import BeamSpec
    from pyrite.config import FixedSampling
    from pyrite.detectors import Detector

    material, energy, thickness, default_histories, inelastic = WORKLOADS[workload]
    histories = histories or default_histories
    thickness = thickness_ang or thickness
    target = Slab(
        material, thickness, tilt_deg=10.0, tilt_azim_deg=100.0, footprint=Footprint(5.0, 5.0)
    )
    scene = Scene(beam=BeamSpec(energy_keV=energy), target=target, detector=Detector())
    models = (
        {} if inelastic == "shell-soft-hard" else dict(inelastic_model=inelastic, straggling=True)
    )
    case = build_case(
        scene,
        Numerics(sampling=FixedSampling(cxr_histories=histories, brem_histories=histories)),
        physics=Physics(cxr_source="none", **models),
    )
    case = dict(case)
    case["seed"] = int(seed)
    return case, dict(material=material, energy_keV=energy, thickness_ang=thickness,
                      histories=histories, inelastic_model=inelastic)  # fmt: skip


def stages(case, transport, segments):
    """Zero-argument production scoring calls on the frozen trajectory."""
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.runner.adaptive import band_weights
    from pyrite.montecarlo.runner.emission_adapters import (
        EmissionBatch,
        _no_cxr,
        select_emission,
    )
    from pyrite.montecarlo.runner.lattice_share import continuum_case

    emission = select_emission(case)
    if case.get("cxr_source") != "none" or emission.cxr.score is not _no_cxr:
        raise RuntimeError("workload must select the _no_cxr adapter")
    if case.get("hkl_list") or case.get("reflection_selection") is not None:
        raise RuntimeError("cxr_source='none' case still carries reflections")
    line_grid = np.asarray(_to_cpu(transport["E_grid"]), dtype=float)
    brem_grid = np.asarray(_to_cpu(transport["E_brem"]), dtype=float)
    n_brem = int(transport["Ne_brem"])
    context = (transport["n_hat"], case.get("abs_layers"), transport.get("groove"))
    base = EmissionBatch(segments, line_grid, case, *context, electron_limit=n_brem)
    cxr = np.asarray(_to_cpu(emission.cxr.evaluate(base, "spec").values))
    if cxr.shape != line_grid.shape or np.any(cxr != 0.0):
        raise RuntimeError("no-CXR adapter scored nonzero line work")
    band = (float(brem_grid[0]), float(brem_grid[-1]))
    q = band_weights(brem_grid, *band)
    brem = replace(base, case=continuum_case(case, None), energy_eV=brem_grid)

    def continuum(**changes):
        return lambda: emission.continuum.evaluate(replace(brem, **changes), "brem_wide").values

    def characteristic(**changes):
        # A fresh preparation cache per call, as one production case pays it.
        return lambda: (
            emission.characteristic.evaluate(
                replace(base, table_cache={}, **changes), "spec_characteristic"
            ).values
        )

    calls = {
        "brem_spectrum": continuum(),
        "brem_band": continuum(electron_band_weights=q),
        "characteristic_case_grid": characteristic(),
        "characteristic_brem_grid": characteristic(energy_eV=brem_grid),
        "characteristic_band": characteristic(energy_eV=brem_grid, characteristic_band_eV=band),
    }
    report_grids = dict(line_grid=line_grid, brem_grid=brem_grid)
    shape = dict(line_nodes=int(line_grid.size), line_grid_eV=[line_grid[0], line_grid[-1]],
                 brem_nodes=int(brem_grid.size), brem_grid_eV=list(band),
                 cxr_adapter="_no_cxr", cxr_max_abs=float(np.max(np.abs(cxr))))  # fmt: skip
    return calls, shape, report_grids


def measure(backend, call):
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

    backend.synchronize()
    before = backend.allocator_stats()
    with fp64_fused_observe() as dispatch:
        start = perf_counter()
        values = call()
        backend.synchronize()
        seconds = perf_counter() - start
    out = np.array(_to_cpu(values), dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise RuntimeError("scoring returned non-finite values")
    record = dict(seconds=seconds, dispatch=dispatch, pool_before=before,
                  pool_after=backend.allocator_stats())  # fmt: skip
    return out, record


def summarize(pairs):
    """Spread of one stage's warm calls.

    ``resolves_5pct`` (strict) needs the whole min-max range under 5% of the
    median. ``resolves_5pct_se`` asks whether two equal-size runs could tell
    a 5% shift from noise: twice the standard error of a difference of two
    medians, 2 * sqrt(2) * 1.2533 * sd / sqrt(n), relative to the median.
    It treats all ``2 * repeats`` calls as independent, but they come in
    back-to-back pairs on one warm state, so it is an optimistic (lower)
    bound on the error; ``pair_ratio_max_dev`` shows the within-pair spread.
    """
    times = np.array([t for pair in pairs for t in pair])
    ratios = [a / b for a, b in pairs]
    mid = float(np.median(times))
    rel_sd = float(times.std(ddof=1) / mid) if times.size > 1 else float("nan")
    rel_se_diff = 2.0 * np.sqrt(2.0) * 1.2533 * rel_sd / np.sqrt(times.size)
    return dict(
        median_s=mid, min_s=float(times.min()), max_s=float(times.max()), calls=int(times.size),
        relative_range=float((times.max() - times.min()) / mid),
        relative_sd=rel_sd,
        relative_mad=float(np.median(np.abs(times - mid)) / mid),
        two_se_of_median_difference=float(rel_se_diff),
        pair_ratio_max_dev=max(abs(r - 1.0) for r in ratios),
        resolves_5pct=bool((times.max() - times.min()) / mid < 0.05),
        resolves_5pct_se=bool(rel_se_diff < 0.05),
    )  # fmt: skip


def run(args):
    from pyrite._backend import BACKEND, REAL
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum._brem_fp64_fused import continuum_scoring_provenance
    from pyrite.validation.check_records import current_revision

    case, workload = build(args.workload, args.histories, args.seed, args.thickness)
    BACKEND.synchronize()
    start = perf_counter()
    transport = runner._transport_case(case, transport_core=TRANSPORT_CORE)
    segments = runner._segments_on_device(transport["segs"])
    BACKEND.synchronize()
    transport_s = perf_counter() - start
    calls, shape, grids = stages(case, transport, segments)
    report = dict(
        issue=1587, procedure="checks/no_cxr_scoring_1587.py", revision=current_revision(),
        workload=args.workload, transport_core=TRANSPORT_CORE, **workload, seed=args.seed, repeats=args.repeats,
        backend=BACKEND.name, device=BACKEND.device.name, precision=np.dtype(REAL).name,
        bremsstrahlung_model=case.get("bremsstrahlung_model"),
        continuum_policy=continuum_scoring_provenance(),
        rows=int(segments["L_ang"].size), line_histories=int(transport["Ne_lines"]),
        brem_histories=int(transport["Ne_brem"]), transport_s=transport_s, **shape,
        warmup={}, samples={name: [] for name in STAGES},
    )  # fmt: skip
    report_grids = grids

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False, default=str) + "\n")

    reference = {}
    for name in STAGES:
        reference[name], report["warmup"][name] = measure(BACKEND, calls[name])
    grids = {"brem_spectrum": report_grids["brem_grid"],
             "characteristic_case_grid": report_grids["line_grid"],
             "characteristic_brem_grid": report_grids["brem_grid"]}  # fmt: skip
    # Reductions differ by stage: trapezoid integral over the stage grid for
    # the three spectrum stages, plain node sum for the two band stages (which
    # are per-primary band weights, not spectra). Totals are comparable only
    # within a stage across runs, not across stages.
    report["output_totals"] = {
        name: float(np.trapezoid(values, grids[name]) if name in grids else values.sum())
        for name, values in reference.items()
    }
    save()
    for rep in range(args.repeats):
        for name in STAGES if rep % 2 == 0 else STAGES[::-1]:
            pair = []
            for _ in range(2):
                values, record = measure(BACKEND, calls[name])
                record["replay_bitwise"] = bool(np.array_equal(values, reference[name]))
                pair.append(record)
            report["samples"][name].append(pair)
        save()
    summary = {
        name: summarize([(a["seconds"], b["seconds"]) for a, b in report["samples"][name]])
        for name in STAGES
    }
    for name, entry in summary.items():
        last = report["samples"][name][-1][-1]["dispatch"]
        entry["dispatch_per_call"] = {k: last[k] for k in ("launches", "spectrum_launches",
                                      "band_launches", "reduce_launches", "scored_rows", "refusals")}  # fmt: skip
        entry["replay_bitwise"] = all(
            r["replay_bitwise"] for p in report["samples"][name] for r in p
        )
    spectrum = ("brem_spectrum", "characteristic_brem_grid")
    total = sum(summary[name]["median_s"] for name in spectrum)
    report["summary"] = summary
    report["spectrum_split"] = {name: summary[name]["median_s"] / total for name in spectrum}
    report["dominant_stage"] = max(STAGES, key=lambda name: summary[name]["median_s"])
    report["complete"] = True
    save()
    print(
        json.dumps({k: report[k] for k in ("workload", "backend", "precision", "dominant_stage")})
    )
    for name in STAGES:
        print(
            name,
            f"{summary[name]['median_s']:.4f}s",
            f"range {summary[name]['relative_range']:.3f}",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=WORKLOADS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--histories", type=int, help="override the workload's history count")
    parser.add_argument(
        "--thickness", type=float, help="override thickness [angstrom] (smoke runs)"
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if args.repeats < 1 or (args.histories is not None and args.histories < 1):
        parser.error("repeats and histories must be positive")
    run(args)


if __name__ == "__main__":
    main()
