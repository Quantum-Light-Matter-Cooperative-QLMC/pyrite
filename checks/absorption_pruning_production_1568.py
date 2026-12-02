"""Qualify production absorption pruning on joined and streamed scoring (#1568).

Scores one production case through ``_spectrum_case`` and live streamed
blocks, with and without the ``absorption_pruning`` case record that
``Numerics(absorption_pruning=...)`` lowers. Joined arms share one transport;
streamed arms transport with the same seed. Reports continuum error metrics
(integrated, peak-normalized, relative above a spectral floor, and bands
around requested absorption edges), line/characteristic identity, warm
timing (whole spectrum phase, and the final-continuum phase alone: the
headline for non-CXR workloads), admission records and memory snapshots. Run on an allocated GPU.

``--lines`` (#1600) also prunes final incoherent CXR lines: the ``spec``
line spectrum is then reported with the same error metrics, and the line
phase (selection, audits and the final line score) is timed separately.

Validation: absorption-pruning-escape-bound
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np


def continuum_errors(reference, candidate, grid, edges_keV, floor):
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    width = np.gradient(grid)
    deficit = ref - cand
    peak = float(ref.max())
    above = ref > floor * peak
    out = {
        "integrated_rel_deficit": float((deficit * width).sum() / (ref * width).sum()),
        "peak_normalized_max_abs": float(np.abs(deficit).max() / peak),
        "min_deficit_over_peak": float(deficit.min() / peak),
        "peak_height_rel": float((cand.max() - peak) / peak),
        "peak_position_equal": int(ref.argmax()) == int(cand.argmax()),
        "spectral_floor": floor,
        "max_rel_above_floor": float(np.max(np.abs(deficit[above]) / ref[above])),
        "bit_identical": bool(np.array_equal(ref, cand)),
    }
    bands = {}
    for edge in edges_keV:
        select = np.abs(grid - 1e3 * edge) <= 2e3
        if select.any():
            bands[f"{edge:g} keV +-2 keV"] = {
                "nodes": int(select.sum()),
                "rel_deficit": float(
                    (deficit[select] * width[select]).sum() / (ref[select] * width[select]).sum()
                ),
                "max_rel": float(np.max(np.abs(deficit[select]) / np.maximum(ref[select], 1e-300))),
            }
    out["edge_bands"] = bands
    return out


def _host(value):
    from pyrite._backend import _to_cpu

    return np.asarray(_to_cpu(value))


def _timed(call, synchronize):
    synchronize()
    start = perf_counter()
    out = call()
    synchronize()
    return out, perf_counter() - start


def _lines_equal(reference, candidate):
    """Bit identity and peak-normalized difference of the unpruned line spectra."""
    out = {}
    for key in ("spec", "spec_characteristic"):
        ref, cand = _host(reference[key]), _host(candidate[key])
        peak = float(np.max(np.abs(ref))) or 1.0
        out[key] = {
            "bit_identical": bool(np.array_equal(ref, cand)),
            "peak_normalized_max_abs": float(np.max(np.abs(ref - cand)) / peak),
        }
    return out


@contextmanager
def continuum_timer(synchronize, seconds):
    """Time every final-continuum scope; the analog arm enters it as a no-op.

    That scope wraps exactly the final continuum evaluation, so the summed time
    excludes CXR lines, characteristic lines and transport: the cost a
    non-crystalline (no CXR) workload pays for its whole emission spectrum.
    """
    from pyrite.montecarlo.runner import absorption_pruning as owner

    original = owner.final_continuum_pruning

    @contextmanager
    def timed(case, sink):
        synchronize()
        start = perf_counter()
        with original(case, sink):
            yield
        synchronize()
        seconds.append(perf_counter() - start)

    owner.final_continuum_pruning = timed
    try:
        yield
    finally:
        owner.final_continuum_pruning = original


@contextmanager
def line_timer(synchronize, seconds):
    """Time the whole line phase: selection, audits and the final line score."""
    from pyrite.montecarlo.runner import case_driver as owner

    original = owner._line_phase

    def timed(*args, **kwargs):
        synchronize()
        start = perf_counter()
        out = original(*args, **kwargs)
        synchronize()
        seconds.append(perf_counter() - start)
        return out

    owner._line_phase = timed
    try:
        yield
    finally:
        owner._line_phase = original


def _line_errors(args, reference, candidate):
    """Line-spectrum error metrics when lines are pruned, else ``None``."""
    if not args.lines:
        return None
    grid = _host(reference["E_grid"])
    return continuum_errors(
        _host(reference["spec"]), _host(candidate["spec"]), grid, args.edge, args.floor
    )


@contextmanager
def setup_scope(args, arm, records):
    """Reuse photon-independent continuum setup across the pruned arm's blocks."""
    if not (args.setup_reuse and arm == "pruned"):
        yield
        return
    from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override

    with brem_setup_override() as stats:
        yield
    records.append({"calls": dict(stats.calls), "hits": dict(stats.hits)})


def joined(case, pruned_case, args, synchronize):
    from score_qualification_1567_1568 import realized_transport

    from pyrite.montecarlo import runner

    transport, transport_s = _timed(
        lambda: runner._transport_case(case, transport_core=args.core), synchronize
    )
    adaptive = realized_transport(transport)
    runner._spectrum_case(case, transport)  # warm
    runner._spectrum_case(pruned_case, transport)
    times = {"analog": [], "pruned": []}
    continuum = {"analog": [], "pruned": []}
    lines = {"analog": [], "pruned": []}
    setups = []
    outputs = {}
    for rep in range(args.reps):
        order = [("analog", case), ("pruned", pruned_case)]
        for name, scored in order[:: -1 if rep % 2 else 1]:
            phase, line_phase = [], []
            with (
                continuum_timer(synchronize, phase),
                line_timer(synchronize, line_phase),
                setup_scope(args, name, setups),
            ):
                outputs[name], seconds = _timed(
                    lambda scored=scored: runner._spectrum_case(scored, transport), synchronize
                )
            times[name].append(seconds)
            continuum[name].append(sum(phase))
            lines[name].append(sum(line_phase))
    grid = _host(outputs["analog"]["E_grid_brem"])
    return {
        "transport_seconds": transport_s,
        "adaptive_sampling": adaptive,
        "realized_primaries": {k: int(transport[k]) for k in ("Ne_lines", "Ne_brem")},
        "rows": int(transport["segs"]["L_ang"].size),
        "brem_nodes": int(grid.size),
        "spectrum_seconds": times,
        "median_speedup": float(np.median(times["analog"]) / np.median(times["pruned"])),
        "continuum_seconds": continuum,
        "setup_reuse": setups[-1] if setups else None,
        "continuum_speedup": float(np.median(continuum["analog"]) / np.median(continuum["pruned"])),
        "continuum": continuum_errors(
            _host(outputs["analog"]["brem_wide"]),
            _host(outputs["pruned"]["brem_wide"]),
            grid,
            args.edge,
            args.floor,
        ),
        "line_seconds": lines,
        "line_speedup": float(np.median(lines["analog"]) / max(np.median(lines["pruned"]), 1e-300)),
        "lines": _line_errors(args, outputs["analog"], outputs["pruned"]),
        "lines_bit_identical": _lines_equal(outputs["analog"], outputs["pruned"]),
        "absorption_pruning": outputs["pruned"].get("absorption_pruning"),
    }, outputs


def streamed(case, pruned_case, joined_outputs, args, synchronize):
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed

    def strip(scored):
        scored = dict(scored)
        scored.pop("line_grid_policy", None)  # live streaming needs an explicit line grid
        return scored

    analog, analog_s = _timed(
        lambda: run_case_streamed(strip(case), args.block, transport_core=args.core), synchronize
    )
    pruned, pruned_s = _timed(
        lambda: run_case_streamed(strip(pruned_case), args.block, transport_core=args.core),
        synchronize,
    )
    grid = _host(analog["E_grid_brem"])
    out = {
        "block_electrons": args.block,
        "transport_and_score_seconds": {"analog": analog_s, "pruned": pruned_s},
        "continuum": continuum_errors(
            _host(analog["brem_wide"]), _host(pruned["brem_wide"]), grid, args.edge, args.floor
        ),
        "lines": _line_errors(args, analog, pruned),
        "lines_bit_identical": _lines_equal(analog, pruned),
        "absorption_pruning": pruned.get("absorption_pruning"),
    }
    reference = joined_outputs["pruned"]
    if np.array_equal(_host(reference["E_grid_brem"]), grid):
        joined_brem = _host(reference["brem_wide"])
        out["pruned_vs_joined_pruned_max_rel"] = float(
            np.max(
                np.abs(_host(pruned["brem_wide"]) - joined_brem) / np.maximum(joined_brem, 1e-300)
            )
        )
    return out


def production_case(args):
    """The crystal case under the resonance-population line bandwidth."""
    from pyrite.energy_grid.bandwidth_check import build_case

    return dict(
        build_case(
            args.material,
            args.energy,
            dict(
                thickness_ang=args.thickness,
                tilt_deg=args.tilt,
                tilt_azim_deg=args.azimuth,
                n_electrons=args.primaries,
            ),
            seed=args.seed,
            resolution="local",
            inelastic_model=args.inelastic_model,
            straggling=False if args.inelastic_model == "continuous" else None,
        )
    )


def no_cxr_case(args):
    """The same target lowered as ``Physics(cxr_source="none")`` lowers it.

    That route carries no reflection selection or line-grid policy; setting
    ``cxr_source`` on a crystal case instead keeps reflection selection,
    which then enumerates every shell of an all-zero line yield.
    """
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    sweep = material_sweep(
        args.material,
        thickness_ang=args.thickness,
        energy_keV=args.energy,
        tilt_deg=args.tilt,
        tilt_azim_deg=args.azimuth,
    )
    case = dict(
        build_cases(
            sweep,
            n_electrons=args.primaries,
            n_electrons_brem=args.primaries,
            inelastic_model=args.inelastic_model,
            straggling=False if args.inelastic_model == "continuous" else None,
            cxr_source="none",
        )[0]
    )
    case["seed"] = int(args.seed)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threshold", type=float, default=1e-8)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--lines", action="store_true", help="also prune final incoherent CXR lines (#1600)"
    )
    parser.add_argument("--core", default="per-electron")
    parser.add_argument("--block", type=int, default=8, help="streamed electrons per block")
    parser.add_argument("--no-streamed", action="store_true")
    parser.add_argument(
        "--setup-reuse",
        action="store_true",
        help="pruned joined arm reuses photon-independent setup across photon blocks",
    )
    parser.add_argument(
        "--no-cxr",
        action="store_true",
        help="score no CXR lines (cxr_source='none'), as a non-crystalline workload does",
    )
    parser.add_argument(
        "--adaptive",
        metavar="POLICY",
        help="adaptive stopping Precision as JSON text or a JSON file; max_histories "
        "defaults to --primaries; joined arms only (implies --no-streamed)",
    )
    parser.add_argument("--floor", type=float, default=1e-9, help="relative-error floor / peak")
    parser.add_argument(
        "--edge", type=float, action="append", default=[], help="absorption edge, keV"
    )
    parser.add_argument(
        "--inelastic-model", default="shell-soft-hard", choices=("shell-soft-hard", "continuous")
    )
    args = parser.parse_args()
    if min(args.reps, args.primaries, args.block) < 1:
        parser.error("reps, primaries and block must be positive")
    if args.lines and args.no_cxr:
        parser.error("--lines needs CXR lines; drop --no-cxr")
    if args.adaptive is not None:
        args.no_streamed = True  # live streamed blocks do not consume a frozen adaptive population

    from pyrite._absorption_pruning import AbsorptionPruning
    from pyrite._backend import REAL, xp
    from pyrite.validation.check_records import current_revision

    case = (no_cxr_case if args.no_cxr else production_case)(args)
    from score_qualification_1567_1568 import adaptive_case

    case = adaptive_case(case, args.adaptive, args.primaries)
    policy = AbsorptionPruning(threshold=args.threshold, lines=args.lines)
    pruned_case = {**case, "absorption_pruning": policy.to_dict()}
    gpu = xp.__name__ == "cupy"
    synchronize = xp.cuda.Device().synchronize if gpu else (lambda: None)
    report = {
        "issue": 1568,
        "procedure": "checks/absorption_pruning_production_1568.py",
        "revision": current_revision(),
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "policy": policy.to_dict(),
        "backend": ("rocm" if xp.cuda.runtime.is_hip else "cuda") if gpu else xp.__name__,
        "precision": np.dtype(REAL).name,
        "bremsstrahlung_model": case.get("bremsstrahlung_model"),
    }
    report["joined"], outputs = joined(case, pruned_case, args, synchronize)
    if gpu:
        from brem_band_profile_1567 import memory_snapshot

        report["memory_after_joined"] = memory_snapshot(xp)
    if not args.no_streamed:
        report["streamed"] = streamed(case, pruned_case, outputs, args, synchronize)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("backend", "precision")}, default=str))


if __name__ == "__main__":
    main()
