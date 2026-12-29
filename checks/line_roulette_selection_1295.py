"""Line-mass concentration of the selected set and predicted roulette gain (#1295).

Usage:
  line_roulette_selection_1295.py run MATERIAL E0_KEV TILT_DEG HISTORIES SEED OUT_STEM
  line_roulette_selection_1295.py production MATERIAL E0_KEV TILT_DEG HISTORIES SEED OUT_STEM
  line_roulette_selection_1295.py reducers MATERIAL E0_KEV TILT_DEG HISTORIES SEED OUT_STEM
  line_roulette_selection_1295.py replicates EDGES.npy OUT_STEM PAIR_STEM PAIR_STEM ...
  line_roulette_selection_1295.py replicates-cxr EDGES.npy OUT_STEM PAIR_STEM PAIR_STEM ...
  line_roulette_selection_1295.py predict OUT_STEM.npz [KEEP:FLOOR ...]
  line_roulette_selection_1295.py table OUT_DIR

``run`` resolves one ``PROFILE`` case (default ``cleo_sub_1281``, shipped
under ``XDG_CONFIG_HOME``) at a fixed population exactly as
``reflection_selection_subsample_1281.py`` does, and lets the automatic
reflection selection run on its electron prefix. At the production pass of the
selected set it times, synchronized: the analog production pass (every row,
every selected chunk), a mass-only screen of the same set (what a roulette
screen would cost: exact per-primary line mass, no grid reduction), and the
production pass on the rows of the primaries one roulette arm keeps
(``ARM``, default ``0.1:0.1``). It saves per-primary exact line masses
(``sum w pi / a_w`` over the whole selected set) and row counts to
``OUT_STEM.npz`` and the record to ``OUT_STEM.json``.

``predict`` evaluates, from those masses alone, each ``keep_fraction:floor``
arm of the ``exact-line-mass-two-stratum-v1`` policy (pilot 128, the case
seed's draws): the analog and rouletted variance of the summed line mass
(Eq. ``eq-roulette-variance``), the expected rouletted production cost
``t_screen + t_production * E[rows scored] / rows``, and the production-pass
figure-of-merit gain ``(Var_A T_A) / (Var_R T_R)``; transport and the
fixed prefix selection are excluded, so the whole-case gain is smaller.

``PROBE_MASS_ONLY=1`` stops after the screen: no analog or kept-row pass is
timed (for cases whose production pass takes hours, e.g. the 1 mm MeV scene).
``predict`` then assumes a free screen and production time proportional to rows
scored, so its arm gains and the free-screen optimal bound are upper bounds.

Each record carries ``verdict``: ``pays`` when the free-screen optimal bound
reaches ``GAIN_THRESHOLD`` (1.5x), else ``negative``. ``diagnostics`` reports
the #1339 per-history moment checks (``RunningMoments``: RSE, VOV, SHIFT, tail
slope, FOM) for the analog masses and, per arm, for the realized rouletted
scores ``m_i I_i / p_i``: whether the analog CV is trustworthy at this N, and
whether a rouletted run would still pass the adaptive VOV gate.

For a diagnostic production pair, set PROBE_LEFTOVER_REDUCTION=pairs to
replace automatic sparse reduction of segmented leftover bins on both
selected scoring passes. Check leftover_overrides in each arm and compare
against the same seed with the default auto route before interpreting times.
This check-only override does not change the numerical model identity.

``reducers`` warms pairs and auto on the same roulette case, then times auto,
pairs, pairs, auto. Speedups are auto/pairs for each paired repeat. All
spectra must match the auto warm-up within 5e-5 peak-scaled maximum and
width-weighted relative L1. Repeated seeds measure timing spread only.

CPU postprocessing via ``replicates`` takes completed production pairs and
predeclared energy edges (eV) inside every grid. Exact bin overlap preserves
mass within the chosen window. JSON records excluded mass per seed and arm.
Use ``replicates-cxr`` for the selected lines before adding common diffracted
bremsstrahlung (DBR). Both reports charge DBR to the whole-case cost.
Legacy archives without separate components support only ``replicates``.
Finer bins cannot recover unresolved peaks.
Native-grid yield, centroid, highest peak position, height and FWHM use
full spectra before cropping. Deltas are roulette minus analog, with SE
across paired seeds. Missing crossings leave width unavailable. The highest
peak can switch families. Inspect its energy before comparing heights.
Native roulette/analog ratios use paired 90% Fieller intervals. These are
pointwise diagnostics. An unresolved analog mean precludes a bounded ratio.
JSON gives #879 RSE quantiles and the equal-wall roulette/analog SE ratios
on bins >=1e-3 of the analog mean peak and on weak bins. It also reports
weak-bin errors of the paired mean. NPZ stores per-bin mean density, sample
variance across seeds, paired difference and its SE, and analog/roulette
variance-times-mean-wall ratios (NaN for zero variance in either arm). These are
noisy estimates with few seeds. Inspect VOV before interpreting them.

Yield-level prediction only: per-bin variance can concentrate differently.
Remote GPU only. Engineering evidence for ``line-scoring-roulette``; no
accuracy verdict.
"""

import json
import os
import resource
import runpy
import sys
import time
import traceback
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

os.environ.setdefault("PROFILE", "cleo_sub_1281")
os.environ["PROBE_PRODUCTION"] = "1"
SUB = runpy.run_path(str(Path(__file__).with_name("reflection_selection_subsample_1281.py")))
ARM = tuple(float(v) for v in os.environ.get("ARM", "0.1:0.1").split(":"))
#: Forced device bin-mean reduction (``bin_reduction_override``), e.g. ``auto``
#: for near/far when the Fourier route cannot fit a case; empty keeps the default.
REDUCTION = os.environ.get("PROBE_REDUCTION", "")
#: Stop after the mass-only screen (no timed analog or kept-row pass).
MASS_ONLY = os.environ.get("PROBE_MASS_ONLY", "0") != "0"
PILOT = 128
#: Free-screen optimal bound at or above which roulette is worth pursuing.
GAIN_THRESHOLD = 1.5
#: Default adaptive VOV gate, ``VOV + 1/n <= max_variance_of_variance``.
VOV_GATE = 0.01
DEFAULT_ARMS = [f"{k}:{f}" for k in (0.02, 0.05, 0.1, 0.25) for f in (0.05, 0.1, 0.25, 0.5)]


def _sync():
    SUB["_sync"]()


def _timed(fn):
    _sync()
    t0 = time.perf_counter()
    out = fn()
    _sync()
    return out, time.perf_counter() - t0


def _production_pair_case(material, energy, tilt, n, seed):
    spec, changes, _ = SUB["fixed_case"](material, energy, tilt, n, seed)
    case = replace(spec, **changes).to_dict()
    case.pop("adaptive_precision", None)
    case.update(Ne=n, Ne_brem=n)
    if not (case.get("reflection_selection") or {}).get("automatic"):
        raise ValueError("production benchmark requires automatic reflection selection")
    return case


def _leftover_probe(stack, active):
    """Intercept only automatic sparse subsets, keeping the full Fourier runs."""
    from pyrite.montecarlo.spectrum.cxr import _bin_quadrature as quad

    route = os.environ.get("PROBE_LEFTOVER_REDUCTION", "auto")
    stats = dict(leftover_reduction=route, leftover_overrides=0)
    if route == "auto":
        return stats
    if route != "pairs":
        raise ValueError("PROBE_LEFTOVER_REDUCTION must be auto or pairs")
    original = quad.run_bin_mean_reduction_kernel

    def reduce(lines, *args, **kwargs):
        bins = kwargs.get("bins")
        if (
            active()
            and bins is not None
            and kwargs.get("method", "auto") == "auto"
            and kwargs.get("exact_widths", quad.BIN_MEAN_EXACT_WIDTHS) is not None
            and int(lines.size) * len(bins) >= quad.SPARSE_PAIR_THRESHOLD
        ):
            kwargs["method"] = "pairs"
            stats["leftover_overrides"] += 1
        return original(lines, *args, **kwargs)

    stack.enter_context(patch.object(quad, "run_bin_mean_reduction_kernel", reduce))
    return stats


def _run_production_arm(case, *, profile=False, frozen=None):
    from pyrite.montecarlo.runner import cxr_grid, diffracted_brem, reflection_cutoff
    from pyrite.montecarlo.runner.scheduling import run_cases

    phase = {}
    timing = []
    screen = None
    in_production = False
    components = {}
    original_cxr = reflection_cutoff.selected_batch_spectrum
    original_dbr = diffracted_brem.case_diffracted_brem

    def capture_cxr(*args, **kwargs):
        # Capture the final batch even for single-pass analog selection or a
        # grid retry. Subtracting DBR from the total can lose weak CXR lines.
        result = original_cxr(*args, **kwargs)
        components["spec_cxr"] = result[0]
        return result

    def capture_dbr(*args, **kwargs):
        components["spec_dbr"] = original_dbr(*args, **kwargs)
        return components["spec_dbr"]

    def measured(name, fn):
        def call(*args, **kwargs):
            nonlocal screen, in_production
            in_production = name != "selection_s"
            try:
                result, seconds = _timed(lambda: fn(*args, **kwargs))
            finally:
                in_production = False
            phase[name] = phase.get(name, 0.0) + seconds
            if name == "roulette_scoring_with_screen_s":
                screen = args[1].line_screen
            return result

        return call

    routes = {
        "selection_s": "select_case_reflections",
        "analog_scoring_s": "_selected_spectrum",
        "roulette_scoring_with_screen_s": "roulette_selected_spectrum",
    }
    with ExitStack() as stack:
        finish_profile = _profile_production(stack, lambda: in_production) if profile else None
        leftover = _leftover_probe(stack, lambda: in_production)
        for metric, name in routes.items():
            fn = getattr(reflection_cutoff, name)
            stack.enter_context(patch.object(reflection_cutoff, name, measured(metric, fn)))
        stack.enter_context(patch.object(reflection_cutoff, "selected_batch_spectrum", capture_cxr))
        stack.enter_context(patch.object(diffracted_brem, "case_diffracted_brem", capture_dbr))
        # Both arms must resolve the grid from their own transport, even if
        # their policy and seed produce the same grid cache key.
        stack.enter_context(patch.object(cxr_grid, "cached_coordinates", return_value=None))
        outputs, elapsed = _timed(
            lambda: run_cases([case], max_workers=0, progress=False, on_timing=timing.append)
        )
    arm = {
        "wall_s": elapsed,
        **phase,
        **leftover,
        "runner_timing": timing,
        "process_peak_rss_KiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if screen is not None:
        if frozen is not None:
            frozen.update(primary_mass=screen.mass.copy(), primary_rows=screen.rows.copy())
            frozen.update(kept=screen.kept.copy(), probability=screen.probability.copy())
        arm["whole_profile_mass_diagnostics"] = {
            "analog": diagnostics(screen.mass),
            "roulette": diagnostics(
                np.where(screen.kept, screen.mass / screen.probability, 0),
                phase["roulette_scoring_with_screen_s"],
            ),
        }
    if finish_profile is not None:
        arm["production_profile"] = finish_profile()
    return {**outputs[0], **components}, arm


def _profile_production(stack, active):
    import cupy as cp

    from pyrite.montecarlo.runner.line_roulette import LineScreen
    from pyrite.montecarlo.spectrum.cxr import _batched, _bin_quadrature, _fourier_cuda

    samples = []

    def install(module, name, label, *, lines=False, reducer=False):
        original = getattr(module, name)

        def measure(*args, **kwargs):
            if not active():
                return original(*args, **kwargs)
            kind = kwargs.get("method", label) if reducer else label
            start, stop = cp.cuda.Event(), cp.cuda.Event()
            start.record()
            result = original(*args, **kwargs)
            stop.record()
            samples.append((kind, args[0].size if lines else 0, start, stop))
            return result

        stack.enter_context(patch.object(module, name, measure))

    install(LineScreen, "_measure_block", "mass_screen")
    install(_batched, "run_bin_mean_reduction_kernel", "auto", lines=True, reducer=True)
    install(_bin_quadrature, "run_bin_mean_reduction_kernel", "near_far", lines=True)
    install(_fourier_cuda, "cuda_fourier_runs_reduce", "fourier_runs", lines=True)

    def summarize():
        profile = {}
        for kind, lines, start, stop in samples:
            stats = profile.setdefault(kind, dict(calls=0, line_evaluations=0, seconds=0.0))
            stats["calls"] += 1
            stats["line_evaluations"] += lines
            stats["seconds"] += cp.cuda.get_elapsed_time(start, stop) / 1000.0
        return profile

    return summarize


def _frozen_policy_sweep(mass, rows, seed):
    if mass.size < 2:
        return []
    variance = mass.size * np.var(mass, ddof=1)
    if not variance or not rows.sum():
        return []
    candidates = []
    for pilot in (16, 32, 64, PILOT):
        for keep, floor in _parse(DEFAULT_ARMS):
            arm = arm_prediction(mass, rows, seed, keep, floor, pilot=pilot)
            ratio = 1.0 + arm["added_variance"] / variance
            arm.update(
                pilot_histories=pilot,
                variance_ratio=ratio,
                free_screen_row_linear_fom=1.0 / (ratio * arm["expected_row_share"]),
            )
            candidates.append(arm)
    return sorted(candidates, key=lambda arm: arm["free_screen_row_linear_fom"], reverse=True)


def _production_spectrum_metrics(energy, density):
    from pyrite._grid_semantics import node_bin_edges_and_widths

    _, widths = node_bin_edges_and_widths(energy)
    mass = widths * density
    total = float(mass.sum())
    peak = int(np.argmax(density))
    height = float(density[peak])
    above_half = density >= height / 2
    left = np.flatnonzero(~above_half[:peak])
    right = np.flatnonzero(~above_half[peak + 1 :]) + peak + 1
    fwhm = None
    if height > 0 and left.size and right.size:
        i, j = left[-1], right[0]
        lower = np.interp(height / 2, density[i : i + 2], energy[i : i + 2])
        upper = np.interp(height / 2, density[j - 1 : j + 1][::-1], energy[j - 1 : j + 1][::-1])
        fwhm = float(upper - lower)
    return dict(
        yield_in_axis=total,
        centroid_eV=float(mass @ energy / total) if total > 0 else None,
        peak_eV=float(energy[peak]) if height > 0 else None,
        peak_density=height,
        fwhm_eV=fwhm,
    )


def _components_match(output):
    cxr, dbr, total = (output[key] for key in ("spec_cxr", "spec_dbr", "spec"))
    return (
        cxr.shape == dbr.shape == total.shape == output["E_grid"].shape
        and np.isfinite(total).all()
        and np.array_equal(cxr + dbr, total)
    )


def _selection_converged(selection):
    radiators = selection.get("radiators")
    return bool(radiators) and all(r["converged"] for r in radiators)


def _production_pair_summary(outputs, arms):
    analog, roulette = (outputs[name] for name in ("analog", "roulette"))
    left, right = analog["reflection_selection"], roulette["reflection_selection"]
    digests_match = [r["selected_set_sha256"] for r in left["radiators"]] == [
        r["selected_set_sha256"] for r in right["radiators"]
    ]
    converged = _selection_converged(left) and _selection_converged(right)
    energy = analog["E_grid"]
    grid_matches = np.array_equal(energy, roulette["E_grid"])
    prefix_matches = left.get("selection_histories") == right.get("selection_histories")
    segments_match = bool(
        analog.get("n_segments") is not None and analog["n_segments"] == roulette.get("n_segments")
    )
    continuum_matches = analog.get("brem_lattice_share") == roulette.get("brem_lattice_share")
    components_match = all(_components_match(output) for output in (analog, roulette))
    unchanged = {
        key: np.array_equal(analog[key], roulette[key]) and bool(np.isfinite(analog[key]).all())
        for key in ("E_grid_brem", "brem_wide", "brem", "spec_characteristic", "spec_dbr")
    }
    spectrum_errors = cxr_errors = None
    if grid_matches and components_match:
        if np.any(analog["spec"]):
            spectrum_errors = _spectrum_errors(analog, roulette)
        if np.any(analog["spec_cxr"]):
            cxr_errors = _spectrum_errors(analog, roulette, component="spec_cxr")

    stats = roulette["line_roulette"]
    analog_rse, combined_rse = (stats[key] for key in ("mass_rse_analog", "mass_rse_combined"))
    analog_s = arms["analog"].get("analog_scoring_s")
    roulette_s = arms["roulette"].get("roulette_scoring_with_screen_s")
    times = (analog_s, roulette_s, arms["analog"]["wall_s"], arms["roulette"]["wall_s"])
    production_fom = whole_case_fom = None
    if (
        digests_match
        and converged
        and grid_matches
        and prefix_matches
        and segments_match
        and continuum_matches
        and all(unchanged.values())
        and spectrum_errors is not None
        and cxr_errors is not None
        and all(
            x is not None and np.isfinite(x) and x > 0 for x in (*times, analog_rse, combined_rse)
        )
    ):
        variance_ratio = (analog_rse / combined_rse) ** 2
        production_fom = variance_ratio * analog_s / roulette_s
        whole_case_fom = variance_ratio * arms["analog"]["wall_s"] / arms["roulette"]["wall_s"]
    return dict(
        selected_sets_match=digests_match,
        selection_converged=converged,
        selection_prefix_matches=prefix_matches,
        segment_counts_match=segments_match,
        grid_matches=grid_matches,
        continuum_share_matches=continuum_matches,
        unchanged_arrays=unchanged,
        components_match=components_match,
        spectrum_errors=spectrum_errors,
        cxr_spectrum_errors=cxr_errors,
        peak_scaled_absolute_bin_error_q50_q95=(
            spectrum_errors["peak_scaled_q50_q95"] if spectrum_errors else None
        ),
        whole_profile_mass_production_fom=production_fom,
        whole_profile_mass_whole_case_fom=whole_case_fom,
    )


def _logged_arm(case, phase, arm, **kwargs):
    """Flush progress outside the measured interval, even before the first warm-up."""
    context = dict(phase=phase, arm=arm, histories=case["Ne"], seed=case["seed"])
    print(json.dumps(dict(context, event="started"), default=str), flush=True)
    output, timing = _run_production_arm(case, **kwargs)
    print(
        json.dumps(dict(context, event="finished", wall_s=timing["wall_s"]), default=str),
        flush=True,
    )
    return output, timing


def production(material, e0_kev, tilt_deg, histories, seed, out_stem):
    """Time the current runner's paired fixed-count production arms."""
    from pyrite._backend import BACKEND, REAL, _to_cpu
    from pyrite._line_roulette import LineRoulette
    from pyrite._util.hashing import file_sha256
    from pyrite._util.io import atomic_write_text
    from pyrite.campaign.profiles import case_content_key
    from pyrite.montecarlo.runner.case_tables import case_table_markers

    n, offset = int(histories), int(seed)
    policy = LineRoulette(
        keep_fraction=ARM[0],
        floor=ARM[1],
        pilot_histories=int(os.environ.get("PROBE_PILOT_HISTORIES", str(PILOT))),
    ).to_dict()
    args = (material, float(e0_kev), float(tilt_deg))
    case = _production_pair_case(*args, n, offset)
    warmup = int(os.environ.get("PROBE_WARMUP_HISTORIES", "16"))
    if warmup:
        starter = _production_pair_case(
            *args, warmup, int(os.environ.get("PROBE_WARMUP_OFFSET", offset + 1))
        )
        _logged_arm(starter, "warmup", "analog")
        _logged_arm({**starter, "line_roulette": policy}, "warmup", "roulette")
    cases = {"analog": case, "roulette": {**case, "line_roulette": policy}}
    order = list(cases) if offset % 2 == 0 else list(reversed(cases))
    record = dict(
        issue=1439,
        code_sha=os.environ.get("PROBE_SHA"),
        profile=os.environ["PROFILE"],
        backend=BACKEND.name,
        device=BACKEND.device.name,
        real_dtype=np.dtype(REAL).name,
        # Compare the resolved fixture and its tables across seeds. This key
        # is for grouping repetitions only, never for reusing a score.
        workload_key=case_content_key(dict(case, seed=0), xsgen_tables=case_table_markers(case)),
        grid_policy=case.get("line_grid_policy"),
        material=material,
        E0_keV=args[1],
        tilt_deg=args[2],
        histories=n,
        seed=case["seed"],
        seed_offset=offset,
        warmup_histories_per_arm=warmup,
        warmup_seed=starter["seed"] if warmup else None,
        order=order,
        policy=policy,
        arms={},
    )
    stem = Path(out_stem)
    outputs = {}
    arrays = {"seed": case["seed"]}
    frozen = {}
    profile = os.environ.get("PROBE_PROFILE_PRODUCTION") == "1"
    for name in order:
        output, timing = _logged_arm(cases[name], "timed", name, profile=profile, frozen=frozen)
        for key in (
            "E_grid",
            "spec",
            "spec_cxr",
            "spec_dbr",
            "spec_characteristic",
            "E_grid_brem",
            "brem_wide",
            "brem",
        ):
            output[key] = np.asarray(_to_cpu(output[key]))
            arrays[f"{name}_{key}"] = output[key]
        outputs[name] = output
        record["arms"][name] = {
            **timing,
            **_production_spectrum_metrics(output["E_grid"], output["spec"]),
            "cxr": _production_spectrum_metrics(output["E_grid"], output["spec_cxr"]),
            "grid_audit": (output.get("line_grid_resolved") or {}).get("truncation_audit"),
            "selection": output["reflection_selection"],
            "roulette": output.get("line_roulette"),
            "n_segments": output.get("n_segments"),
        }
        # Publish each completed arm outside the timer. An interrupted second
        # write must leave either the first archive or a detectable mismatch.
        temporary = stem.with_suffix(".pending.npz")
        archive = stem.with_suffix(".npz")
        np.savez(temporary, **arrays, **frozen)
        temporary.replace(archive)
        record["spectra_sha256"] = file_sha256(archive)
        atomic_write_text(
            stem.with_suffix(".json"), json.dumps(record, indent=2, default=str) + "\n"
        )
    record["comparison"] = _production_pair_summary(outputs, record["arms"])
    if profile and frozen:
        record["frozen_policy_sweep"] = _frozen_policy_sweep(
            frozen["primary_mass"], frozen["primary_rows"], case["seed"]
        )
    atomic_write_text(stem.with_suffix(".json"), json.dumps(record, indent=2, default=str) + "\n")


def _spectrum_errors(reference, current, *, component="spec"):
    from pyrite._grid_semantics import node_bin_edges_and_widths

    magnitude = np.abs(reference[component])
    peak = magnitude.max()
    if not peak > 0:
        raise ValueError("empty reference spectrum")
    _, widths = node_bin_edges_and_widths(reference["E_grid"])
    delta = np.abs(reference[component] - current[component])
    weak = (magnitude >= 1e-6 * peak) & (magnitude < 1e-2 * peak)
    errors = delta[weak] / magnitude[weak]
    return dict(
        peak_scaled_q50_q95=np.quantile(delta / peak, [0.5, 0.95]).tolist(),
        peak_scaled_max=float(delta.max() / peak),
        relative_l1=float((delta @ widths) / (magnitude @ widths)),
        weak_bins=int(errors.size),
        weak_relative_q95=float(np.quantile(errors, 0.95)) if errors.size else None,
        weak_relative_max=float(errors.max()) if errors.size else None,
    )


def _reducer_parity(reference, current):
    for key, values in reference.items():
        if key != "spec" and not np.array_equal(values, current[key]):
            raise ValueError(f"reducer mismatch in {key}")
    metrics = _spectrum_errors(reference, current)
    if not (metrics["peak_scaled_max"] <= 5e-5 and metrics["relative_l1"] <= 5e-5):
        raise ValueError(f"reducer mismatch in spectrum: {metrics}")
    return metrics


def reducers(material, e0_kev, tilt_deg, histories, seed, out_stem):
    """Compare leftover reducers on one weighted population, never estimate roulette FOM."""
    from pyrite._backend import _to_cpu
    from pyrite._line_roulette import LineRoulette

    args = (material, float(e0_kev), float(tilt_deg), int(histories), int(seed))
    policy = LineRoulette(
        keep_fraction=ARM[0],
        floor=ARM[1],
        pilot_histories=int(os.environ.get("PROBE_PILOT_HISTORIES", str(PILOT))),
    ).to_dict()
    path = Path(out_stem).with_suffix(".json")
    runs = []
    record = dict(
        code_sha=os.environ.get("PROBE_SHA"),
        profile=os.environ["PROFILE"],
        backend=os.environ.get("PYRITE_MC_BACKEND"),
        case=args,
        policy=policy,
        runs=runs,
    )
    reference = None
    warmup = None
    identity = None
    for index, route in enumerate(("pairs", "auto", "auto", "pairs", "pairs", "auto")):
        phase = "warmup" if index < 2 else "timed"
        case = _production_pair_case(*args)
        case["line_roulette"] = policy
        arrays = {}
        with patch.dict(os.environ, PROBE_LEFTOVER_REDUCTION=route):
            output, timing = _logged_arm(case, phase, route, frozen=arrays)
        for key in ("E_grid", "spec", "spec_characteristic", "E_grid_brem", "brem_wide", "brem"):
            arrays[key] = np.asarray(_to_cpu(output[key]))
        selection = output["reflection_selection"]
        current = dict(
            seed=case["seed"],
            prefix=selection.get("selection_histories"),
            selected=[r["selected_set_sha256"] for r in selection["radiators"]],
            continuum_share=output["brem_lattice_share"],
        )
        run = dict(
            phase=phase,
            route=route,
            timing=timing,
            identity=current,
            roulette=output["line_roulette"],
        )
        runs.append(run)
        np.savez(path.with_suffix(f".{index}.npz"), **arrays)
        path.write_text(json.dumps(record, indent=2, default=str) + "\n")
        if (timing["leftover_overrides"] > 0) != (route == "pairs"):
            raise ValueError("unexpected leftover override count")
        if "kept" not in arrays or not all(np.all(np.isfinite(a)) for a in arrays.values()):
            raise ValueError("missing screen or nonfinite output")
        floor = (arrays["probability"] == ARM[1]) & (arrays["primary_mass"] > 0)
        if not (np.any(floor & arrays["kept"]) and np.any(floor & ~arrays["kept"])):
            raise ValueError("need both retained and rejected positive-mass floor histories")
        if identity is None:
            identity = current
        elif identity != current:
            raise ValueError("mismatched population or selection")
        if index == 1:
            reference = arrays
            runs[0]["parity"] = _reducer_parity(reference, warmup)
        elif index == 0:
            warmup = arrays
        else:
            run["parity"] = _reducer_parity(reference, arrays)
        path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    record["speedup"] = {
        metric: [runs[a]["timing"][metric] / runs[b]["timing"][metric] for a, b in ((2, 3), (5, 4))]
        for metric in ("wall_s", "roulette_scoring_with_screen_s")
    }
    path.write_text(json.dumps(record, indent=2, default=str) + "\n")


def _paired_densities(stem, edges, *, component="spec", seed=None):
    from pyrite._grid_semantics import node_bin_edges_and_widths
    from pyrite.results.spectral_support import rebin_bin_means

    with np.load(stem.with_suffix(".npz")) as data:
        if seed is not None and ("seed" not in data or data["seed"].item() != seed):
            raise ValueError(f"{stem}: spectrum archive seed mismatch")
        fixed = ["E_grid", "E_grid_brem", "brem", "brem_wide", "spec_characteristic"]
        split = any(k.endswith(("_spec_cxr", "_spec_dbr")) for k in data.files)
        if split:
            fixed.append("spec_dbr")
        if split or component == "spec_cxr":
            for name in ("analog", "roulette"):
                if not all(f"{name}_{key}" in data for key in ("spec_cxr", "spec_dbr")):
                    raise ValueError(f"{stem}: need separate CXR and DBR spectra")
        for key in fixed:
            a = data["analog_" + key]
            if not np.isfinite(a).all() or not np.array_equal(a, data["roulette_" + key]):
                raise ValueError(f"{stem}: within-pair mismatch in {key}")
        source, _ = node_bin_edges_and_widths(data["analog_E_grid"])
        densities, excluded, metrics = {}, {}, {}
        for name in ("analog", "roulette"):
            keys = ["E_grid", "spec", "spec_cxr", "spec_dbr"] if split else ["E_grid", "spec"]
            values = {key: data[f"{name}_{key}"] for key in keys}
            if split and not _components_match(values):
                raise ValueError(f"{stem}: {name} components do not sum to the production spectrum")
            density = values[component]
            if not np.isfinite(density).all():
                raise ValueError(f"{stem}: nonfinite {name} spectrum")
            metrics[name] = _production_spectrum_metrics(values["E_grid"], density)
            bins = rebin_bin_means(source, density, edges, boundary="raise")
            densities[name] = bins.mass / np.diff(edges)
            excluded[name] = dict(below=bins.below, above=bins.above)
        return densities, excluded, metrics


def _equal_wall_fom(analog_variance, roulette_variance, wall):
    """Both arms need observed variation. Every draw could miss a rare feature."""
    analog = analog_variance * wall["analog"]
    roulette = roulette_variance * wall["roulette"]
    observed = np.isfinite(analog) & np.isfinite(roulette) & (analog > 0) & (roulette > 0)
    return np.divide(analog, roulette, out=np.full_like(roulette, np.nan), where=observed)


def _native_summary(metrics, wall):
    """Compare nonlinear observables before cropping or rebinning each seed."""
    # Reuse the paired interval only. The cone check's equivalence margin
    # does not apply to spectral features.
    paired = runpy.run_path(str(Path(__file__).with_name("detector_cone_acceptance_379.py")))[
        "paired_equivalence"
    ]
    summary = {}
    for key in metrics[0]["analog"]:
        values = np.array(
            [[pair[name][key] for pair in metrics] for name in ("analog", "roulette")],
            dtype=float,
        )
        # Never select a subset of seeds based on a measurable peak or width.
        if not np.isfinite(values).all():
            summary[key] = None
            continue
        analog, roulette = values
        delta = roulette - analog
        fom = _equal_wall_fom(analog.var(ddof=1), roulette.var(ddof=1), wall)
        interval = paired(analog, roulette)
        summary[key] = dict(
            analog_mean=float(analog.mean()),
            roulette_mean=float(roulette.mean()),
            paired_mean_delta=float(delta.mean()),
            paired_se=float(delta.std(ddof=1) / np.sqrt(delta.size)),
            ratio_ci90=interval["ratio_ci90"] if interval else None,
            equal_wall_fom=float(fom) if np.isfinite(fom) else None,
        )
    return summary


def _unbounded_ratios(reference, variance, n, support, weak):
    """Count bins where the analog t interval includes zero (Fieller denominator)."""
    from scipy.stats import t

    unresolved = reference <= t.ppf(0.95, n - 1) * np.sqrt(variance / n)
    return dict(
        supported=int(np.count_nonzero(unresolved & (reference >= support * reference.max()))),
        weak=int(np.count_nonzero(unresolved & weak)),
    )


def _pair_workload(record):
    comparison = record.get("comparison") or {}
    gain = comparison.get("whole_profile_mass_whole_case_fom")
    if (
        not gain
        or not np.isfinite(gain)
        or gain <= 0
        or not all(
            comparison.get(key)
            for key in (
                "selected_sets_match",
                "selection_prefix_matches",
                "continuum_share_matches",
            )
        )
    ):
        raise ValueError("need a completed matched production pair")
    workload = {
        key: record[key]
        for key in (
            "code_sha",
            "profile",
            "backend",
            "material",
            "E0_keV",
            "tilt_deg",
            "histories",
            "warmup_histories_per_arm",
            "policy",
        )
    }
    if (
        not workload["code_sha"]
        or not workload["backend"]
        or not workload["warmup_histories_per_arm"]
    ):
        raise ValueError("need pinned warmed runs with a named backend")
    arms = record["arms"]
    if arms["analog"].get("n_segments") != arms["roulette"].get("n_segments"):
        raise ValueError("mismatched transport segment counts")
    route = arms["analog"]["leftover_reduction"]
    for name in ("analog", "roulette"):
        arm = arms[name]
        # Legacy reports could include a positive FOM after a failed selection.
        if not _selection_converged(arm["selection"]):
            raise ValueError("need converged reflection selections in both arms")
        if arm["leftover_reduction"] != route or (arm["leftover_overrides"] > 0) != (
            route == "pairs"
        ):
            raise ValueError("inconsistent reducer routes")
        if not np.isfinite(arm["wall_s"]) or arm["wall_s"] <= 0:
            raise ValueError("need positive finite whole-case wall times")
    # Old combined-only pairs lack device and case metadata. Never mix them
    # with the new captures or pool different precision settings.
    for key in ("workload_key", "device", "real_dtype"):
        if key in record:
            workload[key] = record[key]
    return dict(
        workload,
        leftover_reduction=route,
        profiled=any("production_profile" in arm for arm in arms.values()),
    )


def replicates(edges_npy, out_stem, *stems, component="spec"):
    """Compare independent fixed-N pairs on prescribed bins, preserving seed pairing."""
    from pyrite._util.hashing import file_sha256

    analysis = runpy.run_path(str(Path(__file__).with_name("roulette879_analysis.py")))
    edges = np.load(edges_npy)
    paths = [Path(s) for s in stems]
    out = Path(out_stem)
    if any(out.with_suffix(".npz").resolve() == s.with_suffix(".npz").resolve() for s in paths):
        raise ValueError("refusing to overwrite input pair")
    records = [json.loads(s.with_suffix(".json").read_text()) for s in paths]
    seeds = [int(r["seed"]) for r in records]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("need at least two distinct case seeds")
    workload = _pair_workload(records[0])
    if any(_pair_workload(r) != workload for r in records[1:]):
        raise ValueError("mismatched fixed-N workload")

    def read_pair(path, record):
        digest = record.get("spectra_sha256")
        # Separate CXR and DBR captures always carry a digest. Only older
        # combined spectra predate the seed and archive checks.
        if "components_match" in record["comparison"] and not digest:
            raise ValueError(f"{path}: missing spectrum archive digest")
        if digest is not None and file_sha256(path.with_suffix(".npz")) != digest:
            raise ValueError(f"{path}: spectrum archive digest mismatch")
        seed = record["seed"] if digest is not None else None
        return _paired_densities(path, edges, component=component, seed=seed)

    captures = [read_pair(s, r) for s, r in zip(paths, records, strict=True)]
    pairs, excluded, metrics = zip(*captures, strict=True)
    reference = np.mean([p["analog"] for p in pairs], axis=0)
    if not reference.max() > 0:
        raise ValueError("empty analog reference")
    wall = {name: float(np.mean([r["arms"][name]["wall_s"] for r in records])) for name in pairs[0]}
    tails = [r["arms"]["roulette"]["whole_profile_mass_diagnostics"] for r in records]
    report = dict(
        workload=workload,
        component=component,
        seeds=seeds,
        independent_batches=len(seeds),
        excluded_mass_by_seed=excluded,
        native_spectrum=_native_summary(metrics, wall),
        all_vov_pass=all(t[name]["vov_gate_passes"] is True for t in tails for name in wall),
        whole_profile_mass_diagnostics=tails,
    )
    arrays = dict(edges_eV=edges)
    supported_rse, weak_rse = {}, {}
    _, weak = analysis["spectral_masks"](reference)
    for name in wall:
        values = np.stack([p[name] for p in pairs])
        report[name], supported_rse[name] = analysis["bin_rse_summary"](
            values, reference, wall[name], wall["analog"]
        )
        arrays[name + "_mean"] = values.mean(axis=0)
        variance = values.var(axis=0, ddof=1)
        arrays[name + "_variance"] = variance
        scaled = np.sqrt(variance[weak] * wall[name] / (len(seeds) * wall["analog"]))
        weak_rse[name] = scaled / reference[weak]
        if weak.any():
            report[name]["weak_equal_wall_rse_q50_q95"] = np.quantile(
                weak_rse[name], [0.5, 0.95]
            ).tolist()
    report["equal_wall_se_ratio"] = {
        "supported": analysis["se_ratio_summary"](**supported_rse),
        "weak": analysis["se_ratio_summary"](**weak_rse),
    }
    arrays["equal_wall_fom"] = _equal_wall_fom(
        arrays["analog_variance"], arrays["roulette_variance"], wall
    )
    delta = np.stack([p["roulette"] - p["analog"] for p in pairs])
    arrays["paired_mean_delta"] = delta.mean(axis=0)
    arrays["paired_se"] = delta.std(axis=0, ddof=1) / np.sqrt(len(seeds))
    errors = np.abs(arrays["paired_mean_delta"][weak]) / reference[weak]
    report.update(
        unbounded_ratio_bins_90=_unbounded_ratios(
            reference,
            arrays["analog_variance"],
            len(seeds),
            report["analog"]["support_peak_fraction"],
            weak,
        ),
        weak_bins=int(errors.size),
        weak_relative_max=float(errors.max()) if errors.size else None,
        weak_relative_q95=float(np.quantile(errors, 0.95)) if errors.size else None,
    )
    np.savez(out.with_suffix(".npz"), **arrays)
    out.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def _chunks(case, grid):
    from pyrite.montecarlo.runner import reflection_cutoff as rc

    per_call = rc.selection_call_sizes(case, grid)
    layered = case.get("layer_radiators") is not None
    for layer, radiator in enumerate(case["layer_radiators"]) if layered else [(None, case)]:
        if radiator is None:
            continue
        hkls = radiator["hkl_list"]
        for i in range(0, len(hkls), per_call[layer]):
            yield rc._pilot_case(case, layer, hkls[i : i + per_call[layer]], None)


def _screen_masses(emission, batch, case, n):
    """Exact per-primary line mass of every selected chunk, no grid reduction."""
    from pyrite._backend import _to_cpu

    caller = batch.truncation_audit
    grid = np.asarray(_to_cpu(batch.energy_eV), dtype=float)
    band = (caller["start_eV"], caller["stop_eV"]) if caller else (grid[0], grid[-1])
    axis = np.array(band, dtype=float)
    mass = np.zeros(n)
    for pilot in _chunks(case, batch.energy_eV):
        audit = {"start_eV": band[0], "stop_eV": band[1], "n_electrons": n, "mass_only": True}
        with np.errstate(over="ignore", divide="ignore"):
            emission.cxr.evaluate(
                replace(batch, case=pilot, energy_eV=axis, truncation_audit=audit, table_cache={}),
                "spec",
            )
        if audit.get("electron_mass") is not None:
            mass += np.asarray(_to_cpu(audit["electron_mass"]), dtype=float)
    return mass


def arm_prediction(mass, rows, seed, keep, floor, pilot=PILOT):
    """Strata, expected cost share and added variance of one policy arm.

    Mirrors ``runner.line_roulette.LineScreen._select``.
    """
    from pyrite.montecarlo.runner.line_roulette import roulette_uniforms

    n = mass.size
    threshold = float(np.quantile(mass[:pilot], 1.0 - keep))
    ids = np.arange(n)
    low = (ids >= pilot) & (mass > 0.0) & (mass < threshold)
    p = np.where(low, floor, 1.0)
    kept = (mass > 0.0) & np.where(low, roulette_uniforms(seed, ids) < floor, True)
    scored = mass > 0.0
    added = float(((1.0 / p[low] - 1.0) * mass[low] ** 2).sum())
    return dict(
        keep_fraction=keep,
        floor=floor,
        threshold=threshold,
        primaries_at_floor=int(low.sum()),
        mass_share_at_floor=float(mass[low].sum() / mass.sum()),
        expected_row_share=float((rows * p)[scored].sum() / rows.sum()),
        realized_row_share=float(rows[kept].sum() / rows.sum()),
        added_variance=added,
        realized_estimate_ratio=float((mass[kept] / p[kept]).sum() / mass.sum()),
    )


class _MassOnlyDone(Exception):
    """Raised after the screen in ``PROBE_MASS_ONLY`` mode to skip production."""


def optimal_bound(mass, rows, var_a, scales=None):
    """Best FOM gain of per-history keep probabilities ``p ∝ m/sqrt(rows)``.

    Free exact screen, production time proportional to rows scored; the
    Horvitz-Thompson added variance is ``sum m^2 (1/p - 1)``.
    """
    if scales is None:
        scales = np.geomspace(1e-4, 1e4, 801)
    scored = mass > 0.0
    m, r = mass[scored], rows[scored].astype(float)
    shape = m / np.sqrt(np.maximum(r, 1.0))
    shape = shape / shape.max()
    best = 1.0
    for c in scales:
        p = np.minimum(1.0, c * shape)
        var_r = var_a + float((m**2 * (1.0 / p - 1.0)).sum())
        best = max(best, var_a * r.sum() / (var_r * float((r * p).sum())))
    return best


def diagnostics(scores, elapsed_s=None):
    """#1339 moment diagnostics of one per-history score vector."""
    from pyrite.montecarlo.runner.adaptive import RunningMoments

    m = RunningMoments()
    m.add_block(np.asarray(scores, dtype=float))
    rse, vov, shift = m.relative_se(), m.variance_of_variance(), m.shift()
    return dict(
        relative_se=rse,
        variance_of_variance=vov,
        vov_gate_passes=None if vov is None else vov + 1.0 / m.n <= VOV_GATE,
        shift=shift,
        shift_over_se=None if shift is None or not rse else shift / rse,
        tail_slope=m.tail_slope(),
        max_share=m.max_share(),
        effective_sample_size=m.effective_sample_size(),
        figure_of_merit=m.figure_of_merit(elapsed_s),
    )


def _rouletted_scores(mass, seed, keep, floor, pilot=PILOT):
    """Realized ``m_i I_i / p_i`` of one arm (``LineScreen._select`` draws)."""
    from pyrite.montecarlo.runner.line_roulette import roulette_uniforms

    ids = np.arange(mass.size)
    threshold = float(np.quantile(mass[:pilot], 1.0 - keep))
    low = (ids >= pilot) & (mass > 0.0) & (mass < threshold)
    kept = ~low | (roulette_uniforms(seed, ids) < floor)
    return np.where(kept, mass / np.where(low, floor, 1.0), 0.0)


def predict(mass, rows, seed, timing, arms):
    n = mass.size
    var_a = float(n * mass.var(ddof=1))
    order = np.sort(mass)[::-1]
    cumulative = np.cumsum(order) / order.sum()
    t_prod, t_screen = timing["production_s"], timing["screen_s"]
    assumed = t_prod is None
    if assumed:  # mass-only run: free screen, time proportional to rows
        t_prod, t_screen = 1.0, 0.0
    out = dict(
        primaries=n,
        rows=int(rows.sum()),
        zero_mass=int(np.count_nonzero(mass == 0.0)),
        analog_variance=var_a,
        relative_se_analog=float(np.sqrt(var_a) / mass.sum()),
        mass_share_top={
            f: float(cumulative[max(int(f * n) - 1, 0)]) for f in (0.001, 0.01, 0.1, 0.5)
        },
        rows_vs_mass_corr=float(np.corrcoef(rows, mass)[0, 1]),
        mass_cv=float(mass.std(ddof=1) / mass.mean()),
        screen_over_production=None if assumed else t_screen / t_prod,
        timing_assumed=assumed,
        optimal_keep_probability_bound_free_screen=optimal_bound(mass, rows, var_a),
        gain_threshold=GAIN_THRESHOLD,
        diagnostics=diagnostics(mass, None if assumed else t_prod),
        arms=[],
    )
    for keep, floor in arms:
        row = arm_prediction(mass, rows, seed, keep, floor)
        var_r = var_a + row["added_variance"]
        t_r = t_screen + t_prod * row["expected_row_share"]
        row.update(
            variance_ratio=var_r / var_a,
            production_time_ratio=t_r / t_prod,
            fom_gain_production=(var_a * t_prod) / (var_r * t_r),
            diagnostics=diagnostics(
                _rouletted_scores(mass, seed, keep, floor), None if assumed else t_r
            ),
        )
        rse_a, rse_r = out["diagnostics"]["relative_se"], row["diagnostics"]["relative_se"]
        row["fom_gain_realized"] = (
            None if not rse_a or not rse_r else (rse_a**2 * t_prod) / (rse_r**2 * t_r)
        )
        out["arms"].append(row)
    out["best"] = max(out["arms"], key=lambda r: r["fom_gain_production"])
    bound = out["optimal_keep_probability_bound_free_screen"]
    out["verdict"] = "pays" if bound >= GAIN_THRESHOLD else "negative"
    return out


def instrument(state):
    from pyrite.montecarlo.runner import reflection_cutoff as rc

    batch_selection, production = rc._batch_selection, rc._selected_spectrum

    def captured(emission, batch, Ne_brem, histories):
        state.update(emission=emission, batch=batch)
        return batch_selection(emission, batch, Ne_brem, histories)

    def measured(case, evaluate, grid):
        from pyrite.montecarlo.runner.electron_blocks import _electron_ids
        from pyrite.montecarlo.runner.line_roulette import _rows_of

        emission, batch = state["emission"], state["batch"]
        n = int(batch.segments["Ne"] if batch.electron_limit is None else batch.electron_limit)
        if not MASS_ONLY:
            spec, state["production_s"] = _timed(lambda: production(case, evaluate, grid))
        mass, state["screen_s"] = _timed(lambda: _screen_masses(emission, batch, case, n))
        ids = _electron_ids(batch.segments)
        rows = np.bincount(ids[ids < n], minlength=n)
        seed = int(batch.case["seed"])
        if MASS_ONLY:
            state.update(mass=mass, rows=rows, seed=seed, selected_reflections=_count(case))
            raise _MassOnlyDone
        arm = arm_prediction(mass, rows, seed, *ARM)
        threshold = arm["threshold"]
        low = (np.arange(n) >= PILOT) & (mass > 0.0) & (mass < threshold)
        from pyrite.montecarlo.runner.line_roulette import roulette_uniforms

        kept = (mass > 0.0) & np.where(low, roulette_uniforms(seed, np.arange(n)) < ARM[1], True)
        subset = replace(batch, segments=_rows_of(batch.segments, np.flatnonzero(kept[ids])))

        def subset_evaluate(pilot):
            return emission.cxr.evaluate(replace(subset, case=pilot, table_cache={}), "spec").values

        sub_spec, state["subset_s"] = _timed(lambda: production(case, subset_evaluate, grid))
        state.update(
            mass=mass,
            rows=rows,
            seed=seed,
            subset_row_share=float(rows[kept].sum() / rows.sum()),
            spec_sum=float(np.sum(spec)),
            subset_spec_sum=float(np.sum(sub_spec)),
        )
        return spec

    rc._batch_selection, rc._selected_spectrum = captured, measured


def _count(case):
    layers = case.get("layer_radiators") or [case]
    return sum(len(r["hkl_list"]) for r in layers if r is not None)


def _reduction_scope():
    from contextlib import nullcontext

    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override

    return bin_reduction_override(REDUCTION) if REDUCTION else nullcontext()


def run(material, e0_kev, tilt_deg, histories, seed, out_stem):
    from pyrite.montecarlo.runner.scheduling import run_cases

    stem = Path(out_stem)
    SUB["precision_override"](int(histories))
    spec, changes, n = SUB["fixed_case"](material, float(e0_kev), float(tilt_deg), histories, seed)
    state: dict = {}
    timings: list = []
    instrument(state)
    record = dict(
        issue=1295,
        code_sha=os.environ.get("PROBE_SHA"),
        profile=os.environ["PROFILE"],
        material=material,
        E0_keV=float(e0_kev),
        tilt_deg=float(tilt_deg),
        histories=n,
        seed_offset=int(seed),
        arm=list(ARM),
        reduction_override=REDUCTION or None,
        mass_only=MASS_ONLY,
        error=None,
    )
    case = replace(spec, **changes) if changes else spec
    t0 = time.perf_counter()
    out = None
    try:
        with _reduction_scope():
            out = run_cases([case], max_workers=0, progress=False, on_timing=timings.append)[0]
    except Exception as exc:  # record failure as evidence
        if not (MASS_ONLY and "mass" in state):  # _MassOnlyDone, possibly wrapped
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()
            print(record["traceback"], file=sys.stderr)
    record["wall_s"] = time.perf_counter() - t0
    record["timings"] = timings
    record["reflection_selection"] = (out or {}).get("reflection_selection")
    record["n_segments"] = None if out is None else out.get("n_segments")
    keys = ("production_s", "screen_s", "subset_s", "subset_row_share", "spec_sum")
    for key in (*keys, "selected_reflections"):
        record[key] = state.get(key)
    record["subset_spec_sum"] = state.get("subset_spec_sum")
    if "mass" in state:
        np.savez(stem.with_suffix(".npz"), mass=state["mass"], rows=state["rows"])
        timing = dict(production_s=state.get("production_s"), screen_s=state["screen_s"])
        record["seed"] = state["seed"]
        record["prediction"] = predict(
            state["mass"], state["rows"], state["seed"], timing, _parse(DEFAULT_ARMS)
        )
    elif record["error"] is None:
        record["error"] = "no selected production pass ran (case without reflection_selection?)"
    stem.with_suffix(".json").write_text(json.dumps(record, indent=1, default=SUB["_json_default"]))
    print(json.dumps(_summary(record), default=SUB["_json_default"]))


def _parse(arms):
    return [tuple(float(v) for v in text.split(":")) for text in arms]


def _brief(diag):
    keys = ("variance_of_variance", "vov_gate_passes", "shift_over_se", "tail_slope")
    return None if not diag else {k: diag[k] for k in keys}


def _summary(record):
    pred = record.get("prediction") or {}
    best = pred.get("best") or {}
    return dict(
        case=f"{record['material']} {record['E0_keV']:g}/{record['tilt_deg']:g} N={record['histories']}",
        error=record["error"],
        production_s=record.get("production_s"),
        screen_s=record.get("screen_s"),
        subset_s=record.get("subset_s"),
        subset_row_share=record.get("subset_row_share"),
        mass_share_top=pred.get("mass_share_top"),
        mass_cv=pred.get("mass_cv"),
        bound=pred.get("optimal_keep_probability_bound_free_screen"),
        verdict=pred.get("verdict"),
        analog=_brief(pred.get("diagnostics")),
        best=None
        if not best
        else {k: best[k] for k in ("keep_fraction", "floor", "fom_gain_production")},
    )


def predict_cli(npz, *arms):
    stem = Path(npz).with_suffix("")
    record = json.loads(stem.with_suffix(".json").read_text())
    data = np.load(npz)
    timing = dict(production_s=record["production_s"], screen_s=record["screen_s"])
    out = predict(data["mass"], data["rows"], record["seed"], timing, _parse(arms or DEFAULT_ARMS))
    print(json.dumps(out, indent=1))


def table(out_dir):
    for path in sorted(Path(out_dir).glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("issue") == 1439:
            print(json.dumps(record))
            continue
        if record.get("issue") != 1295:
            continue
        print(json.dumps(_summary(record), default=str))
        for row in (record.get("prediction") or {}).get("arms", []):
            diag = row.get("diagnostics") or {}
            print(
                f"  keep={row['keep_fraction']:<5g} floor={row['floor']:<5g} "
                f"rows={row['expected_row_share']:.3f} var={row['variance_ratio']:.3f} "
                f"T={row['production_time_ratio']:.3f} FOM={row['fom_gain_production']:.2f} "
                f"VOV={diag.get('variance_of_variance')} gate={diag.get('vov_gate_passes')}"
            )


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    {
        "run": run,
        "production": production,
        "reducers": reducers,
        "replicates": replicates,
        "replicates-cxr": partial(replicates, component="spec_cxr"),
        "predict": predict_cli,
        "table": table,
    }.get(command, lambda *_: sys.exit(__doc__))(*rest)
