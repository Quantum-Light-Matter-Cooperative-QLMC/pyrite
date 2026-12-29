"""Bounded FULL production-spectrum roulette gate (#879); remote GPU only.

One fixed four-family population, one production-resolved grid, original primary IDs and
normalization in EVERY call. Per-primary calls capture a reference instrument;
only batched production calls are used for timing comparisons. A post-hoc
spectral reference policy is a diagnostic, never a deployable predictor or a
universal opportunity bound. The cheap regression is fitted
on a disjoint pilot prefix and frozen before held-out prediction. Its pilot
capture cost is reported separately and charged to a one-use cost comparison.

Artifacts, arrays, timing logs and reports must live in ignored scratch paths.
No production estimator, RNG, physics or policy implementation is changed.
Use --pilot-target feature-share-v1 for the largest pilot share across
in-axis yield, energy bands, supported bins and whole-profile basal families.
Run on a pinned CUDA deployment with a separate scratch output per target.
The per-bin FOM uses measured stage costs and plug-in analog variances.
It does not qualify population convergence or directly time the full request.
"""

import argparse
import hashlib
import json
import resource
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from roulette879_analysis import (
    angle_features,
    band_weights,
    conditional_errors,
    fit_predictor,
    pilot_feature_shares,
    positive_probabilities,
    predict,
    spectral_importance,
    spectral_masks,
    spectrum_fom,
    tail_statistics,
)


def _json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def _deployment():
    root = Path(__file__).resolve().parents[1]
    manifest = root / ".pyrite-deployment.json"
    if manifest.is_file():
        return root, json.loads(manifest.read_text())["revision"]
    return root, subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def _ignored_output(path):
    root, _ = _deployment()
    path = path.resolve()
    if not path.is_relative_to(root / "scratch"):
        raise ValueError("measurement output must be under an ignored scratch directory")
    if not (root / ".pyrite-deployment.json").is_file():
        subprocess.run(
            ["git", "check-ignore", "-q", "--", str(path / "probe")], cwd=root, check=True
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def _timed(fn):
    from pyrite._backend import BACKEND

    BACKEND.synchronize()
    start = time.perf_counter()
    value = fn()
    BACKEND.synchronize()
    return value, time.perf_counter() - start


def primary_subset(segments, selected):
    """Whole-primary row gather; scalar Ne and ORIGINAL IDs stay unchanged."""
    from pyrite.montecarlo.trajectories import row_fields

    ids = np.asarray(segments.get("electron_id", segments.get("elec_id")))
    rows = np.asarray(selected, dtype=bool)[ids]
    return {key: value[rows] if key in row_fields() else value for key, value in segments.items()}


def _lines(case, tp, segments):
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.cxr_grid import cxr_truncation_audit

    device = runner._segments_on_device(segments)
    return np.asarray(
        _to_cpu(
            runner._cxr_for_segments(
                device,
                tp["E_grid"],
                case,
                tp["n_hat"],
                case.get("abs_layers"),
                tp.get("groove"),
                coherent=False,
                Ne=tp["Ne_lines"],
                table_cache={},
                truncation_audit=cxr_truncation_audit(case, tp["E_grid"]),
            )
        ),
        dtype=float,
    )


def stratum_score(segments, probabilities, selected, score):
    """Batched production scoring of each constant-p stratum, then 1/p sum."""
    result = None
    for p in np.unique(probabilities[selected]):
        keep = selected & (probabilities == p)
        part = score(primary_subset(segments, keep)) / p
        result = part if result is None else result + part
    return result


def _difference(actual, expected, widths, tolerance):
    delta = np.abs(actual - expected)
    mass = float(np.abs(expected) @ widths)
    peak = float(np.max(np.abs(expected), initial=0))
    result = {
        "l1_relative": float(delta @ widths) / mass if mass else float(delta.max(initial=0)),
        "max_bin_peak_normalized": float(delta.max(initial=0)) / peak if peak else 0.0,
        "tolerance": tolerance,
    }
    if max(result["l1_relative"], result["max_bin_peak_normalized"]) > tolerance:
        raise ValueError(f"production / per-primary reference parity failed: {result}")
    return result


def _fixed_case(args):
    """Freeze the #879 four-family domain before resolving any grid.

    Automatic selection would score a different set from the per-primary
    reference, which directly evaluates the build-time hkl_list.
    """
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    sweep = material_sweep(
        args.material,
        energy_keV=args.energy,
        thickness_ang=args.thickness,
        tilt_deg=args.tilt,
        tilt_azim_deg=args.azimuth,
        n_families=4,
        cxr_grid_policy=dict(
            bandwidth="resonance-population", resolution="resonance-local", quadrature="bin-mean"
        ),
    )
    case = dict(
        build_cases(
            sweep, n_electrons=args.ne, n_electrons_brem=args.ne, inelastic_model="shell-soft-hard"
        )[0]
    )
    case["seed"] = args.seed
    return case


def _transport(args, out, state):
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import case_driver
    from pyrite.montecarlo.trajectories import (
        TrajectoryCapture,
        artifact_spectrum_inputs,
        read_trajectory_artifact,
    )

    if state.get("artifact"):
        artifact = read_trajectory_artifact(state["artifact"])
        return artifact.case, dict(artifact_spectrum_inputs(artifact), segs=artifact.transport)
    case = _fixed_case(args)
    if case.get("coherent_emission") or case.get("secondary_transport"):
        raise ValueError("gate supports the specified incoherent primary-population case only")
    capture = TrajectoryCapture(str(out / "capture"), provenance={"code_sha": state["code_sha"]})
    real_resolve = case_driver.resolve_cxr_grid
    grid_seconds, capture_seconds = [], []
    original_write = TrajectoryCapture.write

    def resolve(*a, **kw):
        value, seconds = _timed(lambda: real_resolve(*a, **kw))
        grid_seconds.append(seconds)
        return value

    def write(self, *a, **kw):
        value, seconds = _timed(lambda: original_write(self, *a, **kw))
        capture_seconds.append(seconds)
        return value

    with (
        patch.object(case_driver, "resolve_cxr_grid", resolve),
        patch.object(TrajectoryCapture, "write", write),
    ):
        tp, seconds = _timed(
            lambda: runner._transport_case(
                case,
                transport_core=args.core,
                trajectory_capture=capture,
            )
        )
    state.update(
        artifact=str(capture.path_for(case)),
        transport_grid_capture_s=seconds,
        grid_resolution_s=sum(grid_seconds),
        artifact_capture_s=sum(capture_seconds),
        transport_excluding_grid_and_capture_s=seconds - sum(grid_seconds) - sum(capture_seconds),
    )
    _json(out / "state.json", state)
    return case, tp


def _full_phase(case, tp, reference, widths, tolerance):
    """Synchronized inclusive estimator times, avoiding nested slot double-counting."""
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner import diffracted_brem
    from pyrite.montecarlo.runner.emission_adapters import EmissionAdapter

    # Only CXR is thinned. Production adds DBR afterwards on the same grid.
    original_dbr = diffracted_brem.case_diffracted_brem
    components = {}

    def capture_dbr(*args, **kwargs):
        components["dbr"] = original_dbr(*args, **kwargs)
        return components["dbr"]

    original = EmissionAdapter.evaluate
    active, seconds = set(), {}

    def evaluate(self, batch, slot, **kw):
        if slot in active:
            return original(self, batch, slot, **kw)
        active.add(slot)
        try:
            result, elapsed = _timed(lambda: original(self, batch, slot, **kw))
            if slot == "spec":
                components["cxr"] = result.values
            seconds[slot] = seconds.get(slot, 0) + elapsed
            return result
        finally:
            active.remove(slot)

    with (
        patch.object(EmissionAdapter, "evaluate", evaluate),
        patch.object(diffracted_brem, "case_diffracted_brem", capture_dbr),
    ):
        result, elapsed = _timed(lambda: runner._spectrum_case(case, tp))
    return {
        "spectrum_s": elapsed,
        "estimator_s": seconds,
        "reference_parity": _difference(components["cxr"], reference, widths, tolerance),
        "combined_parity": _difference(
            result["spec"], reference + components["dbr"], widths, tolerance
        ),
    }


def _capture_primaries(args, out, state, case, tp, widths):
    grid = np.asarray(tp["E_grid"])
    size = args.ne * grid.size * 8
    if grid.size > args.max_nodes or size > args.max_array_gib * 2**30:
        raise ValueError(
            f"full production grid exceeds declared budget: nodes={grid.size}, bytes={size}"
        )
    path = out / "per_primary.npy"
    done = int(state.get("completed_primaries", 0))
    f = np.lib.format.open_memmap(
        path, mode="r+" if path.exists() else "w+", dtype=np.float64, shape=(args.ne, grid.size)
    )
    elapsed = state.setdefault("per_primary_capture_s", [])
    for primary in range(done, args.ne):
        if time.monotonic() >= args.deadline:
            raise TimeoutError(
                "capture budget reached; state and completed reference rows retained"
            )
        keep = np.arange(args.ne) == primary
        subset = primary_subset(tp["segs"], keep)
        value, seconds = _timed(lambda subset=subset: _lines(case, tp, subset))
        f[primary] = value
        f.flush()
        elapsed.append(seconds)
        state["completed_primaries"] = primary + 1
        _json(out / "state.json", state)
        if primary % 32 == 0:
            print(
                json.dumps(
                    {"primary": primary, "capture_s": sum(elapsed), "mass": float(value @ widths)}
                ),
                flush=True,
            )
    return f


def _measure_policy(args, out, name, case, tp, f, p, rows, widths, screen=None, start=0):
    """Warm and counterbalance all-primary/retained BATCH calls on identical rows."""
    population = np.arange(args.ne) >= start
    analog = np.ones(args.ne)
    saved, measurements = {}, []
    rng = np.random.default_rng(args.resample_seed)

    def score(s):
        return _lines(case, tp, s)

    def evaluate(candidate):
        if candidate:
            probabilities = p if screen is None else screen()
            selected = (rng.random(args.ne) < probabilities) & population
            value = stratum_score(tp["segs"], probabilities, selected, score)
        else:
            probabilities, selected = analog, population
            value = score(tp["segs"] if start == 0 else primary_subset(tp["segs"], population))
        if value is None:
            value = np.zeros(f.shape[1])
        saved.update(value=value, probabilities=probabilities.copy(), selected=selected)
        return value

    for candidate in (False, True):
        evaluate(candidate)  # in-process warmup, same population/grid/policy
    for rep in range(args.timing_repeats):
        for candidate in (False, True) if rep % 2 == 0 else (True, False):
            value, seconds = _timed(lambda candidate=candidate: evaluate(candidate))
            weights = saved["selected"] / saved["probabilities"]
            expected = np.asarray(weights @ f)
            parity = _difference(value, expected, widths, args.parity_tolerance)
            row = {
                "rep": rep,
                "arm": "retained" if candidate else "all",
                "wall_s_including_screen_selection_gather_upload_setup": seconds,
                "retained_primaries": int(saved["selected"].sum()),
                "retained_segment_rows": int(rows[saved["selected"]].sum()),
                "reference_parity": parity,
            }
            measurements.append(row)
            np.save(out / f"{name}-{rep}-{row['arm']}.npy", value)
            np.save(out / f"{name}-{rep}-{row['arm']}-selected.npy", saved["selected"])
            print(json.dumps({"policy": name, **row}), flush=True)
            _json(out / f"{name}-timings.json", measurements)
    return measurements


def _basal_masses(case, tp, count):
    """Whole-profile masses by (00±l) pair on a prefix of the fixed h-BN case."""
    from pyrite._backend import _to_cpu
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.cxr_grid import cxr_truncation_audit

    families = {}
    for h, k, order in case["hkl_list"]:
        if h or k or case.get("layer_radiators") is not None:
            raise ValueError("feature-share-v1 requires one basal (00l) reflection domain")
        families.setdefault(abs(order), []).append((h, k, order))
    rows = primary_subset(tp["segs"], np.arange(tp["Ne_lines"]) < count)
    device = runner._segments_on_device(rows)
    grid = np.asarray(tp["E_grid"])[[0, -1]]
    masses = np.zeros((count, len(families)))
    for col, hkls in enumerate(families.values()):
        audit = cxr_truncation_audit(case, tp["E_grid"], n_electrons=count)
        audit["mass_only"] = True
        runner._cxr_for_segments(
            device,
            grid,
            {**case, "hkl_list": hkls},
            tp["n_hat"],
            case.get("abs_layers"),
            tp.get("groove"),
            coherent=False,
            Ne=count,
            table_cache={},
            truncation_audit=audit,
        )
        if "electron_mass" in audit:
            masses[:, col] = _to_cpu(audit["electron_mass"])
    return list(families), masses


def _project(out, name, grid, f, full_p, time_ratio):
    """Per-bin variances and equal-time projection, including common costs."""
    analog, added, gain = spectrum_fom(f, full_p, time_ratio)
    np.savez(
        out / f"{name}-projected-bin-fom.npz",
        energy_eV=grid,
        probabilities=full_p,
        analog_variance=analog,
        added_variance=added,
        projected_fom=gain,
    )
    reference = f.sum(axis=0)
    supported, weak = spectral_masks(reference)
    summary = {}
    for label, mask in (("supported", supported), ("weak", weak)):
        valid = gain[mask & np.isfinite(gain)]
        summary[label] = dict(
            bins=int(mask.sum()),
            defined=int(valid.size),
            q05_q50_q95=np.quantile(valid, [0.05, 0.5, 0.95]).tolist() if valid.size else None,
        )
    return summary


def _mass_comparator(args, out, case, tp, f, widths, bands, common, all_line):
    """Time the existing two-stratum production screen on this same transport."""
    from pyrite._backend import _to_cpu
    from pyrite._line_roulette import LineRoulette
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.runner.cxr_grid import cxr_truncation_audit
    from pyrite.montecarlo.runner.emission_adapters import EmissionBatch
    from pyrite.montecarlo.runner.line_roulette import LineScreen

    policy = LineRoulette(
        floor=args.floor, keep_fraction=args.keep_fraction, pilot_histories=args.pilot
    )
    weighted = {**case, "line_roulette": policy.to_dict()}
    grid = tp["E_grid"]

    def score():
        screen = LineScreen(weighted, args.ne)
        batch = EmissionBatch(
            runner._segments_on_device(tp["segs"]),
            grid,
            weighted,
            tp["n_hat"],
            abs_layers=case.get("abs_layers"),
            groove=tp.get("groove"),
            electron_limit=args.ne,
            truncation_audit=cxr_truncation_audit(case, grid),
            line_screen=screen,
        )
        return np.asarray(_to_cpu(screen.score(batch))), screen

    score()
    times = []
    for _ in range(args.timing_repeats):
        (values, screen), elapsed = _timed(score)
        times.append(elapsed)
        skipped = ~screen.kept & (screen.probability == 1)
        if any(np.any(f[i]) for i in np.flatnonzero(skipped)):
            raise ValueError("mass screen skipped a nonzero reference spectrum")
        parity = _difference(
            values, (screen.kept / screen.probability) @ f, widths, args.parity_tolerance
        )
    ratio = float((common + all_line) / (common + np.median(times)))
    report, _ = conditional_errors(
        f, screen.probability, widths, bands, repeats=args.resamples, seed=args.resample_seed
    )
    return dict(
        record=screen.record(),
        screen_and_score_s=times,
        reference_parity=parity,
        constructed_request_ratio=ratio,
        conditional=report,
        projected_bin_fom=_project(out, "production", grid, f, screen.probability, ratio),
    )


def run(args):
    from pyrite._backend import BACKEND, REAL, _to_cpu
    from pyrite._continuum_grid import (
        CONTINUUM_GRID_MODEL,
        CONTINUUM_LOG_STEP,
        automatic_continuum_grid,
    )
    from pyrite.montecarlo.runner.oom import _ensure_pool_limit
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_axis

    out = _ignored_output(args.out)
    if BACKEND.name != "cuda":
        raise ValueError(f"remote CUDA gate required; resolved {BACKEND.name}")
    _ensure_pool_limit()
    settings = {
        k: v for k, v in vars(args).items() if k not in ("out", "deadline", "replay_observables")
    }
    _, sha = _deployment()
    state_path = out / "state.json"
    state = (
        json.loads(state_path.read_text())
        if state_path.exists()
        else {
            "schema": 1,
            "code_sha": sha,
            "settings": settings,
            "backend": BACKEND.name,
            "device": BACKEND.device.name,
            "dtype": np.dtype(REAL).name,
        }
    )
    if (
        state["code_sha"] != sha
        or state["settings"] != settings
        or state["dtype"] != np.dtype(REAL).name
    ):
        raise ValueError(
            "resume requires identical code, settings and dtype; choose new output root"
        )
    print(json.dumps(state), flush=True)
    case, tp = _transport(args, out, state)
    grid = np.asarray(tp["E_grid"], dtype=float)
    edges = np.asarray(_to_cpu(bin_axis(grid)[0]), dtype=float)
    widths = np.diff(edges)
    continuum = np.asarray(tp["E_brem"], dtype=float)
    automatic = np.array_equal(
        continuum, automatic_continuum_grid(args.material, args.energy * 1000)
    )
    np.save(out / "grid_eV.npy", grid)
    state.update(
        fixed_hkl=case["hkl_list"],
        grid_nodes=grid.size,
        grid_cell_band_eV=[float(edges[0]), float(edges[-1])],
        grid_sha256=hashlib.sha256(grid.tobytes()).hexdigest(),
        cxr_line_grid=dict(
            nodes=grid.size,
            node_range_eV=[float(grid[0]), float(grid[-1])],
            bin_cell_range_eV=[float(edges[0]), float(edges[-1])],
            bandwidth="resonance-population",
            resolution="resonance-local",
            quadrature="bin-mean",
        ),
        bremsstrahlung_continuum_grid=dict(
            nodes=continuum.size,
            node_range_eV=[float(continuum[0]), float(continuum[-1])],
            policy=CONTINUUM_GRID_MODEL if automatic else "explicit case grid",
            baseline_dlnE=CONTINUUM_LOG_STEP if automatic else None,
        ),
        line_grid_resolved=tp.get("diagnostic_grid"),
        n_segments=int(tp["segs"]["L_ang"].size),
    )
    _json(state_path, state)
    f = _capture_primaries(args, out, state, case, tp, widths)
    mass = np.asarray(f @ widths)
    representative = (
        int(np.argmax(mass)) == args.dominant_primary and mass.max() / mass.sum() >= 0.5
    )
    state.update(
        reference_tail=tail_statistics(mass),
        dominant_primary=int(np.argmax(mass)),
        known_rare_population_captured=bool(representative),
    )
    _json(state_path, state)
    if not representative:
        raise ValueError("known rare contribution not captured: retain evidence; redesign capture")
    # Full production spectrum warmup and repeats: separate line/continuum/characteristic cost.
    reference = f.sum(axis=0)
    _full_phase(case, tp, reference, widths, args.parity_tolerance)
    phases = []
    for _rep in range(args.phase_repeats):
        timing = _full_phase(case, tp, reference, widths, args.parity_tolerance)
        phases.append(timing)
        _json(out / "production-phases.json", phases)
    features, feature_seconds = _timed(lambda: angle_features(tp["segs"], tp["n_hat"], args.ne))
    x, rows = features
    pilot = args.pilot
    boundaries = sorted(
        {
            float(edges[0]),
            float(edges[-1]),
            *[
                value
                for value in (1000.0, 5000.0, 20000.0, 100000.0, 1000000.0)
                if edges[0] < value < edges[-1]
            ],
        }
    )
    bands = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    weights = band_weights(edges, bands)

    def fit():
        targets = (
            pilot_feature_shares(f[:pilot], widths, weights, _basal_masses(case, tp, pilot)[1])
            if args.pilot_target == "feature-share-v1"
            else f[:pilot] @ widths
        )
        model = fit_predictor(x[:pilot], targets)
        _, threshold = positive_probabilities(
            predict(x[:pilot], model), args.keep_fraction, args.floor
        )
        return model, threshold

    (model, threshold), fit_seconds = _timed(fit)
    frozen = dict(
        model=model,
        threshold=threshold,
        pilot_ids=[0, pilot],
        heldout_ids=[pilot, args.ne],
        pilot_target=args.pilot_target,
        band_edges_eV=bands,
    )
    _json(out / "frozen-predictor.json", frozen)

    def screen():
        current, _ = angle_features(tp["segs"], tp["n_hat"], args.ne)
        return positive_probabilities(
            predict(current, model), args.keep_fraction, args.floor, threshold=threshold
        )[0]

    reference_scores = spectral_importance(f, widths)
    heldout = screen()
    policies = {
        "posthoc-spectral-reference": (
            positive_probabilities(reference_scores, args.keep_fraction, args.floor)[0],
            0,
        ),
        "frozen-cheap-heldout": (heldout, pilot),
    }
    reports = {}
    for name, (p, start) in policies.items():
        report, variance = conditional_errors(
            f[start:], p[start:], widths, weights, repeats=args.resamples, seed=args.resample_seed
        )
        report.update(
            band_edges_eV=bands,
            sample_primary_ids=[start, args.ne],
            expected_segment_rows=float(p[start:] @ rows[start:]),
            measured_screen_features_s=feature_seconds,
            predictor_fit_s=fit_seconds if start else None,
            pilot_reference_capture_s=sum(state["per_primary_capture_s"][:pilot])
            if start
            else None,
            policy_definition=(
                f"Pilot log-target regression ({args.pilot_target}) on angular/path features; "
                "pilot-frozen top-score threshold, positive floor otherwise."
                if start
                else "Post-hoc score sqrt(sum_b width_b * "
                "(f_ib / max(sum_i f_ib, 1e-6 * spectrum_peak))**2); "
                "top-score threshold, positive floor otherwise. "
                "Heuristic reference, not optimized for a spectral error/cost objective."
            ),
            negative_result_scope="This policy and declared conditional spectral metrics only.",
            deployment_claim=False,
        )
        np.save(out / f"{name}-conditional-variance.npy", variance)
        np.save(out / f"{name}-probabilities.npy", p)
        report["timings"] = _measure_policy(
            args,
            out,
            name,
            case,
            tp,
            f,
            p,
            rows,
            widths,
            screen=screen if start else None,
            start=start,
        )
        all_times = [
            r["wall_s_including_screen_selection_gather_upload_setup"]
            for r in report["timings"]
            if r["arm"] == "all"
        ]
        kept_times = [
            r["wall_s_including_screen_selection_gather_upload_setup"]
            for r in report["timings"]
            if r["arm"] == "retained"
        ]
        report["median_batched_line_time_ratio"] = float(
            np.median(all_times) / np.median(kept_times)
        )
        if start:
            report["one_use_heldout_time_ratio_charging_pilot_setup"] = float(
                np.median(all_times)
                / (
                    np.median(kept_times)
                    + report["pilot_reference_capture_s"]
                    + feature_seconds
                    + fit_seconds
                )
            )
        reports[name] = report
        _json(out / "conditional-errors.json", reports)
    # A held-out timing ratio is not a whole-request ratio. Use the measured
    # all-512 comparator, and include the analog pilot output/cost exactly once.
    cheap = reports["frozen-cheap-heldout"]
    all_primaries = reports["posthoc-spectral-reference"]["timings"]
    all_line = float(
        np.median(
            [
                r["wall_s_including_screen_selection_gather_upload_setup"]
                for r in all_primaries
                if r["arm"] == "all"
            ]
        )
    )
    candidate_line = (
        float(
            np.median(
                [
                    r["wall_s_including_screen_selection_gather_upload_setup"]
                    for r in cheap["timings"]
                    if r["arm"] == "retained"
                ]
            )
        )
        + cheap["pilot_reference_capture_s"]
    )
    candidate_line += feature_seconds + fit_seconds
    common = state["transport_excluding_grid_and_capture_s"] + state["grid_resolution_s"]
    common += float(np.median([p["spectrum_s"] - p["estimator_s"]["spec"] for p in phases]))
    state["one_use_full_population_cost"] = dict(
        constructed_from_separately_measured_stages=True,
        directly_timed_whole_request=False,
        analog_primaries=args.ne,
        pilot_scored_analog=pilot,
        analog_line_s=all_line,
        candidate_line_s=candidate_line,
        common_transport_grid_other_spectrum_s=common,
        analog_request_s=common + all_line,
        candidate_request_s=common + candidate_line,
        request_ratio=(common + all_line) / (common + candidate_line),
        backend=BACKEND.name,
        dtype=np.dtype(REAL).name,
        continuum_route=(
            "portable fallback under global FP64"
            if BACKEND.name == "cuda" and np.dtype(REAL) == np.dtype(np.float64)
            else "configured production dispatch"
        ),
        artifact_capture_instrument_s_excluded=state["artifact_capture_s"],
    )
    # Timed heldout calls exclude the analog pilot. Restore it exactly once
    # for the full-population variance and charge its measured capture above.
    full_p = heldout.copy()
    full_p[:pilot] = 1.0
    state["predictor_full_population"], _ = conditional_errors(
        f, full_p, widths, weights, repeats=args.resamples, seed=args.resample_seed
    )
    state["projected_bin_fom"] = _project(
        out, "predictor", grid, f, full_p, state["one_use_full_population_cost"]["request_ratio"]
    )
    state["production_mass_screen"] = _mass_comparator(
        args, out, case, tp, f, widths, weights, common, all_line
    )
    baseline = state["production_mass_screen"]
    with np.load(out / "production-projected-bin-fom.npz") as data:
        production_p = data["probabilities"]
    policies = (
        ("production", production_p, baseline["constructed_request_ratio"]),
        ("predictor", full_p, state["one_use_full_population_cost"]["request_ratio"]),
    )
    band_yield = f @ weights.T
    for name, probabilities, ratio in policies:
        analog, added, gain = spectrum_fom(band_yield, probabilities, ratio)
        np.savez(
            out / f"{name}-bands.npz",
            band_edges_eV=bands,
            analog_variance=analog,
            added_variance=added,
            projected_fom=gain,
        )
    if args.pilot_target == "feature-share-v1":
        # Independent diagnostic work outside candidate timing. Only the
        # separately measured pilot above was available when fitting.
        orders, families = _basal_masses(case, tp, args.ne)
        np.testing.assert_allclose(
            families.sum(),
            baseline["record"]["line_mass_analog"],
            rtol=args.parity_tolerance,
            atol=0,
        )
        state["whole_profile_family_orders_abs_l"] = orders
        for name, probabilities, ratio in policies:
            analog, added, gain = spectrum_fom(families / args.ne, probabilities, ratio)
            np.savez(
                out / f"{name}-basal-families.npz",
                orders=orders,
                primary_mass=families,
                analog_mean_variance=analog,
                added_mean_variance=added,
                projected_fom=gain,
            )
    state.update(
        complete=True,
        production_phases=phases,
        reports=reports,
        host_peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        allocator=BACKEND.allocator_stats(),
        limitation=(
            "Conditional on one captured population; rare-event convergence and deployable "
            "FOM unproven. Neither policy provides a universal opportunity bound; "
            "a negative result does not reject roulette generally."
        ),
    )
    _json(state_path, state)


def _detector_bands(f, response, fractions):
    """Apply the fixed native response in bounded batches to limit scratch memory."""
    bands = np.empty((len(f), len(fractions)))
    for start in range(0, len(f), 32):
        rows = slice(start, start + 32)
        block = f[rows]
        native = response.apply_native(np.maximum(block, 0))
        if block.min() < 0:
            native -= response.apply_native(-np.minimum(block, 0))
        bands[rows] = native @ fractions.T
    return bands


def replay_observables(source):
    """Project saved full-population draws onto fixed source and recorded-energy windows."""
    from pyrite._grid_semantics import node_bin_edges_and_widths
    from pyrite.detectors.timepix_response import TimepixResponse

    state = json.loads((source / "state.json").read_text())
    n = state["settings"]["ne"]
    if not state.get("complete") or state["completed_primaries"] != n:
        raise ValueError("need a complete spectral capture")
    grid = np.load(source / "grid_eV.npy")
    edges, widths = node_bin_edges_and_widths(grid)
    if hashlib.sha256(grid.tobytes()).hexdigest() != state["grid_sha256"]:
        raise ValueError("capture grid changed")
    if edges[0] < 0 or edges[-1] > 300_000:
        raise ValueError("Timepix replay requires source cells within 0–300 keV")
    f = np.load(source / "per_primary.npy", mmap_mode="r")
    if f.shape != (n, grid.size) or not np.isfinite(f).all():
        raise ValueError("need finite primary spectra on the captured grid")
    reference = f.sum(axis=0)
    mass = f @ widths
    negative = -np.minimum(f, 0.0) @ widths
    if np.any(reference < 0) or np.any(negative > state["settings"]["parity_tolerance"] * mass):
        raise ValueError("negative aggregate density or excessive negative primary mass")
    peak = int(reference.argmax())
    if reference[peak] <= 0:
        raise ValueError("empty analog spectrum")
    # Freeze the connected half-height region on the analog sum. This is
    # a linear window integral, distinct from refitting a peak on each draw.
    below = np.flatnonzero(reference < reference[peak] / 2)
    left = int(below[below < peak].max(initial=-1)) + 1
    right = int(below[below > peak].min(initial=grid.size))
    settings = dict(dE_mc=50.0, dE_out=25.0, n_mc=4096, seed=879)
    response = TimepixResponse(grid, **settings)
    channels = response.out_edges_eV
    boundaries = [
        0.0,
        *(v for v in (5000.0, 20000.0, 100000.0) if v < channels[-1]),
        float(channels[-1]),
    ]
    bands = list(zip(boundaries[:-1], boundaries[1:], strict=True))
    # Native channels contain event mass, so only the overlap fraction applies.
    fractions = band_weights(channels, bands) / np.diff(channels)
    # Fourier reductions can leave small signed residues in otherwise
    # empty cells. Preserve them by linearity, using the same response for
    # both parts. Reject material negatives before folding any primary.
    detected = _detector_bands(f, response, fractions)
    np.testing.assert_allclose(
        detected.sum(axis=0), response.apply_native(reference) @ fractions.T, rtol=1e-10, atol=0
    )
    values = np.column_stack((mass, f[:, peak], f[:, left:right] @ widths[left:right], detected))
    report = dict(
        capture_sha=state["code_sha"],
        capture_settings=state["settings"],
        analysis_sha=_deployment()[1],
        grid_sha256=state["grid_sha256"],
        response_settings=settings,
        negative_mass_fraction=float(negative.sum() / mass.sum()),
        recorded_edges_eV=boundaries,
        peak_eV=float(grid[peak]),
        peak_window_eV=[float(edges[left]), float(edges[right])],
        timing="Projected from measured source stages including screen; excludes detector postprocessing",
    )
    for name, ratio in (
        ("production", state["production_mass_screen"]["constructed_request_ratio"]),
        ("predictor", state["one_use_full_population_cost"]["request_ratio"]),
    ):
        with np.load(source / f"{name}-projected-bin-fom.npz") as data:
            if not np.array_equal(data["energy_eV"], grid):
                raise ValueError(f"{name} projection grid mismatch")
            p = data["probabilities"]
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError("need positive finite request ratio")
        analog, added, gain = spectrum_fom(values, p, ratio)
        rows = []
        for i, column in enumerate(values.T):
            tail = tail_statistics(column)
            rows.append(
                dict(
                    reference=tail["total"],
                    ess=tail["ess"],
                    max_share=tail["max_share"],
                    analog_variance=float(analog[i]),
                    added_variance=float(added[i]),
                    conditional_rse=float(np.sqrt(added[i]) / tail["total"])
                    if tail["total"]
                    else None,
                    projected_fom=float(gain[i]) if np.isfinite(gain[i]) else None,
                )
            )
        report[name] = dict(
            request_ratio=ratio,
            probability_min=float(p.min()),
            in_axis=rows[0],
            peak_density=rows[1],
            peak_window=rows[2],
            detector_bands=rows[3:],
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--replay-observables",
        type=Path,
        help="Replay a completed, checksum-verified capture on CPU using fixed peak and Timepix bands",
    )
    parser.add_argument("--material", default="hbn")
    parser.add_argument("--energy", type=float, default=5000.0)
    parser.add_argument("--thickness", type=float, default=1e7)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--ne", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--core", choices=("per-electron", "cuda"), default="per-electron")
    parser.add_argument("--dominant-primary", type=int, default=159)
    parser.add_argument(
        "--pilot-target",
        choices=("mass", "feature-share-v1"),
        default="mass",
        help="Train on in-axis mass or maximum pilot share across mass, basal families, bands and supported bins.",
    )
    parser.add_argument("--pilot", type=int, default=128)
    parser.add_argument("--floor", type=float, default=0.1)
    parser.add_argument("--keep-fraction", type=float, default=0.1)
    parser.add_argument("--resamples", type=int, default=256)
    parser.add_argument("--resample-seed", type=int, default=879)
    parser.add_argument("--timing-repeats", type=int, default=4)
    parser.add_argument("--phase-repeats", type=int, default=2)
    parser.add_argument("--max-nodes", type=int, default=600000)
    parser.add_argument("--max-array-gib", type=float, default=3.0)
    parser.add_argument("--capture-minutes", type=float, default=40.0)
    parser.add_argument(
        "--parity-tolerance",
        type=float,
        default=5e-5,
        help="maximum L1/peak-normalized error, below the 1%% spectral gate margin",
    )
    args = parser.parse_args()
    if args.replay_observables:
        out = _ignored_output(args.out)
        _json(out / "observables.json", replay_observables(args.replay_observables))
        return
    if (
        not 5 <= args.pilot < args.ne
        or args.resamples < 2
        or min(args.timing_repeats, args.phase_repeats) < 2
    ):
        parser.error("need disjoint pilot/heldout populations and repeated measurements")
    args.deadline = time.monotonic() + args.capture_minutes * 60
    try:
        run(args)
    except Exception as error:
        out = _ignored_output(args.out)
        _json(out / "stopped.json", {"error": repr(error), "conditional_gate_complete": False})
        raise


if __name__ == "__main__":
    main()
