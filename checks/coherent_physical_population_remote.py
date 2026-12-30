"""Issue 350 charge-weighted CUDA validation; run through pyrite remote jobs.

One persisted transport serves every ladder rung, including scheduler slices.
These are numerical comparisons, not production window or sampling certificates.
"""

import argparse
import hashlib
import json
import pickle
import resource
import time
import warnings
from pathlib import Path

import numpy as np

from pyrite.validation._spectral_error import require_resolved_density


def _atomic(path, value, *, binary=False):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb" if binary else "w") as stream:
        if binary:
            pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            json.dump(value, stream, indent=2, allow_nan=False)
    temporary.replace(path)


def _host(value):
    from pyrite._backend import _to_cpu

    if isinstance(value, dict):
        return {key: _host(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_host(item) for item in value)
    if hasattr(value, "dtype") and hasattr(value, "shape"):
        return np.asarray(_to_cpu(value))
    return value


def _stamp():
    path = Path(".pyrite-sync")
    if not path.exists():
        raise RuntimeError("run this check in a stamped pyrite remote checkout")
    return dict(line.split(": ", 1) for line in path.read_text().splitlines() if ": " in line)


def _require_gpu():
    from pyrite._backend import BACKEND, REAL

    if BACKEND.name != "cuda" or np.dtype(REAL) != np.dtype(np.float64):
        raise RuntimeError("this remote check requires CUDA float64")


def _gpu_limits():
    from pyrite._backend import xp
    from pyrite.materials.crystal import HBARC_EV_ANG
    from pyrite.montecarlo import mc_cxr_spectrum
    from pyrite.montecarlo.spectrum.coherent_population import (
        CoherentSamplingError,
        CoherentSamplingWarning,
        require_resolved_power,
    )

    energy = np.arange(700.0, 1500.0, 2.0)

    def tracks(count):
        return {
            "r_mid": np.tile([0.0, 0.0, 5.0], (count, 1)),
            "v_hat": np.tile([0.0, 0.0, 1.0], (count, 1)),
            "L_ang": np.full(count, 10.0),
            "E_keV": np.full(count, 30.0),
            "t_ang": np.zeros(count),
            "t0_ang": np.zeros(count),
            "elec_id": np.arange(count),
            "Ne": count,
            "thickness_ang": 10.0,
            "crystal_width_ang": None,
            "crystal_height_ang": None,
        }

    def spectrum(segments, population):
        return mc_cxr_spectrum(
            segments,
            energy,
            "hopg",
            [(0, 0, 2)],
            B_ang2=0.8,
            n_hat=np.array([1.0, 0.0, 0.1]),
            coherent=True,
            physical_electrons=population,
        )

    single = spectrum(tracks(1), 1)
    if np.any(~np.isfinite(single)) or np.max(single) <= 0:
        raise AssertionError("invalid CUDA single-electron reference")
    for count in (2, 3, 7):
        np.testing.assert_allclose(
            spectrum(tracks(count), 12), 12 * single, rtol=1e-10, equal_nan=False
        )
    # Two identical fields differing only by arrival phase E Δ(ct)/(ℏc).
    # The two cross terms give (12-1) cos(phase) times the single yield.
    # Zero delay recovers the aligned limit. Validation: coherent-physical-bunch-population
    for delay_ang in (1.0, 5.0):
        pair = tracks(2)
        pair["t0_ang"][1] = delay_ang
        pair.update(initial_t0_ang=pair["t0_ang"].copy(), initial_r_ang=np.zeros((2, 3)))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", CoherentSamplingWarning)
            signed = spectrum(pair, 12)
        sampling = []
        for item in caught:
            if isinstance(item.message, CoherentSamplingWarning):
                sampling.append(item.message.diagnostics)
            else:
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        expected = single * (1 + 11 * np.cos(energy * delay_ang / HBARC_EV_ANG))
        np.testing.assert_allclose(signed, expected, rtol=1e-10, equal_nan=False)
        if delay_ang == 1.0 and (sampling or np.any(signed <= 0)):
            raise AssertionError("expected a resolved positive pair estimate")

    # The 5 Å control is negative over the whole axis. Keep its expected
    # warning separate from the warnings of the real smoke/ladder runs.
    if len(sampling) != 1 or not np.all(signed < 0):
        raise AssertionError("expected one warning and unclipped negative pair estimates")
    diagnostic = sampling[0]
    expected_fields = {
        "quantity": "spectral_power",
        "total_count": int(energy.size),
        "negative_count": int(energy.size),
        "nonfinite_count": 0,
        "first_invalid_index": 0,
        "first_invalid_energy_eV": float(energy[0]),
        "incident_samples": 2,
        "physical_electrons": 12,
        "pair_weight": 11,
    }
    if not diagnostic or any(diagnostic.get(k) != v for k, v in expected_fields.items()):
        raise AssertionError(f"unexpected signed pair diagnostics: {diagnostic}")
    np.testing.assert_allclose(
        diagnostic["minimum_finite_raw_power"], 2 * np.min(signed), rtol=1e-10
    )
    try:
        spectrum(tracks(1), 12)
    except CoherentSamplingError:
        pass
    else:
        raise AssertionError("one incident sample cannot resolve a distinct pair")
    try:
        require_resolved_power(xp.asarray([1.0, np.nan, -4.0, -np.inf]))
    except CoherentSamplingError as error:
        invalid = error.diagnostics
        if not invalid or (
            invalid["negative_count"],
            invalid["nonfinite_count"],
            invalid["first_invalid_index"],
            invalid["minimum_finite_raw_power"],
        ) != (1, 2, 1, -4.0):
            raise AssertionError(f"unexpected nonfinite diagnostics: {invalid}") from error
    else:
        raise AssertionError("nonfinite power was not refused")
    return {
        "aligned_samples": [2, 3, 7],
        "physical_electrons": 12,
        "negative_warning": diagnostic,
        "single_sample_refusal": True,
        "nonfinite_refusal": invalid,
    }


def _case(args):
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.longitudinal import LongitudinalDistribution
    from pyrite.campaign.sweep import build_cases

    smoke = args.mode == "smoke"
    samples = 200 if smoke else 40
    sweep = material_sweep(
        "hopg",
        catalog_profile="standard",
        n_families=2,
        energy_keV=60.0 if smoke else args.energy,
        thickness_ang=1e5 if smoke else 1e7,
        tilt_deg=45.0 if smoke else 5.0,
        tilt_azim_deg=135.0 if smoke else 0.0,
        crystal_width_mm=5.0,
        crystal_height_mm=5.0,
        transverse_fwhm_mm=0.1 if smoke else 1.0,
        longitudinal=LongitudinalDistribution("gaussian", envelope_rms_fs=0.001) if smoke else None,
        bunch_length_fs=None if smoke else 100.0,
        cxr_grid_policy={"windows": True, "max_points": args.max_points},
        n_electrons=samples,
        n_electrons_brem=samples,
    )
    case = dict(build_cases(sweep, samples, samples, coherent_emission=True)[0])
    case.update(seed=1 if smoke else 7, bunch_charge_pc=args.charge_pc)
    if sorted(case["hkl_list"]) != [(0, 0, index) for index in (-4, -2, 2, 4)]:
        raise RuntimeError("expected the signed HOPG (002) and (004) families")
    return case


def _replay_transport(record_path, config, stamp):
    """Import trusted prior-run inputs, validating them against their evidence."""
    from pyrite.energy_grid.convergence import require_identical_segments, segment_fingerprint

    record_path = Path(record_path)
    snapshot = record_path.with_suffix(".transport.pkl")
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    with snapshot.open("rb") as stream:
        snapshot_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        saved = pickle.load(stream)
    source_stamp = record["stamp"]
    if not source_stamp.get("code_digest") or not source_stamp.get("code_tables_digest"):
        raise RuntimeError("source record lacks code/table provenance")
    if saved["config"] != config or record["config"] != config:
        raise RuntimeError("replay inputs differ from the source record/snapshot")
    if (
        saved["digest"] != source_stamp["code_digest"]
        or saved.get("tables_digest") != source_stamp["code_tables_digest"]
    ):
        raise RuntimeError("source snapshot belongs to different code/tables")
    if source_stamp["code_tables_digest"] != stamp.get("code_tables_digest"):
        raise RuntimeError("replay requires the original table digest")
    case, transport = saved["case"], saved["transport"]
    require_identical_segments(record["fingerprint"], segment_fingerprint(transport["segs"]))
    if (
        case["Ne"] != record["incident_samples"]
        or transport["Ne_lines"] != record["incident_samples"]
        or case["bunch_charge_pc"] != config["charge_pc"]
    ):
        raise RuntimeError("replay population differs from its source evidence")
    energy = np.asarray(transport["E_grid"], dtype=float)
    axis = record["auto_record"]
    if (
        energy.ndim != 1
        or energy.size < 2
        or np.any(~np.isfinite(energy))
        or np.any(np.diff(energy) <= 0)
        or energy.size != axis["num"]
        or energy[0] != axis["start_eV"]
        or energy[-1] != axis["stop_eV"]
    ):
        raise RuntimeError("replay axis differs from its source evidence")
    provenance = {
        "record": str(record_path.resolve()),
        "record_sha256": hashlib.sha256(record_bytes).hexdigest(),
        "snapshot_sha256": snapshot_digest,
        "stamp": source_stamp,
        "fingerprint": record["fingerprint"],
    }
    return case, transport, provenance


def run(args):
    from pyrite._backend import BACKEND, REAL, _to_cpu
    from pyrite._cxr_windows import FeatureSeed, build_window_plan
    from pyrite.energy_grid.convergence import (
        representative_spacing,
        require_identical_segments,
        spectrum_observables,
    )
    from pyrite.energy_grid.convergence_case import CaseLadder
    from pyrite.montecarlo import runner
    from pyrite.montecarlo.spectrum.coherent_population import (
        CoherentSamplingError,
        physical_bunch_electrons,
    )

    started = time.perf_counter()
    output = Path(args.out)
    snapshot = output.with_suffix(".transport.pkl")
    config = {
        key: value
        for key, value in vars(args).items()
        if key not in {"out", "max_minutes", "transport_record"}
    }
    stamp = _stamp()
    result = (
        json.loads(output.read_text())
        if output.exists()
        else {
            "config": config,
            "stamp": stamp,
            "evals": {},
            "state": "prepared",
        }
    )
    if result["config"] != config or any(
        result["stamp"].get(key) != stamp.get(key) for key in ("code_digest", "code_tables_digest")
    ):
        raise RuntimeError("refusing to resume with changed inputs, code or table digest")
    replay = None
    if getattr(args, "transport_record", None):
        source_path = Path(args.transport_record)
        if (
            source_path.resolve() == output.resolve()
            or source_path.with_suffix(".transport.pkl").resolve() == snapshot.resolve()
        ):
            raise RuntimeError("replay output must differ from its source record and snapshot")
        if "transport_source" not in result and (output.exists() or snapshot.exists()):
            raise RuntimeError("replay requires a fresh output stem or a matching replay record")
        replay = _replay_transport(source_path, config, stamp)
        if "transport_source" in result and result["transport_source"] != replay[2]:
            raise RuntimeError("replay source changed since the previous slice")
        result["transport_source"] = replay[2]
    elif "transport_source" in result:
        raise RuntimeError("resuming an imported transport requires --transport-record")
    if result["state"] == "done":
        return 0
    caught = []

    def persist():
        # Every resumable checkpoint carries warnings, even before a slice exits.
        result["warnings"] = list(
            dict.fromkeys(result.get("warnings", []) + [str(item.message) for item in caught])
        )
        _atomic(output, result)

    persist()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _require_gpu()
            if "gpu_limits" not in result:
                result["gpu_limits"] = _gpu_limits()
            if snapshot.exists():
                with snapshot.open("rb") as stream:
                    saved = pickle.load(stream)
                if (
                    saved["config"] != config
                    or saved["digest"] != stamp["code_digest"]
                    or saved.get("tables_digest") != stamp.get("code_tables_digest")
                    or saved.get("transport_source") != result.get("transport_source")
                ):
                    raise RuntimeError("transport snapshot belongs to different inputs/code/source")
                case, transport = saved["case"], saved["transport"]
                ladder = CaseLadder(case, transport=transport, coherent=True)
            elif replay is not None:
                case, transport, _ = replay
                ladder = CaseLadder(case, transport=transport, coherent=True)
                _atomic(
                    snapshot,
                    {
                        "config": config,
                        "digest": stamp["code_digest"],
                        "tables_digest": stamp.get("code_tables_digest"),
                        "case": case,
                        "transport": transport,
                        "transport_source": result["transport_source"],
                    },
                    binary=True,
                )
            else:
                case = _case(args)
                t0 = time.perf_counter()
                result["physical_electrons"] = physical_bunch_electrons(case)
                result["incident_samples"] = case["Ne"]
                persist()
                print(
                    "transport",
                    args.mode,
                    "incident",
                    case["Ne"],
                    "physical",
                    result["physical_electrons"],
                    flush=True,
                )
                transport = runner._transport_case(case, transport_core="auto")
                ladder = CaseLadder(case, transport=transport, coherent=True)
                result["transport_and_grid_wall_s"] = time.perf_counter() - t0
                _atomic(
                    snapshot,
                    {
                        "config": config,
                        "digest": stamp["code_digest"],
                        "tables_digest": stamp.get("code_tables_digest"),
                        "case": case,
                        "transport": _host(transport),
                    },
                    binary=True,
                )
            if "fingerprint" in result:
                require_identical_segments(result["fingerprint"], ladder.fingerprint)
            result.update(
                fingerprint=ladder.fingerprint,
                dtype=np.dtype(REAL).name,
                physical_electrons=physical_bunch_electrons(case),
                incident_samples=transport["Ne_lines"],
                case={
                    key: case.get(key)
                    for key in (
                        "crystal",
                        "hkl_list",
                        "B_ang2",
                        "E0_keV",
                        "thickness_ang",
                        "tilt_deg",
                        "tilt_azim_deg",
                        "theta_obs_rad",
                        "dtheta_obs_rad",
                        "seed",
                        "bunch_charge_pc",
                        "bunch_length_fs",
                        "longitudinal_distribution",
                        "beam_fwhm_mm",
                        "crystal_width_mm",
                        "crystal_height_mm",
                    )
                },
            )
            record = transport.get("diagnostic_grid") or {}
            result["auto_record"] = {
                key: record.get(key)
                for key in (
                    "num",
                    "start_eV",
                    "stop_eV",
                    "coherent_windows",
                    "min_spacing_eV",
                )
            }
            persist()
            automatic = np.asarray(transport["E_grid"], dtype=float)
            representative_spacing(automatic)
            if args.mode == "smoke":
                t0 = time.perf_counter()
                spectra = runner._spectrum_case(case, transport)
                energy = np.asarray(spectra["E_grid"], dtype=float)
                np.testing.assert_array_equal(energy, automatic)
                for name in ("spec", "spec_coherent"):
                    density = np.asarray(_to_cpu(spectra[name]), dtype=float)
                    require_resolved_density(energy, density, name)
                    total = float(np.trapezoid(density, energy))
                    if not np.isfinite(total) or total <= 0:
                        raise AssertionError(f"unresolved {name} yield")
                    result[name + "_yield"] = total
                result["spectrum_wall_s"] = time.perf_counter() - t0
            else:
                plan = record["window_plan"]
                rows = [row for row in record["coherent_windows"]["rows"] if row.get("points")]
                if not rows or not any(seed["source"] == "pxr-coherent" for seed in plan["seeds"]):
                    raise RuntimeError("ladder needs active coherent windows")
                if not np.isfinite(args.reference_divisor) or args.reference_divisor <= 2:
                    raise ValueError("reference must be finer than the doubled coherent resolution")
                # Rows take the all-electron step only below their switch energy.
                finest = min(
                    min(row["step_electron_eV"], row["step_all_eV"])
                    if row.get("electron_step_from_eV") is None
                    or row["electron_step_from_eV"] > row["window_eV"][0]
                    else row["step_electron_eV"]
                    for row in rows
                )
                reference_step = finest / args.reference_divisor
                for name in ("auto", "finer", "reference"):
                    if name in result["evals"]:
                        continue
                    if name == "auto":
                        energy = automatic
                    elif name == "finer":
                        seeds = [FeatureSeed(**seed) for seed in plan["seeds"]]
                        seeds = [
                            FeatureSeed(**{**seed.payload(), "spacing_eV": seed.spacing_eV / 2})
                            if seed.source == "pxr-coherent"
                            else seed
                            for seed in seeds
                        ]
                        refined_plan = build_window_plan(
                            plan["start_eV"],
                            plan["stop_eV"],
                            plan["backbone_spacing_eV"],
                            seeds,
                        )
                        if refined_plan.num > args.reference_points:
                            raise RuntimeError(
                                f"finer axis needs {refined_plan.num} points above its explicit budget"
                            )
                        energy = refined_plan.coordinates()
                    else:
                        points = int(np.ceil((automatic[-1] - automatic[0]) / reference_step)) + 1
                        if points > args.reference_points:
                            raise RuntimeError(
                                f"reference needs {points} points above its explicit budget"
                            )
                        energy = np.linspace(automatic[0], automatic[-1], points)
                    if name != "auto":
                        representative_spacing(energy)
                        np.testing.assert_array_equal(energy[[0, -1]], automatic[[0, -1]])
                        previous = "auto" if name == "finer" else "finer"
                        if energy.size <= result["evals"][previous]["num"]:
                            raise RuntimeError(f"{name} ladder axis did not refine {previous}")
                    t0 = time.perf_counter()
                    print("evaluating", name, int(energy.size), "coordinates", flush=True)
                    density = ladder.lines(energy)
                    require_resolved_density(energy, density, name)
                    observables = spectrum_observables(
                        energy, density, np.zeros_like(energy), detectors={}
                    )
                    measured = {
                        key: float(observables[key]) for key in ("yield", "centroid_eV", "fwhm_eV")
                    }
                    if any(not np.isfinite(value) or value <= 0 for value in measured.values()):
                        raise ArithmeticError(f"unresolved {name} observables: {measured}")
                    result["evals"][name] = {
                        "num": int(energy.size),
                        "wall_s": time.perf_counter() - t0,
                        **measured,
                        "step_eV": float((automatic[-1] - automatic[0]) / (energy.size - 1))
                        if name == "reference"
                        else None,
                    }
                    persist()
                    print(name, result["evals"][name], flush=True)
                    BACKEND.release_memory()
                    if (
                        name != "reference"
                        and time.perf_counter() - started >= args.max_minutes * 60
                    ):
                        result["state"] = "between-rungs"
                        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                        persist()
                        return 75
                reference = result["evals"]["reference"]
                for name in ("auto", "finer"):
                    evaluated = result["evals"][name]
                    for key in ("yield", "centroid_eV", "fwhm_eV"):
                        error = abs(evaluated[key] - reference[key]) / abs(reference[key])
                        evaluated[key + "_rel"] = error
                        if error > 1e-3:
                            raise AssertionError(
                                f"{name} {key} relative error {error} exceeds 1e-3"
                            )
        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result.pop("error", None)
        result.pop("sampling_diagnostics", None)
        result["state"] = "done"
        persist()
        print("done", output, flush=True)
        return 0
    except Exception as error:
        result.update(state="failed", error=f"{type(error).__name__}: {error}")
        result.pop("sampling_diagnostics", None)
        if isinstance(error, CoherentSamplingError) and error.diagnostics is not None:
            result["sampling_diagnostics"] = error.diagnostics
        persist()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ladder", "smoke"), required=True)
    parser.add_argument(
        "--energy",
        type=float,
        choices=(30.0, 60.0),
        default=30.0,
        help="ladder mode only; smoke mode always runs 60 keV (the value is still logged in config)",
    )
    parser.add_argument("--charge-pc", type=float, default=1.0)
    parser.add_argument("--max-points", type=int, default=20000000)
    parser.add_argument("--reference-points", type=int, default=40000000)
    parser.add_argument("--reference-divisor", type=float, default=3.0)
    parser.add_argument("--max-minutes", type=float, default=10.0)
    parser.add_argument(
        "--transport-record",
        help="Replay a trusted prior JSON record and adjacent .transport.pkl without new transport",
    )
    parser.add_argument("--out", required=True)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
