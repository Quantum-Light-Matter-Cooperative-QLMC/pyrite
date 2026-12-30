"""Matched A/P/F whole-score screen for the device absorption certificate (#1939).

A uses native analog blocking. P and F use the same pruning/setup policy;
F includes certificate reduction and readback in its measured time. Eight
counterbalanced rounds follow one warmup per arm. Independent all-FP64 A/P/F
and exact depth-weighted W rescoring audit the bound, outside headline timing.
Every score opens its own case-constants scope, charging recurring table
staging while allowing identical within-request reuse in all arms.
JSON retains failures and routes; the adjacent NPZ retains every spectrum.
This is an engineering screen, not a #1938 reliable-precision qualification.

An optional --fixture Python file exports prepare(args), with the fixture
contract from escape_pruning_profile_1568.prepare. Use it to load identical
frozen rows on CUDA and ROCm. It must provide input_identity in its metadata.
The default fixture fingerprints its actual transport arrays before replay.
Heavy fixtures belong on pinned remote deployments, one workload per device.
"""

import argparse
import hashlib
import json
import os
import platform
import runpy
import warnings
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, fields
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

ORDERS = ("APF", "PFA", "FAP", "FPA", "PAF", "AFP", "APF", "FPA")
SUBTRACTION_RTOL = 1e-12
ORACLE_RTOL = 1e-12
ORACLE_ATOL = float(np.nextafter(0.0, np.inf))
_DIGEST_CHUNK_BYTES = 4 << 20


def _array_digest(value):
    """Download large trajectory columns in batches, preserving the C-order bytes."""
    from pyrite._backend import _to_cpu

    # The archived scalar representation is a one-element vector.
    if not getattr(value, "ndim", 0):
        value = np.ascontiguousarray(_to_cpu(value))
    if value.dtype.hasobject:
        raise ValueError("cannot fingerprint object arrays")
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode())
    digest.update(str(value.shape).encode())
    if value.nbytes:
        # Slice before the download. Full-column host scratch can change
        # admission for the next request even though hashing is untimed.
        row_bytes = value.nbytes // len(value)
        rows = max(1, _DIGEST_CHUNK_BYTES // row_bytes)
        for start in range(0, len(value), rows):
            chunk = value[start : start + rows]
            digest.update(np.ascontiguousarray(_to_cpu(chunk)).view(np.uint8))
    return digest.hexdigest()


def _input_identity(transport):
    """Hash actual numeric rows, axes and normalization, outside scoring time."""
    fields = {"segments": transport["segs"]}
    fields["scoring"] = {
        key: transport[key]
        for key in ("E_grid", "E_brem", "n_hat", "Ne_lines", "Ne_brem")
        if key in transport
    }

    def numeric_fields(values):
        result = {}
        for name, value in values.items():
            if isinstance(value, dict):
                result[name] = numeric_fields(value)
            elif hasattr(value, "dtype") or isinstance(value, (int, float)):
                result[name] = _array_digest(value)
            elif isinstance(value, str):
                result[name] = value
        return result

    return {group: numeric_fields(values) for group, values in fields.items()}


def _prepare(args):
    if args.fixture is not None:
        fixture = runpy.run_path(str(args.fixture))["prepare"](args)
        if not fixture.get("metadata", {}).get("input_identity"):
            raise ValueError("custom fixture must declare metadata.input_identity")
        return fixture
    from escape_pruning_profile_1568 import prepare

    from pyrite.montecarlo import runner
    from pyrite.montecarlo.realization import core_pin_override

    original, identities = runner._transport_case, []

    def capture(*positional, **keywords):
        result = original(*positional, **keywords)
        identities.append(_input_identity(result))
        return result

    with core_pin_override("per-electron"), patch.object(runner, "_transport_case", capture):
        fixture = prepare(args)
    fixture["metadata"]["input_identity"] = identities
    fixture["metadata"]["transport_core"] = "per-electron"
    fixture["metadata"]["transport_backend"] = "cpu"
    return fixture


def _pins(fixture, args):
    from pyrite import _backend
    from pyrite._util.hashing import canonical_json_digest, file_sha256
    from pyrite.montecarlo.runner.case_tables import _case_bremslib_tables
    from pyrite.validation.check_records import _revision_for

    root = Path(__file__).resolve().parents[1]
    source = root / "src/pyrite/montecarlo/spectrum"
    paths = [
        Path(__file__),
        root / "pixi.lock",
        root / "src/pyrite/_device_constants.py",
        root / "src/pyrite/montecarlo/runner/emission.py",
        root / "checks/escape_pruning_profile_1568.py",
        root / "checks/score_qualification_1567_1568.py",
        root / "checks/absorption_pruning_budget_1570.py",
    ]
    paths += [
        source / name
        for name in (
            "brem.py",
            "brem_events.py",
            "brem_bremslib.py",
            "_brem_block_setup.py",
            "_escape_pruning.py",
            "_brem_fp64_fused.py",
            "_brem_cuda_p0.py",
            "_brem_certificate_kernels.py",
            "_escape_pruning_policy.py",
        )
    ]
    paths += sorted(source.glob("_brem_absorption_certificate*.py"))
    if args.fixture is not None:
        paths.append(args.fixture.resolve())
    tables = _case_bremslib_tables(fixture["case"]) if "case" in fixture else {}
    table_pins = {
        element: {
            "key": table.key,
            "manifest_digest": table.digest,
            "arrays": {
                field.name: _array_digest(getattr(table, field.name))
                for field in fields(table)
                if isinstance(getattr(table, field.name), np.ndarray)
            },
        }
        for element, table in (tables or {}).items()
    }
    runtime = {"python": platform.python_version(), "numpy": np.__version__}
    cp = _backend.xp
    if cp.__name__ == "cupy":
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        runtime.update(
            cupy=cp.__version__,
            device_id=device.id,
            device_name=props["name"].decode()
            if isinstance(props["name"], bytes)
            else props["name"],
            backend="rocm" if cp.cuda.runtime.is_hip else "cuda",
            runtime_version=cp.cuda.runtime.runtimeGetVersion(),
            driver_version=cp.cuda.runtime.driverGetVersion(),
        )
    else:
        runtime["backend"] = "cpu"
    payload = {
        "revision": _revision_for(root),
        "imported_backend": str(Path(_backend.__file__).resolve()),
        "source_sha256": {
            str(path.relative_to(root) if path.is_relative_to(root) else path): file_sha256(path)
            for path in paths
            if path.is_file()
        },
        "runtime": runtime,
        "real_dtype": np.dtype(_backend.REAL).name,
        "tables": table_pins or fixture.get("metadata", {}).get("tables"),
        "input_identity": fixture["metadata"]["input_identity"],
        "grid_sha256": _array_digest(fixture["energy_eV"]),
        "weights_sha256": _array_digest(fixture["weights"]),
        "environment": {
            key: os.environ.get(key)
            for key in (
                "PYRITE_MC_BACKEND",
                "PYRITE_FP64",
                "PYRITE_MATH",
                "PYRITE_CATALOG",
                "PYRITE_MC_TRANSPORT_CORE",
                "PYRITE_MC_TRANSPORT_PRECISION",
                "PYRITE_BREM_FP64_FUSED",
            )
        },
    }
    return {**payload, "sha256": canonical_json_digest(payload)}


def _score(fixture, policy, arm, args, *, mode="auto", observe=False):
    """Charge scope teardown, all readbacks and even refused certificate work."""
    from score_qualification_1567_1568 import vector

    from pyrite._device_constants import case_constants_scope
    from pyrite.montecarlo.spectrum._brem_absorption_certificate import (
        CertificateRefused,
        brem_certificate_scope,
    )
    from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override
    from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
    from pyrite.montecarlo.spectrum._escape_pruning_policy import qualification_scope

    sync = fixture.get("synchronize", lambda: None)
    values, certificate, collector, state, setup, dispatch = (None,) * 6
    constants = None
    row = {"arm": arm, "mode": mode, "status": "completed"}
    sync()
    start = perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, PYRITE_BREM_FP64_FUSED=mode))
                constants = stack.enter_context(case_constants_scope())
                state = stack.enter_context(
                    qualification_scope(
                        None if arm == "A" else policy,
                        route=fixture["route"],
                        purpose="final-spectrum",
                        affine_escape=fixture["affine_escape"],
                    )
                )
                if arm != "A":
                    setup = stack.enter_context(brem_setup_override(reuse=args.setup_reuse))
                dispatch = stack.enter_context(fp64_fused_observe() if observe else nullcontext())
                if arm == "F":
                    collector = stack.enter_context(brem_certificate_scope(coarsen=args.coarsen))
                if arm == "W":
                    from absorption_pruning_budget_1570 import dropped_unattenuated

                    stack.enter_context(dropped_unattenuated(depth_weighted=True))
                values = vector(fixture["score"]())
                if collector is not None:
                    certificate = vector(collector.spectrum(fixture["energy_eV"]))
        except CertificateRefused as error:
            row.update(status="refused", reason=str(error))
        except Exception as error:
            row.update(status="failed", reason=f"{type(error).__name__}: {error}")
        try:
            sync()
        except Exception as error:
            row.update(status="failed", reason=f"synchronization: {type(error).__name__}: {error}")
        row["seconds"] = perf_counter() - start
    row.update(
        warnings=[str(item.message) for item in captured],
        pruning=asdict(state) if state is not None else None,
        setup=asdict(setup) if setup is not None else None,
        certificate_stats=dict(collector.stats) if collector is not None else None,
        case_constants={
            "hits": constants.hits,
            "misses": constants.misses,
            "staged_bytes": constants.nbytes,
            "lifetime": "fresh per score; staging and release timed",
        }
        if constants is not None
        else None,
        dispatch=dispatch,
    )
    return values, certificate, row


def timing_summary(rounds):
    """Keep all paired samples; refused or incomplete F arms never pass."""
    pairs = []
    for group in rounds:
        if set(group) != set("APF"):
            continue
        a, p, f = (group[name]["seconds"] for name in "APF")
        pairs.append(
            {
                "overhead_over_analog": (f - p) / a,
                "speedup": a / f,
                "time_reduction": 1 - f / a,
                "faster": f < a,
            }
        )
    completed = len(pairs) == len(rounds) and all(
        row["status"] == "completed" for group in rounds for row in group.values()
    )
    result = {"pairs": pairs, "complete": completed, "passes_engineering_screen": False}
    if pairs:
        overhead = float(np.median([row["overhead_over_analog"] for row in pairs]))
        reduction = float(np.median([row["time_reduction"] for row in pairs]))
        wins = sum(row["faster"] for row in pairs)
        result.update(
            median_overhead_over_analog=overhead,
            median_speedup=float(np.median([row["speedup"] for row in pairs])),
            median_time_reduction=reduction,
            wins=wins,
            passes_engineering_screen=bool(
                completed
                and len(pairs) >= 8
                and overhead <= 0.25
                and reduction >= 0.05
                and wins >= np.ceil(7 * len(pairs) / 8)
            ),
        )
    return result


def _oracle_roundoff(depth, certificate):
    return ORACLE_RTOL * np.maximum(depth, certificate) + ORACLE_ATOL


def numerical_summary(analog, pruned, certificate, depth, weights, bands):
    """Audit one FP64 matched sample with nonnegative linear observables."""
    arrays = [np.asarray(value, dtype=np.float64) for value in (analog, pruned, certificate, depth)]
    if len({value.shape for value in arrays}) != 1 or any(
        value.ndim != 1 or not value.size or not np.isfinite(value).all() or np.any(value < 0)
        for value in arrays
    ):
        raise ValueError("audit needs same-shaped finite nonnegative spectra")
    analog, pruned, certificate, depth = arrays
    slack = SUBTRACTION_RTOL * float(analog.max())
    oracle_slack = _oracle_roundoff(depth, certificate)
    omitted = analog - pruned
    allowance = 1e-6 * np.maximum(pruned, 1e-9 * float(analog.max()))
    chain = bool(
        np.all(omitted >= -slack)
        and np.all(omitted <= depth + slack)
        and np.all(depth <= certificate + oracle_slack)
    )
    result = {
        "scope": "matched_sample",
        "subtraction_rounding_slack": slack,
        "oracle_roundoff": {
            "relative": ORACLE_RTOL,
            "absolute": ORACLE_ATOL,
            "maximum": float(oracle_slack.max()),
            "scope": "W-versus-C audit only; not an added certificate budget",
        },
        "containment_pass": chain,
        "node_allowance_pass": bool(np.all(certificate <= allowance)),
        "max_omission_minus_bound": float(np.max(omitted - certificate)),
        "max_depth_minus_bound": float(np.max(depth - certificate)),
        "min_omission": float(omitted.min()),
        "observables": {},
    }
    for name, q in {"integrated": weights, **bands}.items():
        q = np.asarray(q, dtype=np.float64)
        if q.shape != analog.shape or not np.isfinite(q).all() or np.any(q < 0):
            raise ValueError("linear certificate projections require nonnegative finite weights")
        retained, bound = float(pruned @ q), float(certificate @ q)
        result["observables"][name] = {
            "analog": float(analog @ q),
            "pruned": retained,
            "omitted": float(omitted @ q),
            "certificate": bound,
            "exact_depth": float(depth @ q),
            "allowance": float(allowance @ q),
            "bound_over_retained": bound / retained if retained > 0 else None,
            "allowance_pass": bound <= float(allowance @ q),
        }
    return result


def _save(report, arrays, output):
    from pyrite._util.hashing import file_sha256

    output.parent.mkdir(parents=True, exist_ok=True)
    archive = output.with_suffix(".npz")
    np.savez_compressed(archive, **arrays)
    report["spectra"] = {"path": archive.name, "sha256": file_sha256(archive)}
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False, default=_json_value) + "\n"
    )


def _json_value(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"non-JSON benchmark metadata: {type(value).__name__}")


def _memory(fixture):
    import psutil

    return {
        "host_rss_bytes": psutil.Process().memory_info().rss,
        "device_snapshot": fixture.get("memory", lambda: None)(),
        "scope": "snapshot, not an allocation peak",
    }


def _record(fixture, policy, arm, args, report, arrays, key, *, mode="auto", observe=False):
    before = _memory(fixture)
    values, bound, row = _score(fixture, policy, arm, args, mode=mode, observe=observe)
    row.update(memory_before=before, memory_after=_memory(fixture))
    report["samples"][key] = row
    if values is not None:
        arrays[key] = values
    if bound is not None:
        arrays[key + "_certificate"] = bound
    if row["status"] == "failed":
        raise RuntimeError(f"{key}: {row['reason']}")
    return row


def _reference_audit(fixture, policy, args, report, arrays):
    report["references"] = {}
    for arm in "APFW":
        report["references"][arm] = _record(
            fixture, policy, arm, args, report, arrays, f"fp64_{arm}", mode="fp64", observe=True
        )
    if report["references"]["F"]["status"] != "completed":
        report["numerical"] = {"status": "refused", "reason": "FP64 certificate unavailable"}
        return
    report["numerical"] = numerical_summary(
        arrays["fp64_A"],
        arrays["fp64_P"],
        arrays["fp64_F_certificate"],
        arrays["fp64_W"],
        fixture["weights"],
        fixture.get("band_weights", {}),
    )
    report["numerical"]["retained_fp64_bitwise"] = np.array_equal(
        arrays["fp64_P"], arrays["fp64_F"]
    )


def _parity(report, arrays):
    comparisons = []
    budgets = []
    certificates = []
    peak = float(arrays["fp64_A"].max()) if "fp64_A" in arrays else None
    for index, group in enumerate(report["rounds"]):
        complete = (
            set(group) == set("APF")
            and all(group[name]["status"] == "completed" for name in "APF")
            and all(f"r{index}_{name}" in arrays for name in "APF")
        )
        if complete:
            comparisons.append(bool(np.array_equal(arrays[f"r{index}_P"], arrays[f"r{index}_F"])))
            if peak is not None:
                certificate_allowance = 1e-6 * np.maximum(arrays[f"r{index}_P"], 1e-9 * peak)
                allowance = certificate_allowance + SUBTRACTION_RTOL * peak
                budgets.append(
                    bool(np.all(np.abs(arrays[f"r{index}_A"] - arrays[f"r{index}_F"]) <= allowance))
                )
                bound = arrays.get(f"r{index}_F_certificate")
                depth = arrays.get("fp64_W")
                certificates.append(
                    bool(
                        bound is not None
                        and depth is not None
                        and bound.shape == depth.shape == allowance.shape
                        and np.all(np.isfinite(bound) & (bound >= 0))
                        and np.all(depth <= bound + _oracle_roundoff(depth, bound))
                        and np.all(bound <= certificate_allowance)
                    )
                )
        else:
            comparisons.append(False)
            budgets.append(False)
            certificates.append(False)
    report["retained_auto_bitwise"] = bool(comparisons and all(comparisons))
    report["production_node_allowance_pass"] = bool(budgets and all(budgets))
    report["production_certificate_audit_pass"] = bool(certificates and all(certificates))
    report["production_certificate_roundoff"] = {
        "relative": ORACLE_RTOL,
        "absolute": ORACLE_ATOL,
        "scope": "W-versus-C audit only; not an added certificate budget",
    }
    report["production_precision_scope"] = (
        "observed matched auto-versus-FP64 audit; not a proof of production rounding error"
    )
    if "fp64_A" in arrays:
        from score_qualification_1567_1568 import errors

        report["production_vs_fp64"] = {
            arm: errors(arrays[f"fp64_{arm}"], arrays[f"r0_{arm}"])
            for arm in "AP"
            if f"r0_{arm}" in arrays and f"fp64_{arm}" in arrays
        }


def _disposition(report):
    numerical = report["numerical"]
    if numerical.get("status") == "refused" or not report["timing"]["complete"]:
        return "unsupported_or_incomplete"
    valid = (
        all(
            numerical.get(key)
            for key in ("containment_pass", "node_allowance_pass", "retained_fp64_bitwise")
        )
        and report["retained_auto_bitwise"]
        and report["production_node_allowance_pass"]
        and report["production_certificate_audit_pass"]
    )
    if not valid:
        return "numerical_failure"
    return (
        "engineering_candidate"
        if report["timing"]["passes_engineering_screen"]
        else "correct_but_too_expensive"
    )


def run(args):
    from pyrite._backend import REAL
    from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

    if np.dtype(REAL) != np.dtype(np.float64):
        raise ValueError("set PYRITE_FP64=1; the certificate screen requires FP64 rows")
    args.route, args.adaptive, args.characteristic_group = "bremslib", None, None
    policy = EscapePruningPolicy(args.threshold, args.photon_block, admission=not args.raw_pruning)
    report = {
        "schema": "pyrite.absorption-pruning-certificate.v1",
        "issue": 1939,
        "status": "preparing",
        "reliable_precision_qualification": "unresolved",
        "certificate_claim": "matched-sample omitted nonnegative source contributions only",
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "policy": policy.to_dict(),
        "orders": [ORDERS[i % len(ORDERS)] for i in range(args.rounds)],
        "timing_boundary": (
            "synchronized score, fresh case constants, scope teardown, "
            "spectrum and certificate host readback; checkpoint files excluded"
        ),
        "numerical_allowances": {
            "node_relative": 1e-6,
            "peak_floor": 1e-9,
            "subtraction_relative_to_peak": SUBTRACTION_RTOL,
            "oracle_relative_to_max_W_C": ORACLE_RTOL,
            "oracle_absolute": ORACLE_ATOL,
        },
        "samples": {},
        "rounds": [],
    }
    arrays = {}
    try:
        fixture = _prepare(args)
        report.update(metadata=fixture["metadata"], pins=_pins(fixture, args), status="running")
        arrays.update(
            energy_eV=np.asarray(fixture["energy_eV"]), weights=np.asarray(fixture["weights"])
        )
        for name, weights in fixture.get("band_weights", {}).items():
            arrays["band_" + name] = np.asarray(weights)
        for arm in "APF":
            _record(fixture, policy, arm, args, report, arrays, f"warm_{arm}")
        for index, order in enumerate(report["orders"]):
            group = {}
            report["rounds"].append(group)
            for arm in order:
                group[arm] = _record(fixture, policy, arm, args, report, arrays, f"r{index}_{arm}")
            _save(report, arrays, args.output)
        report["timing"] = timing_summary(report["rounds"])
        _reference_audit(fixture, policy, args, report, arrays)
        _parity(report, arrays)
        report["disposition"] = _disposition(report)
        report["status"] = "completed"
    except Exception as error:
        report.update(status="failed", reason=f"{type(error).__name__}: {error}")
    _save(report, arrays, args.output)
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident electron energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--primaries", type=int, default=128)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--threshold", type=float, default=1e-8)
    parser.add_argument("--photon-block", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--coarsen", default="16x16", metavar="RxA")
    parser.add_argument("--setup-reuse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--raw-pruning", action="store_true", help="explicitly bypass public workload admission"
    )
    parser.add_argument(
        "--fixture", type=Path, help="custom frozen-artifact loader exporting prepare(args)"
    )
    args = parser.parse_args(argv)
    if args.output.suffix != ".json":
        parser.error("output must have the .json suffix")
    try:
        args.coarsen = tuple(int(value) for value in args.coarsen.lower().split("x"))
        if len(args.coarsen) != 2 or min(args.coarsen) < 1 or max(args.coarsen) > 64:
            raise ValueError
    except ValueError:
        parser.error("--coarsen must be two integers in [1, 64], for example 16x16")
    if args.rounds < 8 or min(args.primaries, args.photon_block) < 1:
        parser.error("use at least eight rounds and positive primaries/photon block")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("use a fresh output path; existing evidence is never overwritten")
    return args


def main():
    report = run(parse_args())
    print(
        json.dumps({key: report[key] for key in ("status", "timing", "numerical") if key in report})
    )
    if report["status"] == "failed" or report.get("disposition") == "numerical_failure":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
