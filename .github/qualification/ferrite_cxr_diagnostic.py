"""Capture untimed, same-input stage and spectrum differences for the pinned Cu case."""

import argparse
import contextlib
import io
import json
import os
import platform
from pathlib import Path
from unittest.mock import patch

import numpy as np
from ferrite_cxr import ARRAYS, qualification_environment, workload

from pyrite._native_cpu import load_native_cpu
from pyrite.montecarlo.spectrum.cxr._kernels import (
    _interp_gather1d,
    _interp_index,
    _log_interp_fraction,
)
from pyrite.montecarlo.spectrum.cxr._line_interp import _gather_line_tables
from pyrite.validation.check_records import current_revision

BRACKET = ("index", "fraction", "log_fraction", "below", "above")
GATHER = ("chi_re", "chi_im", "u_re", "u_im", "attenuation")
STAGES = (*BRACKET, *GATHER[:4], "blended_log_mu", "exp", "attenuation")
SIGN = np.uint64(1 << 63)


def ordered_float(values):
    """Map finite doubles to consecutive integers across zero, collapsing signed zero."""
    bits = values.view(np.uint64)
    magnitude = bits & (SIGN - np.uint64(1))
    return np.where(bits & SIGN, SIGN - magnitude, SIGN + magnitude)


def error_metrics(reference, candidate):
    absolute = np.abs(candidate - reference)
    ulps = np.maximum(ordered_float(reference), ordered_float(candidate)) - np.minimum(
        ordered_float(reference), ordered_float(candidate)
    )
    relative = np.full(absolute.shape, np.nan)
    np.divide(absolute, np.abs(reference), out=relative, where=reference != 0)
    return absolute, relative, ulps


def difference(reference, candidate):
    """Report exact mismatches and finite errors, without a qualification tolerance."""
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise RuntimeError("Stage operands have different shapes or dtypes")
    if reference.dtype == np.float64:
        differs = reference.view(np.uint64) != candidate.view(np.uint64)
    else:
        differs = reference != candidate
    delta = {"values": reference.size, "differing": int(differs.sum())}
    if delta["differing"]:
        first = tuple(int(i) for i in np.unravel_index(np.argmax(differs), differs.shape))
        delta["first"] = {
            "index": first,
            "reference": repr(reference[first].item()),
            "candidate": repr(candidate[first].item()),
        }
    if reference.dtype == np.float64:
        left, right = reference[differs], candidate[differs]
        finite = np.isfinite(left) & np.isfinite(right)
        absolute, relative, ulps = error_metrics(left[finite], right[finite])
        delta.update(
            max_absolute=float(absolute.max(initial=0)),
            max_relative=float(np.nanmax(relative, initial=0)),
            max_ulp=int(ulps.max(initial=0)),
            nonfinite_mismatches=int((~finite).sum()),
            zero_reference_mismatches=int(np.count_nonzero(left[finite] == 0)),
        )
    return delta


class ProductionStages:
    """Observe the dense Cu path while returning the original native results."""

    def __init__(self, native):
        self.native_bracket = native.line_bracket
        self.native_gather = native.line_gather
        self.pending = None
        self.blocks = []

    def bracket(self, energy, grid):
        if self.pending is not None:
            raise RuntimeError("Expected one dense gather per production bracket")
        native = self.native_bracket(energy, grid)
        idx, fraction, below, above = _interp_index(energy, grid)
        numpy = (idx, fraction, _log_interp_fraction(energy, grid, idx), below, above)
        block = {
            name: difference(ref, actual)
            for name, ref, actual in zip(BRACKET, numpy, native, strict=True)
        }
        self.pending = numpy, native, block, energy, grid
        return native

    def gather(self, *args):
        if self.pending is None:
            raise RuntimeError("Expected a production bracket before the dense gather")
        numpy, native, block, energy, grid = self.pending
        self.pending = None
        # Production makes inputs contiguous. Validate the actual bracket consumed
        # by the gather before using the paired NumPy bracket on these same tables.
        if any(
            difference(saved, incoming)["differing"]
            for saved, incoming in zip(native, args[:5], strict=True)
        ):
            raise RuntimeError("Unexpected packed or modified bracket in the pinned Cu case")
        tables = args[5:]
        actual = self.native_gather(*args)
        # The native binding takes (*bracket, *tables, table_rows); the shared
        # NumPy route takes (bracket, table_rows, *tables).
        reference = _gather_line_tables(None, numpy, tables[-1], *tables[:-1])
        fixed_bracket = _gather_line_tables(None, args[:5], tables[-1], *tables[:-1])
        for name, ref, out in zip(GATHER, reference, actual, strict=True):
            block[name] = difference(ref, out)
        block["same_bracket_couplings"] = {
            name: difference(ref, out)
            for name, ref, out in zip(GATHER[:4], fixed_bracket[:4], actual[:4], strict=True)
        }
        numpy_log_fraction = numpy[2]
        if block["index"]["differing"]:
            numpy_log_fraction = _log_interp_fraction(energy, grid, native[0])
        block["same_index_log_fraction"] = difference(numpy_log_fraction, native[2])
        if block["same_index_log_fraction"]["differing"]:
            swapped = (*native[:2], np.ascontiguousarray(numpy_log_fraction), *native[3:])
            native_numpy_log = self.native_gather(*swapped, *tables)[-1]
        else:
            native_numpy_log = actual[-1]
        block["swap_numpy_log_fraction"] = difference(actual[-1], native_numpy_log)
        block["attenuation_after_numpy_log_fraction"] = difference(reference[-1], native_numpy_log)

        # Cu has one elemental mu row. Ask the same Rust blend used by mu to
        # expose the pre-exp value through a coupling output. Reuse the actual
        # log fraction as the coupling's linear fraction for this probe.
        log_mu, table_row = tables[-2:]
        if log_mu.shape[0] != 1:
            raise RuntimeError("The Cu attenuation probe requires one elemental row")
        idx, _, log_fraction, below, above = native
        native_log, *_, native_mu = self.native_gather(
            idx,
            log_fraction,
            log_fraction,
            below,
            above,
            *([log_mu] * 5),
            np.zeros_like(table_row),
        )
        if difference(actual[-1], native_mu)["differing"]:
            raise RuntimeError("The native attenuation probe failed to replay production")
        numpy_log = _interp_gather1d(idx, log_fraction, below, above, log_mu[0])
        block["blended_log_mu"] = difference(numpy_log, native_log)
        # Match NumPy's array shape and endpoint calls. The operands passed to
        # both exponential implementations now come from the same Rust blend.
        numpy_exp = np.exp(native_log[None, ...])[0]
        numpy_exp = np.where(below, np.exp(log_mu[:, 0])[0], numpy_exp)
        numpy_exp = np.where(above, np.exp(log_mu[:, -1])[0], numpy_exp)
        block["exp"] = difference(numpy_exp, actual[-1])
        block["attenuation_after_numpy_exp"] = difference(fixed_bracket[-1], numpy_exp)
        self.blocks.append(block)
        return actual

    def report(self):
        if self.pending is not None or not self.blocks:
            raise RuntimeError("Incomplete production CXR trace")
        return {
            "gather_calls": len(self.blocks),
            "gather_pairs": sum(block["attenuation"]["values"] for block in self.blocks),
            "first_divergent_stage": next(
                (stage for stage in STAGES if any(b[stage]["differing"] for b in self.blocks)),
                None,
            ),
            "blocks": self.blocks,
        }


def spectrum_report(baseline, ferrite):
    if difference(baseline["E_grid"], ferrite["E_grid"])["differing"]:
        raise RuntimeError("Cannot pair CXR bins on different energy grids")
    energy = baseline["E_grid"]
    reference, candidate = baseline["spec"], ferrite["spec"]
    if (
        energy.ndim != 1
        or reference.shape != energy.shape
        or candidate.shape != energy.shape
        or not np.isfinite([reference, candidate]).all()
    ):
        raise RuntimeError("Expected a finite one-dimensional Cu spectrum on the pinned grid")
    bins = np.flatnonzero(reference.view(np.uint64) != candidate.view(np.uint64))
    absolute, relative, ulps = error_metrics(reference[bins], candidate[bins])
    yields = [np.trapezoid(values, energy) for values in (reference, candidate)]
    return {
        "errors": difference(reference, candidate),
        "node_integral": {"numpy": yields[0], "ferrite": yields[1], "delta": yields[1] - yields[0]},
        "differing_bins": [
            {
                "index": int(index),
                "energy_eV": energy[index],
                "numpy": reference[index],
                "ferrite": candidate[index],
                "numpy_hex": reference[index].hex(),
                "ferrite_hex": candidate[index].hex(),
                "absolute": absolute[i],
                "relative": None if np.isnan(relative[i]) else relative[i],
                "ulp": int(ulps[i]),
            }
            for i, index in enumerate(bins)
        ],
    }


def cpu_dispatch():
    runtime = io.StringIO()
    with contextlib.redirect_stdout(runtime):
        np.show_runtime()
    cpuinfo = Path("/proc/cpuinfo")
    ufuncs = np.lib.introspect.opt_func_info(func_name="exp|log1p", signature="d")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "libc": platform.libc_ver(),
        "linux_cpu": cpuinfo.read_text().split("\n\n", 1)[0] if cpuinfo.exists() else None,
        "runner_image": os.environ.get("ImageVersion"),  # noqa: SIM112
        "numpy_ufunc_dispatch": {name: ufuncs.get(name, {}).get("dd") for name in ("exp", "log1p")},
        "numpy_runtime": runtime.getvalue(),
        "numpy_disable_cpu_features": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
    }


def check_timed_replay(directory, report):
    for arm in ("baseline", "ferrite"):
        timed = json.loads((directory / f"{arm}.json").read_text())
        if timed["forced"] != (arm == "ferrite") or len(timed["samples"]) != 4:
            raise RuntimeError(f"Invalid timed {arm} arm or sample count")
        for field in ("revision", "parameters"):
            if timed[field] != report[field]:
                raise RuntimeError(f"The {arm} diagnostic disagrees with the timed {field}")
        for index, sample in enumerate(timed["samples"]):
            if sample["arrays"] != report["array_hashes"][arm]:
                raise RuntimeError(f"The {arm} diagnostic did not replay timed sample {index}")
            for key in ("gather_calls", "gather_pairs"):
                expected = report["production"][key] if arm == "ferrite" else 0
                if sample[key] != expected:
                    raise RuntimeError(f"The {arm} diagnostic disagrees with timed {key}")


def diagnose(directory, *, smoke):
    native = load_native_cpu(force=True)
    trace = ProductionStages(native)
    hashes, arrays, parameters = {}, {}, {}
    for arm, forced in (("baseline", False), ("ferrite", True)):
        captured = {}
        with patch.dict(os.environ, {"PYRITE_FERRITE_CXR": str(int(forced))}):
            qualification_environment(forced)
            run, case = workload(capture_arrays=captured.update)
            parameters[arm] = json.loads(json.dumps(case, default=str))
            with contextlib.ExitStack() as patches:
                if forced:
                    patches.enter_context(patch.object(native, "line_bracket", trace.bracket))
                    patches.enter_context(patch.object(native, "line_gather", trace.gather))
                hashes[arm] = run()["arrays"]
        if hashes[arm].keys() != ARRAYS:
            raise RuntimeError(f"Unexpected {arm} output arrays")
        arrays[arm] = captured
    if parameters["baseline"] != parameters["ferrite"]:
        raise RuntimeError("Diagnostic arms used different case inputs")
    report = {
        "revision": current_revision(),
        "parameters": parameters["baseline"],
        "cpu_dispatch": cpu_dispatch(),
        "production": trace.report(),
        "array_hashes": hashes,
        "array_byte_equal": {
            name: hashes["baseline"][name] == hashes["ferrite"][name] for name in sorted(ARRAYS)
        },
        "spec": spectrum_report(arrays["baseline"], arrays["ferrite"]),
    }
    directory.mkdir(parents=True, exist_ok=True)
    report["timed_replay"] = "skipped" if smoke else "passed"
    try:
        if not smoke:
            check_timed_replay(directory, report)
    except RuntimeError as error:
        report["timed_replay"] = str(error)
        raise
    finally:
        (directory / "diagnostic.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    print(f"First divergent CXR stage: {report['production']['first_divergent_stage']}")
    print(f"Spectrum errors: {report['spec']['errors']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run without prior timed-arm outputs")
    cli = parser.parse_args()
    diagnose(cli.directory, smoke=cli.smoke)
