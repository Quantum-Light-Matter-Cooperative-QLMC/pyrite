"""Qualify opt-in lattice staging inside a complete CPU BremsLib case (#1793)."""

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.util import find_spec
from inspect import isbuiltin
from time import perf_counter, process_time
from unittest.mock import patch

import numba
import numpy as np
from threadpoolctl import threadpool_info

import pyrite as pr
from pyrite import api
from pyrite._backend import BACKEND, REAL
from pyrite.config import CxrReflections, FixedSampling, RadiationNumerics
from pyrite.datasets import require_verified
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import lattice_share as layer_share
from pyrite.montecarlo.spectrum import brem_lattice_share as share
from pyrite.validation.check_records import current_revision
from pyrite.xsgen.elsepa import catalog as elsepa_catalog

REGIMES = ("empty", "partial", "warm", "table-hit")
BINDINGS = ("share_profiles", "share_theta_delta", "share_integrals")
ARRAYS = ("E_grid", "E_grid_brem", "spec", "spec_characteristic", "brem", "brem_wide")
# Radius (cm) and density (g/cm³) used to key the released fixture tables.
# The lattice calculation can differ in its last bits across platforms.
ELSEPA_FIXTURE_SOLIDS = {
    "ge": (1.2248933407316531e-08, 5.32809830618012),
    "hopg": (7.1042950623783435e-09, 2.266455299255964),
    "silicon": (1.175824341353227e-08, 2.3291534103942357),
}
# The #1763 relative budget covers libm rounding in profile interpolation
# and the angular reduction. Small residuals from DDCS subtraction may
# lose relative accuracy. Allow a short absolute rounding budget on DDCS
# only, scaled by its parent node, and require exact zeros in final bins.
RTOL = 128 * np.finfo(np.float64).eps
THREADS = (
    "NUMBA_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "PYRITE_FFT_THREADS",
)


def build_case(fixture):
    histories = 16
    if fixture == "ge-si":
        energy_keV, tilt = 65.0, 30.0
        layers = (pr.geometry.Layer("ge", 1200.0), pr.geometry.Layer("silicon", 2600.0))
    else:
        energy_keV, tilt = 100.0, 45.0
        layers = (pr.geometry.Layer("hopg", 2000.0), pr.geometry.Layer("silicon", 3000.0))
    scene = pr.Scene(
        pr.Beam(
            energy_keV=energy_keV,
            transverse=pr.beams.PointSpot(),
            longitudinal=pr.beams.PointBunch(),
        ),
        pr.geometry.Stack(layers, tilt, footprint=None),
        pr.detectors.PlanarDetector(pr.detectors.PlanarPose((0, 0, 10)), size_mm=(1.0, 1.0)),
        physics=pr.Physics(
            inelastic_model="continuous",
            straggling=True,
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
        ),
        numerics=pr.Numerics(
            sampling=FixedSampling(cxr_histories=histories, brem_histories=histories),
            radiation=RadiationNumerics(
                cxr_reflections=CxrReflections(n_families=8),
                energy_bins=pr.detectors.EnergyBins(
                    cxr=np.linspace(1e3, 2e4, 100),
                    brem=np.geomspace(1e3, (energy_keV - 1) * 1e3, 96),
                ),
            ),
            seed=1793,
        ),
    )
    return api.build_case(scene)


def pinned_elsepa_solid(original, key):
    solid = original(key)
    if solid is None or solid.key not in ELSEPA_FIXTURE_SOLIDS:
        return solid
    radius, density = ELSEPA_FIXTURE_SOLIDS[solid.key]
    np.testing.assert_allclose(
        (solid.radius_cm, solid.density_g_cm3), (radius, density), rtol=RTOL, atol=0.0
    )
    return replace(solid, radius_cm=radius, density_g_cm3=density)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def same_bytes(first, second):
    return (
        first.dtype == second.dtype
        and first.shape == second.shape
        and (digest(first) == digest(second))
    )


def rss_bytes():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


@dataclass
class Audit:
    cache: share.ProfileCache
    requests: list = field(default_factory=list)
    profile_hits: int = 0
    touched: list = field(default_factory=list)
    calls: Counter = field(default_factory=Counter)
    native_profile_rows: int = 0
    corrected: list = field(default_factory=list)
    transport: list = field(default_factory=list)
    layer_segments: list = field(default_factory=list)

    def profiles(self, original, kernel, g, T, k, used, cache):
        assert cache is self.cache
        result = original(kernel, g, T, k, used, cache)
        if result is not None:
            rows, _ = result
            # Match the production ProfileCache key, including the tip-adjusted
            # photon grid bytes. Track order as well as unique rows.
            self.requests.extend((float(g[i]), float(T), k.size, k.tobytes()) for i in rows)
        return result

    def finish(self, original, table, element, ddcs, in_range, ferrite):
        base = np.asarray(table.scaled_ddcs_mb_sr)
        mask = in_range | (base < 0).any(axis=(1, 2))
        self.touched.append((element, np.flatnonzero(mask).tolist()))
        return original(table, element, ddcs, in_range, ferrite)

    def track_transport(self, original, *args, **kwargs):
        result = original(*args, **kwargs)
        segments = result["segs"]
        counts = np.bincount(segments["layer"], minlength=2).tolist()
        assert len(counts) == 2 and min(counts) > 0
        self.layer_segments.append(counts)
        self.transport.append(
            {k: digest(v) for k, v in segments.items() if isinstance(v, np.ndarray)}
        )
        return result

    def track_binding(self, name, original, *args):
        self.calls[name] += 1
        if name == "share_profiles":
            self.native_profile_rows += args[1].size
        return original(*args)

    def install(self, stack, probe):
        stack.enter_context(
            patch.object(share, "_share_profiles", partial(self.profiles, share._share_profiles))
        )
        stack.enter_context(
            patch.object(share, "_finish_table", partial(self.finish, share._finish_table))
        )
        stack.enter_context(
            patch.object(
                runner, "_transport_case", partial(self.track_transport, runner._transport_case)
            )
        )
        if probe.ferrite is not None:
            for name in BINDINGS:
                symbol = f"spectrum_host_{name}"
                binding = getattr(probe.ferrite.native, symbol)
                assert isbuiltin(binding), f"{symbol} must come from the compiled wheel"
                stack.enter_context(
                    patch.object(
                        probe.ferrite.native, symbol, partial(self.track_binding, name, binding)
                    )
                )


class Probe:
    def __init__(self, case, native):
        self.case = case
        self.ferrite = share._FerriteShare() if native else None
        self.cache = share.ProfileCache() if self.ferrite is None else self.ferrite.cache
        self.full = {}
        self.tables = {}
        self.stage_s = 0.0

    def run(self, regime, *, audit=None):
        # A table-cache hit bypasses staging entirely. Keep the production
        # cache key and logic active, but start with fresh tables for the three
        # profile-cache scenarios. Seed partial rows from the same arm.
        layer_share._CACHE.clear()
        if regime == "table-hit":
            layer_share._CACHE.update(self.tables)
        seed = self.full if regime in ("warm", "table-hit") else {}
        if regime == "partial":
            seed = {key: value.copy() for key, value in list(self.full.items())[::2]}
        self.cache.store = seed.copy()
        self.cache.nbytes = sum(value.nbytes for value in seed.values())
        self.stage_s = 0.0
        original = layer_share._corrected_tables

        def stage(radiator, hkls, composition, tables, floor):
            start = perf_counter()
            result = original(radiator, hkls, composition, tables, floor, _ferrite=self.ferrite)
            self.stage_s += perf_counter() - start
            if audit is not None:
                audit.corrected.append((tables, result[0], [el for el, _ in composition]))
            return result

        with ExitStack() as stack:
            stack.enter_context(patch.object(layer_share, "_corrected_tables", stage))
            stack.enter_context(patch.object(share, "_PROFILE_CACHE", self.cache))
            if audit is not None:
                audit.install(stack, self)
            cpu_start = process_time()
            start = perf_counter()
            out = runner.run_case(self.case, record_timing=True, transport_core="per-electron")
            wall = perf_counter() - start
            cpu = process_time() - cpu_start
        if audit is not None:
            seen = set(seed)
            for key in audit.requests:
                audit.profile_hits += key in seen
                seen.add(key)
            assert seen == self.cache.store.keys()
            assert all(self.cache.store[key] is value for key, value in seed.items())
        return out, {
            "whole_case_s": wall,
            "process_cpu_s": cpu,
            "transport_s": out["_t_transport"],
            "staging_including_conversion_s": self.stage_s,
            "peak_process_rss_bytes": rss_bytes(),
            "profile_cache_bytes": self.cache.nbytes,
            "segments": out["n_segments"],
        }

    def prime(self, *, audit=None):
        result = self.run("empty", audit=audit)
        self.full = self.cache.store.copy()
        self.tables = layer_share._CACHE.copy()
        assert self.full and len(self.tables) == 2
        return result


def compare_outputs(actual, expected):
    bytes_equal = {}
    for name in ARRAYS:
        got, want = actual[name], expected[name]
        if name in ("brem", "brem_wide"):
            np.testing.assert_allclose(got, want, rtol=RTOL, atol=0)
        else:
            np.testing.assert_array_equal(got, want)
        bytes_equal[name] = same_bytes(got, want)
    got, want = (
        np.trapezoid(result["brem_wide"], result["E_grid_brem"]) for result in (actual, expected)
    )
    assert want > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=0)
    bytes_equal["integrated_yield"] = same_bytes(got, want)
    return bytes_equal


def compare_tables(actual, expected):
    bytes_equal = {}
    for (parents, tables, elements), (_, reference, _) in zip(actual, expected, strict=True):
        assert list(tables) == list(reference) == list(parents)
        for element in elements:
            parent, got, want = parents[element], tables[element], reference[element]
            assert (got.key, got.digest) == (want.key, want.digest) == (parent.key, parent.digest)
            assert np.any(got.scaled_ddcs_mb_sr < parent.scaled_ddcs_mb_sr)
            ddcs_error = np.abs(got.scaled_ddcs_mb_sr - want.scaled_ddcs_mb_sr)
            assert np.all(ddcs_error <= RTOL * np.abs(parent.scaled_ddcs_mb_sr))
            np.testing.assert_allclose(got.scaled_sdcs_mb, want.scaled_sdcs_mb, atol=0, rtol=RTOL)
            bytes_equal[element] = {
                "ddcs": same_bytes(got.scaled_ddcs_mb_sr, want.scaled_ddcs_mb_sr),
                "sdcs": same_bytes(got.scaled_sdcs_mb, want.scaled_sdcs_mb),
                "ddcs_sha256": digest(got.scaled_ddcs_mb_sr),
                "sdcs_sha256": digest(got.scaled_sdcs_mb),
                "shape": got.scaled_ddcs_mb_sr.shape,
                "key": parent.key,
                "digest": parent.digest,
            }
    return bytes_equal


def audit_probe(probe, regime):
    audit = Audit(probe.cache)
    if regime == "empty":
        out, _ = probe.prime(audit=audit)
    else:
        out, _ = probe.run(regime, audit=audit)
    assert out["n_segments"] > 0 and all(
        x["corrected"] for x in out["brem_lattice_share"]["layers"]
    )
    total = len(audit.requests)
    if regime == "table-hit":
        assert not audit.corrected and not total and not audit.calls
        assert all(layer_share._CACHE[key] is entry for key, entry in probe.tables.items())
        return out, audit
    assert len(audit.corrected) == 2
    assert total == len(set(audit.requests)) == len(probe.full)
    assert audit.profile_hits == {"empty": 0, "partial": (total + 1) // 2, "warm": total}[regime]
    if probe.ferrite is not None:
        assert audit.calls["share_integrals"] == 4
        assert audit.calls["share_theta_delta"] == sum(len(rows) for _, rows in audit.touched)
        assert audit.native_profile_rows == total - audit.profile_hits
    return out, audit


def parity(case, *, fallback):
    baseline = Probe(case, native=False)
    candidate = Probe(case, native=not fallback)
    report = {}
    for regime in REGIMES:
        expected, ref = audit_probe(baseline, regime)
        actual, got = audit_probe(candidate, regime)
        assert got.transport == ref.transport
        assert got.requests == ref.requests
        assert got.touched == ref.touched
        if regime == "empty":
            cold_outputs = expected, actual
        else:
            for out, cold in zip((expected, actual), cold_outputs, strict=True):
                assert all(compare_outputs(out, cold).values())
        table_report = compare_tables(got.corrected, ref.corrected)
        if regime in ("partial", "warm"):
            assert table_report == report["empty"]["table_byte_agreement"]
        report[regime] = {
            "segments": expected["n_segments"],
            "layer_segments": got.layer_segments,
            "profile_rows_unique": len(set(got.requests)),
            "profile_rows_hit": got.profile_hits,
            "profile_hit_fraction": got.profile_hits / len(got.requests) if got.requests else None,
            "touched_energy_rows": {element: len(rows) for element, rows in got.touched},
            "compiled_calls": got.calls,
            "compiled_profile_rows": got.native_profile_rows,
            "output_byte_agreement": compare_outputs(actual, expected),
            "output_sha256": {name: digest(actual[name]) for name in ARRAYS},
            "table_byte_agreement": table_report,
            "integrated_yield": np.trapezoid(actual["brem_wide"], actual["E_grid_brem"]),
        }
    return report


def measure(case, *, native, reverse):
    probe = Probe(case, native=native)
    _, cold = probe.prime()
    samples = {}
    order = tuple(reversed(REGIMES)) if reverse else REGIMES
    for regime in order:
        _, samples[regime] = probe.run(regime)
    return {"arm": "ferrite" if native else "python", "cold_first_case": cold, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "fallback", "python", "ferrite"))
    parser.add_argument("--fixture", choices=("hopg-si", "ge-si"), default="hopg-si")
    parser.add_argument("--reverse", action="store_true", help="Reverse within-arm regime order")
    args = parser.parse_args()
    assert BACKEND.name == "cpu" and np.dtype(REAL) == np.float64
    threads = {key: os.environ.get(key) for key in THREADS}
    assert numba.get_num_threads() == 1 and set(threads.values()) == {"1"}
    assert not numba.config.DISABLE_JIT
    for name in ("CXR", "RNG", "BREM"):
        assert os.environ.get(f"PYRITE_FERRITE_{name}", "0") == "0"
    start = perf_counter()
    case = build_case(args.fixture)
    setup_s = perf_counter() - start
    assert case.get("reflection_selection") is None
    if args.mode == "fallback":
        assert find_spec("_pyrite_ferrite") is None
    with patch.object(
        elsepa_catalog,
        "elemental_solid",
        partial(pinned_elsepa_solid, elsepa_catalog.elemental_solid),
    ):
        if args.mode in ("parity", "fallback"):
            result = parity(case, fallback=args.mode == "fallback")
        else:
            result = measure(case, native=args.mode == "ferrite", reverse=args.reverse)
    kernel = require_verified("brem-lattice-share")
    with kernel.open("rb") as handle:
        kernel_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {
        "revision": current_revision(),
        "fixture": args.fixture,
        "mode": args.mode,
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "numba": numba.__version__,
        "thread_limits": threads,
        "thread_pools": threadpool_info(),
        "kernel_sha256": kernel_digest,
        "cold_case_lowering_s": setup_s,
        "results": result,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
