"""Paired mixed-electron CPU qualification. Keep diagnostic hooks out of warm rounds."""

import argparse
import json
import os
import random
from collections import Counter
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from functools import cache
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import ferrite_electron_copy as base
import numba
import numpy as np

from pyrite import Beam, Detector, Numerics, Physics, Scene, api, beams, config, geometry
from pyrite.console import config as store
from pyrite.detectors import EnergyBins
from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused
from pyrite.montecarlo.transport import batching, hard_radiative, secondaries

_BUDGET = 768 * 1024**2
# (transport, launch policy, native scorer)
_PAIRS = {
    "numba": ("numba", "small", False),
    "score": ("numba", "small", True),
    "transport": ("accounted", "small", False),
    "both": ("accounted", "small", True),
}
_SIZING = {name: ("accounted", name, False) for name in ("small", "large", "replay", "probe")}


def _fixture(name):
    if name in ("layered", "layered-memo"):
        return api.build_case(
            Scene(
                Beam(
                    energy_keV=100,
                    transverse=beams.PointSpot(),
                    longitudinal=beams.PointBunch(),
                ),
                geometry.Stack.on_substrate(
                    "mos2",
                    1e4,
                    "silicon",
                    1e5,
                    tilt_deg=30,
                    footprint=geometry.Footprint(5, 5),
                ),
                Detector(),
                physics=Physics(
                    transport_mode="mixed",
                    mixed_c1=0.0,
                    mixed_c2=0.05,
                    straggling=False,
                    bremsstrahlung_model="bremslib",
                    radiative_model="bremslib-soft-hard",
                    radiative_cutoff_eV=1000,
                    cxr_source="none",
                ),
            ),
            Numerics(
                transport=config.TransportNumerics(energy_model="midpoint"),
                sampling=config.FixedSampling(16, 16),
                seed=1432,
                radiation=config.RadiationNumerics(
                    energy_bins=EnergyBins(
                        cxr=np.linspace(1000, 20000, 16), brem=np.geomspace(2000, 95000, 24)
                    )
                ),
            ),
        )
    case = base._case("mixed", bins=192 if name == "wide" else 24, secondaries=name == "cascade")
    return replace(case, radiative_moment_model="exact") if name == "exact" else case


def _observe(stack, launches, counts):
    native = base.load_native_cpu(force=True)
    batch = native.transport_electron_batch

    def launch(specs, *args, **kwargs):
        assert kwargs.get("mixed_elastic") is not None
        assert "allocate_output" in kwargs
        profile = []
        rows, state = batch(specs, *args, **kwargs, profile=profile)
        record = dict(zip(base._NATIVE_MEASURES, profile[0], strict=True))
        start, width, cap = specs
        record.update(
            start=start,
            width=width,
            capacity=cap,
            rows=len(rows[1]),
            counts=state[0].tolist(),
            rejected=bool(state[0].max() > cap),
        )
        launches.append(record)
        return rows, state

    def watch(module, name):
        original = getattr(module, name)

        def timed(*args, **kwargs):
            start = perf_counter_ns()
            result = original(*args, **kwargs)
            counts[name + "_ns"] += perf_counter_ns() - start
            counts[name] += 1
            if name == "_staged_rows":
                counts["staged_bytes"] += base._ndarray_bytes(result)
            return result

        stack.enter_context(patch.object(module, name, timed))

    stack.enter_context(patch.object(native, "transport_electron_batch", launch))
    for owner, names in (
        (native, ("brem_accumulate",)),
        (fused, ("_staged_rows", "_spectrum_tile", "_spectrum_photon_tiles")),
        (
            base._ferrite_electron,
            ("_allocate_columns", "_layers", "_mixed_layers", "_bounds", "_copy_launch_bytes"),
        ),
        (batching, ("_join_owned_host_columns",)),
        (hard_radiative, ("complete_hard_radiative_events",)),
        (secondaries, ("_harvest", "_join")),
        (store, ("_read_store",)),
    ):
        for name in names:
            watch(owner, name)


def _diagnostic(case, arm, threads):
    transport, tuning, score = arm
    schedule, flags = base._settings(tuning, transport, brem_threads=threads if score else None)
    ledger = base.HostReservationLedger(_BUDGET, scorer_bytes=0)
    token = ledger.reserve(_BUDGET, "CPU batches")
    counts, launches = Counter(), []
    with schedule, flags, ExitStack() as stack:
        _observe(stack, launches, counts)
        if transport == "accounted":
            # Completion runs outside the batch reservation. Keep claims on retained
            # columns live through scoring, including joins and rejected prefixes.
            drive = base.transport_reservation_scope(token)(batching._drive_per_electron_batches)
            stack.enter_context(patch.object(batching, "_drive_per_electron_batches", drive))
        tp = base.case_driver._transport_case(case, True, transport_core="per-electron")
        retained = token.claimed_bytes
        rows = base._fingerprints(tp["segs"])
        if case.get("secondary_threshold_eV"):
            tracks = tp["segs"]["secondary_tracks"]
            rows.update({f"tracks.{k}": v for k, v in base._fingerprints(tracks).items()})
            assert counts["_harvest"] and np.any(tp["segs"]["generation"] > 0)
            energy = secondaries.secondary_energy_balance(tp["segs"])
            assert abs(energy["residual_keV"]) <= 1e-9 * energy["incident_keV"]
        out = base.case_driver._spectrum_case(case, tp, True)
        del tp
    assert not token.claimed_bytes
    token.release()
    ledger.close()
    snapshot = ledger.snapshot()
    assert snapshot.closed and not snapshot.reserved_bytes
    assert bool(launches) == (transport == "accounted")
    if launches:
        assert snapshot.peak_claimed_bytes and counts["_allocate_columns"] == len(launches)
        assert sum(x["rows"] for x in launches if not x["rejected"]) == out["n_segments"]
        if tuning == "replay":
            assert any(row["rejected"] for row in launches)
    assert bool(counts["brem_accumulate"]) == score
    assert bool(counts["_spectrum_tile"] + counts["_spectrum_photon_tiles"]) != score
    assert not out.get("physics_fallbacks")
    return out, dict(
        launches=launches, calls=counts, retained_bytes=retained, ledger=asdict(snapshot), rows=rows
    )


def _store_scope(name):
    # Separate sensitivity test. Empty cache on every run_case entry.
    if name in ("memo", "numba-memo"):
        return patch.object(store, "_read_store", cache(store._read_store))
    return nullcontext()


def _compare(case, arms, repeats, threads):
    first, diagnostics, hashes, errors = {}, {}, {}, {}
    reference = None
    for name, arm in arms.items():
        transport, tuning, score = arm
        with _store_scope(name):
            out, first[name] = base._sample(
                case, tuning, transport, brem_threads=threads if score else None
            )
        if reference is None:
            reference = out
        errors[name] = base._parity(reference, out)
        hashes[name] = base._fingerprints(out)
        with _store_scope(name):
            checked, diagnostics[name] = _diagnostic(case, arm, threads)
        assert diagnostics[name]["rows"] == diagnostics[next(iter(arms))]["rows"], name
        assert base._fingerprints(checked) == hashes[name]
    rng = random.Random(2153)
    warm = {name: [] for name in arms}
    for _ in range(repeats):
        order = list(arms)
        rng.shuffle(order)
        for name in order:
            transport, tuning, score = arms[name]
            with _store_scope(name):
                out, sample = base._sample(
                    case, tuning, transport, brem_threads=threads if score else None
                )
            assert not out.get("physics_fallbacks")
            assert base._fingerprints(out) == hashes[name]
            warm[name].append(sample)
    return dict(
        first=first, warm=warm, profiles=diagnostics, relative_spectrum_l1=errors, hashes=hashes
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "fixture",
        choices=(
            "mixed",
            "wide",
            "layered",
            "exact",
            "cascade",
            "sizing",
            "memo",
            "layered-memo",
            "preset",
        ),
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    assert base.BACKEND.name == "cpu" and base.REAL == np.float64 and not numba.config.DISABLE_JIT
    threads = numba.get_num_threads()
    cpus = sorted(os.sched_getaffinity(0))
    assert threads == len(cpus)
    case = _fixture(args.fixture)
    arms = _PAIRS
    if args.fixture == "sizing":
        arms = _SIZING
    if args.fixture == "preset":
        arms = {"small": _SIZING["small"], "preset": ("accounted", "preset", False)}
    if args.fixture in ("memo", "layered-memo"):
        arms = {
            "numba": _PAIRS["numba"],
            "numba-memo": _PAIRS["numba"],
            "transport": _PAIRS["transport"],
            "memo": _PAIRS["transport"],
        }
    report = _compare(case, arms, args.repeats, threads)
    report.update(
        fixture=args.fixture,
        arms=arms,
        code_sha=os.environ["CODE_SHA"],
        affinity=cpus,
        tables=base.case_tables.case_table_markers(case),
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
