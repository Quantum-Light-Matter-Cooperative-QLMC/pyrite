"""Attribute the copy-compatible electron launch separately from whole-case timing."""

import argparse
import hashlib
import inspect
import json
import os
import random
import resource
import runpy
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter_ns, process_time_ns
from unittest.mock import patch

import numpy as np

from pyrite import Beam, Detector, Numerics, Physics, Scene, api, beams, config, geometry
from pyrite._backend import BACKEND, REAL
from pyrite._native_cpu import load_native_cpu
from pyrite.detectors import EnergyBins
from pyrite.montecarlo.runner import case_driver, case_tables, run_case
from pyrite.montecarlo.transport import PerElectronTransportConfig, _ferrite_electron
from pyrite.montecarlo.transport._host_array_claims import transport_reservation_scope
from pyrite.montecarlo.transport._host_reservations import HostReservation, HostReservationLedger

_ROOT = Path(case_driver.__file__).resolve().parents[4]
_TUNING = {"small": (512, 4), "large": (512, 64), "replay": (1, 4)}
_NATIVE_MEASURES = (
    "entrance_ns",
    "table_snapshot_ns",
    "row_reserve_ns",
    "flight_ns",
    "column_conversion_ns",
    "entrance_bytes",
    "row_capacity_bytes",
    "outcome_capacity_bytes",
)


def _case(name, *, bins=24, secondaries=False):
    if name == "layered":
        audit = runpy.run_path(str(_ROOT / "checks/native_cpu_audit.py"))
        run, _ = audit["case_workload"]("layered")
        return inspect.getclosurevars(run).nonlocals["case"]
    scene = Scene(
        Beam(energy_keV=300, transverse=beams.PointSpot(), longitudinal=beams.PointBunch()),
        geometry.Slab("silicon", thickness_ang=2e6, tilt_deg=5, width=None, height=None),
        Detector(),
        physics=Physics(
            transport_mode="mixed" if name == "mixed" else "single-scattering",
            bremsstrahlung_model="bremslib",
            radiative_model="bremslib-soft-hard",
            radiative_cutoff_eV=1000,
            secondary_threshold_eV=1000 if secondaries else None,
            cxr_source="none",
        ),
    )
    return api.build_case(
        scene,
        Numerics(
            transport=config.TransportNumerics(energy_model="midpoint"),
            sampling=config.FixedSampling(8, 8) if secondaries else config.FixedSampling(64, 64),
            seed=1469,
            radiation=config.RadiationNumerics(
                energy_bins=EnergyBins(
                    cxr=np.linspace(1000, 20000, 16), brem=np.geomspace(2000, 280000, bins)
                )
            ),
        ),
    )


def _settings(tuning, arm, *, brem_threads=None):
    capacity, width = {**_TUNING, "probe": (512, None), "preset": (4096, 4)}[tuning]
    settings = PerElectronTransportConfig(
        seg_capacity=capacity,
        max_batch=width,
        probe_electrons=4 if tuning == "probe" else 0,
        schedule="full-history",
    )
    native_flags = {key: "0" for key in os.environ if key.startswith("PYRITE_FERRITE_")}
    if brem_threads is not None:
        native_flags["PYRITE_FERRITE_BREM"] = "1"
        native_flags["PYRITE_FERRITE_BREM_THREADS"] = str(brem_threads)
    native_flags["PYRITE_FERRITE_TRANSPORT"] = str(int(arm != "numba"))
    native_flags["PYRITE_FERRITE_TRANSPORT_OWNED"] = {"owned": "1", "accounted": "accounted"}.get(
        arm, "0"
    )
    return (
        patch.object(
            case_driver, "tuned_transport_kwargs", lambda: {"per_electron_config": settings}
        ),
        patch.dict(os.environ, native_flags),
    )


def _sample(case, tuning, arm, *, brem_threads=None):
    schedule, flags = _settings(tuning, arm, brem_threads=brem_threads)
    with schedule, flags:
        wall, cpu = perf_counter_ns(), process_time_ns()
        out = run_case(case, transport_core="per-electron", record_timing=True)
        metrics = {
            "wall_ns": perf_counter_ns() - wall,
            "cpu_ns": process_time_ns() - cpu,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "phases_s": {key: value for key, value in out.items() if key.startswith("_t_")},
            "rows": out["n_segments"],
        }
    return out, metrics


def _ndarray_bytes(items):
    return sum(
        item.nbytes
        if isinstance(item, np.ndarray)
        else _ndarray_bytes(item)
        if isinstance(item, (list, tuple))
        else 0
        for item in items
    )


def _instrument(scope, records):
    native = load_native_cpu(force=True)
    native_batch = native.transport_electron_batch
    make_core = _ferrite_electron._make_core
    copy_back = _ferrite_electron._apply
    temporary = HostReservation.temporary
    current = None

    def timed_descriptors(fn):
        def measured(*args, **kwargs):
            start = perf_counter_ns()
            value = fn(*args, **kwargs)
            current["descriptor_ns"] += perf_counter_ns() - start
            return value

        return measured

    def native_launch(
        specs, limits, inputs, layers, interfaces, footprint, mu, rad, bound, **elastic
    ):
        profile = []
        outputs = native_batch(
            specs,
            limits,
            inputs,
            layers,
            interfaces,
            footprint,
            mu,
            rad,
            bound,
            profile=profile,
            **elastic,
        )
        rows, state = outputs
        start, histories, capacity = specs
        current.update(zip(_NATIVE_MEASURES, profile[0], strict=True))
        current.update(
            start=start,
            histories=histories,
            capacity=capacity,
            rows=int(rows[0].size),
            overflow_histories=int(np.count_nonzero(state[0] > capacity)),
            table_array_bytes=_ndarray_bytes((layers, mu, rad, *elastic.values())),
            column_bytes=_ndarray_bytes(outputs),
        )
        return outputs

    def scatter(rows, state, destination, states, status, straggling, indices):
        start = perf_counter_ns()
        copy_back(rows, state, destination, states, status, straggling, indices)
        current["scatter_ns"] = perf_counter_ns() - start
        current["scatter_payload_bytes"] = sum(
            col.nbytes for col, sink in zip(rows[1:], destination, strict=True) if sink.size
        ) + _ndarray_bytes(state if straggling[0] else state[:-1])

    @contextmanager
    def reserve(token, size, phase):
        with ExitStack() as claim:
            start = perf_counter_ns()
            claim.enter_context(temporary(token, size, phase))
            current["claim_ns"] = perf_counter_ns() - start
            current["claim_bytes"] = size
            try:
                yield
            finally:
                start = perf_counter_ns()
        current["release_ns"] = perf_counter_ns() - start

    def bind(_native, split=None):
        launch = make_core(native_launch, split=split)

        def measured(*args, **kwargs):
            nonlocal current
            current = {"descriptor_ns": 0}
            records.append(current)
            launch(*args, **kwargs)

        return measured

    scope.enter_context(patch.object(_ferrite_electron, "_make_core", bind))
    scope.enter_context(patch.object(_ferrite_electron, "_apply", scatter))
    scope.enter_context(patch.object(HostReservation, "temporary", reserve))
    for name in ("_layers", "_mixed_layers", "_bounds", "_copy_launch_bytes"):
        original = getattr(_ferrite_electron, name)
        scope.enter_context(patch.object(_ferrite_electron, name, timed_descriptors(original)))


def _attribute(case, tuning):
    # Exercise the real compatibility-launch claim only. The surrounding CPU case
    # is not a joined worker and does not own the full pipeline reservation policy.
    ledger = HostReservationLedger(768 * 1024**2, scorer_bytes=0)
    token = ledger.reserve(768 * 1024**2, "qualification transport")
    records = []
    bind = _ferrite_electron._make_core
    try:
        with ExitStack() as scope:
            _instrument(scope, records)
            instrumented = _ferrite_electron._make_core

            def bind_reserved(native, split=None):
                launch = instrumented(native, split=split)

                def measured(*args, **kwargs):
                    with transport_reservation_scope(token):
                        launch(*args, **kwargs)

                return measured

            scope.enter_context(patch.object(_ferrite_electron, "_make_core", bind_reserved))
            out, metrics = _sample(case, tuning, "ferrite")
            assert records, "Ferrite compatibility transport did not dispatch"
            assert token.claimed_bytes == 0
            return out, metrics, records
    finally:
        assert _ferrite_electron._make_core is bind
        token.release()
        ledger.close()


def _fingerprints(out):
    return {
        key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
        for key, value in out.items()
        if isinstance(value, np.ndarray)
    }


def _parity(expected, actual):
    assert expected["n_segments"] == actual["n_segments"]
    expected_hashes, actual_hashes = _fingerprints(expected), _fingerprints(actual)
    assert expected_hashes.keys() == actual_hashes.keys()
    errors = {}
    for key, digest in expected_hashes.items():
        if digest == actual_hashes[key]:
            continue
        reference, candidate = expected[key], actual[key]
        assert reference.shape == candidate.shape and reference.dtype == candidate.dtype, key
        if key.startswith("E_grid") or not np.issubdtype(reference.dtype, np.floating):
            np.testing.assert_array_equal(reference, candidate, err_msg=key)
        np.testing.assert_array_equal(reference == 0, candidate == 0, err_msg=key)
        magnitude = np.abs(reference).sum()
        delta = np.abs(candidate - reference)
        assert delta.sum() <= 1e-10 * magnitude, key
        errors[key] = float(delta.sum() / magnitude)
    return errors


def _first_sample(case, tuning, arm):
    """Check dispatch during warm-up, leaving timed calls uninstrumented."""
    if case.to_dict()["transport_mode"] != "mixed":
        return _sample(case, tuning, arm)
    native = load_native_cpu(force=True)
    batch = native.transport_electron_batch
    dispatched = False

    def checked_batch(*args, **kwargs):
        nonlocal dispatched
        assert kwargs.get("mixed_elastic") is not None
        dispatched = True
        return batch(*args, **kwargs)

    with patch.object(native, "transport_electron_batch", checked_batch):
        sample = _sample(case, tuning, arm)
    assert dispatched == (arm != "numba"), arm
    return sample


def measure(case, tuning, repeats, arms):
    starts = {}
    reference = {}
    for name in arms:
        reference[name], starts[name] = _first_sample(case, tuning, name)
    errors = _parity(reference["numba"], reference["ferrite"]) if "numba" in arms else {}
    hashes = {name: _fingerprints(out) for name, out in reference.items()}
    for candidate in ("owned", "accounted"):
        if candidate in arms and "ferrite" in arms:
            assert reference[candidate]["n_segments"] == reference["ferrite"]["n_segments"]
            assert hashes[candidate] == hashes["ferrite"]
    rng = random.Random(1858)
    warm = {name: [] for name in starts}
    for _ in range(repeats):
        order = list(arms)
        rng.shuffle(order)
        for name in order:
            result, metrics = _sample(case, tuning, name)
            assert _fingerprints(result) == hashes[name], name
            warm[name].append(metrics)
    return {"first": starts, "warm": warm, "relative_spectrum_l1": errors, "fingerprints": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("silicon", "layered", "mixed"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--mode", choices=("whole", "attribution", "owned", "accounted"), default="whole"
    )
    parser.add_argument("--tuning", action="append", choices=_TUNING)
    parser.add_argument("--isolated-arm", choices=("ferrite", "owned"))
    args = parser.parse_args()
    if args.isolated_arm is not None and args.mode != "owned":
        parser.error("--isolated-arm requires --mode owned")
    arms = ("numba", "ferrite")
    if args.mode == "owned":
        arms = (args.isolated_arm,) if args.isolated_arm else (*arms, "owned")
    if args.mode == "accounted":
        arms = (*arms, "accounted")
    assert BACKEND.name == "cpu" and REAL == np.float64, (BACKEND.name, REAL)
    case = _case(args.case)
    report = {
        "case": case.to_dict(),
        "tables": case_tables.case_table_markers(case),
        "code_sha": os.environ.get("CODE_SHA"),
        "platform": tuple(os.uname()),
        "affinity": sorted(os.sched_getaffinity(0)),
        "runs": {},
    }
    tunings = args.tuning or tuple(_TUNING)
    for tuning in tunings:
        if args.mode != "attribution":
            run = measure(case, tuning, args.repeats, arms)
            if report["runs"]:
                assert run["fingerprints"] == report["runs"][tunings[0]]["fingerprints"], tuning
        else:
            _first_sample(case, tuning, "ferrite")
            out, sample, records = _attribute(case, tuning)
            if tuning == "replay":
                assert any(row["overflow_histories"] for row in records), tuning
            run = {"sample": sample, "launches": records, "fingerprints": _fingerprints(out)}
        report["runs"][tuning] = run
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, default=str) + "\n")
        tmp.replace(args.output)


if __name__ == "__main__":
    main()
