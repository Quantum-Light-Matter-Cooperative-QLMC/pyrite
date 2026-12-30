"""Generate one device's #1939 engineering archive on a pinned remote GPU.

First train the choice of layout on the seed-11 archive. Then time fresh,
complete requests through the production run_case entry. Observe the existing
split between transport and final scoring so every arm gets the same unpruned
adaptive monitor. P has no access to either control or to their timings.

Validation: absorption-pruning-escape-bound
"""

import argparse
import json
import os
import pickle
import sys
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import perf_counter
from unittest.mock import patch

import numpy as np

from checks import absorption_pruning_adaptive_1939 as study
from checks.absorption_pruning_certificate_1939 import _input_identity
from pyrite._absorption_pruning import AbsorptionPruning
from pyrite._backend import BACKEND, REAL, xp
from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.campaign.profiles import case_content_key
from pyrite.montecarlo import runner
from pyrite.montecarlo.runner import block_transport, case_driver, independent
from pyrite.montecarlo.runner.adaptive import STREAMED_ROUTE_KEY
from pyrite.montecarlo.runner.case_tables import case_table_markers
from pyrite.montecarlo.spectrum._brem_absorption_certificate import (
    CertificateRefused,
    brem_certificate_scope,
)
from pyrite.montecarlo.spectrum._brem_block_setup import brem_setup_override
from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe
from scripts.reliable_precision.fixtures import tungsten_slab
from scripts.reliable_precision.spectral_readback import read_fields
from scripts.reliable_precision.worker import source


def sync():
    xp.cuda.runtime.deviceSynchronize()


def dump(row):
    return json.dumps(row, allow_nan=False, default=lambda x: x.item())


def frozen_transport(path):
    # This file was produced by our seed-11 factorial. Reject other pickles.
    if file_sha256(path) != study.FROZEN:
        raise ValueError("unknown transport archive")
    with path.open("rb") as handle:
        key, case, transport = pickle.load(handle)
    if key != ("w-1mev", "large", False) or transport["Ne_brem"] != 128:
        raise ValueError("wrong calibration input")
    return case, transport


def pruned(score, case, transport, row):
    """Collect and validate the conditional interval before releasing P."""
    reuse, ends = study.VARIANTS[row["variant"]]
    pruning = AbsorptionPruning(threshold=1e-9)
    pruning.validate_case(case)
    with (
        brem_setup_override(reuse_certificate=reuse, photon_stops=ends) as setup,
        brem_certificate_scope(coarsen=(8, 8)) as collector,
        fp64_fused_observe() as dispatch,
    ):
        try:
            output = score({**case, "absorption_pruning": pruning.to_dict()}, transport)
            row["pruning"] = output["absorption_pruning"]
            row["n_segments"] = output["n_segments"]
            bound = collector.spectrum(
                output["E_grid_brem"], partition_stops=ends or study.STANDARD
            )
        finally:
            row.update(setup=asdict(setup), certificate=collector.stats, dispatch=dispatch)
    try:
        study.certified_interval(output["brem_wide"], bound, row)
    except ValueError as error:
        raise CertificateRefused(str(error)) from error
    return {**output, "brem_omission_bound": bound}


def final_score(score, case, transport, row):
    """Same-prefix full retry only for a refused certificate, charging both scores."""
    variant = row["variant"]
    mode = "auto" if variant == "A" else "fp64"
    with patch.dict(os.environ, PYRITE_BREM_FP64_FUSED=mode):
        if variant in study.VARIANTS:
            try:
                return pruned(score, case, transport, row)
            except CertificateRefused as error:
                row["fallback"] = str(error)
        started = perf_counter()
        with fp64_fused_observe() as dispatch:
            output = score(case, transport)
        row["fallback_dispatch" if "fallback" in row else "dispatch"] = dispatch
        if "fallback" in row:
            sync()
            row["fallback_seconds"] = perf_counter() - started
        return output


def write_output(path, output, row):
    values = {k: np.asarray(output[k]) for k in study.OUTPUT}
    if "brem_omission_bound" in output:
        values["brem_omission_bound"] = output["brem_omission_bound"]
    np.savez(path, **values)
    row["sha256"] = file_sha256(path)
    row["bands"] = study.check_output(read_fields(path, row["sha256"])).tolist()


def footprint(row):
    free, total = xp.cuda.runtime.memGetInfo()
    row.update(
        max_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
        device_used_bytes=total - free,
        pool_bytes=xp.get_default_memory_pool().total_bytes(),
    )


@contextmanager
def attempt(folder, row, arm):
    """Leave partial work visible even if the scheduler stops the process."""
    event = dict(order=row["order"], offset=row["offset"], arm=arm)
    path = folder / "attempts.jsonl"
    with path.open("a") as stream:
        stream.write(dump(dict(**event, status="started")) + "\n")
    start = perf_counter()
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            yield
            row[arm]["warnings"] = [str(w.message) for w in captured]
    except Exception as error:
        with path.open("a") as stream:
            stream.write(
                dump(
                    dict(
                        **event,
                        status="failed",
                        elapsed=perf_counter() - start,
                        error=f"{type(error).__name__}: {error}",
                    )
                )
                + "\n"
            )
        raise
    with path.open("a") as stream:
        stream.write(dump(dict(**event, status="completed", seconds=row[arm]["seconds"])) + "\n")


def calibration(root, path):
    case, tp = frozen_transport(path)
    tables = case_table_markers(case)
    if canonical_json_digest(tables) != study.TABLES:
        raise ValueError("frozen table identity changed")
    pins = dict(
        revision=os.environ["CODE_SHA"],
        backend=BACKEND.name,
        device=xp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        cupy=xp.__version__,
        numpy=np.__version__,
        lock=file_sha256("pixi.lock"),
        frozen=study.FROZEN,
        tables=tables,
        inputs=_input_identity(tp),
    )
    (root / "pins.json").write_text(dump(pins))
    folder = root / "layout"
    folder.mkdir()
    for i, order in enumerate(("AFPCLB", *study.LAYOUT_ORDERS)):
        row = dict(order=order, offset=i)
        for k in order:
            data = row[k] = dict(variant=k)
            with attempt(folder, row, k):
                sync()
                start = perf_counter()
                output = final_score(runner._spectrum_case, case, tp, data)
                sync()
                data["seconds"] = perf_counter() - start
                write_output(folder / f"{i}-{k}.npz", output, data)
                footprint(data)
        append_round(folder, row)
    if _input_identity(tp) != pins["inputs"]:
        raise ValueError("calibration inputs changed")
    report = study.audit_calibration(folder, study.read_rows(folder))
    (folder / "summary.json").write_text(dump(report))
    return report["selected"]


def request(
    folder,
    window,
    offset,
    arm,
    variant,
    tables,
    *,
    math_mode="reproducible",
    keep_segments_on_device=False,
):
    """Charge recurring lowering, transport, monitor, score, fallback and checked output."""
    row = dict(variant=variant if arm == "P" else arm, transport_ranges=[], primary_scores=[])
    scorer = case_driver._spectrum_with_recovery
    retry = block_transport.retry_step_budget
    retain = block_transport._retained_device_prefix
    factory = independent.case_measure
    held = []

    def simulate(function, *args, **kwargs):
        # Early stops can re-transport the retained prefix within the last
        # chunk. That work does not set the energy-range replay flag.
        def traced(*args, **options):
            row["transport_ranges"].append([options["start"], options["stop"]])
            return function(*args, **options)

        return retry(traced, *args, **kwargs)

    def retained_prefix(block, count, deferred, consume):
        kept = retain(block, count, deferred, consume)
        if kept is not None:
            if "prefix_reuse" in row:
                raise ValueError("expected at most one retained prefix")
            row["prefix_reuse"] = dict(
                primaries=int(block["Ne"]),
                segments=block["electron_id"].size,
                kept_primaries=int(kept["Ne"]),
                kept_segments=kept["electron_id"].size,
            )
        return kept

    def observe(*args, **kwargs):
        measure = factory(*args, **kwargs)

        def record(start, stop, block):
            values = measure(start, stop, block)
            row["primary_scores"].extend(values["brem"].tolist())
            return values

        return record

    def score(case, tp, record_timing):
        if held or record_timing or "adaptive_sampling" not in tp or "segs" not in tp:
            if (route := tp.get(STREAMED_ROUTE_KEY)) is not None:
                raise ValueError(
                    f"retained benchmark cannot score streamed transport "
                    f"({route.resource} needs {route.required} bytes, {route.available} available, "
                    f"{route.block_electrons} primaries per streamed block)"
                ) from route
            raise ValueError("expected one retained adaptive transport")
        if not (
            tp["Ne_lines"]
            == tp["Ne_brem"]
            == tp["segs"]["Ne"]
            == tp["adaptive_sampling"]["realized_electrons"]
        ):
            raise ValueError("adaptive normalization differs from realized primaries")
        held.append(tp)
        sync()
        start_score = perf_counter()
        row["transport_seconds"] = start_score - start_transport
        result = final_score(scorer, case, tp, row)
        sync()
        row["final_seconds"] = perf_counter() - start_score
        return result

    sync()
    started = perf_counter()
    settings = study.policy(window)
    case = tungsten_slab(
        settings.max_histories, energy_keV=1000.0, thickness_ang=1e7, math_mode=math_mode
    )
    stream, seed, extra, weight = source(case, dict(method="iid", seed=study.SEED), offset)
    if extra or weight != 1.0:
        raise ValueError("expected ordinary IID histories")
    case.update(seed=seed, adaptive_precision=settings.to_dict())
    if case_table_markers(case) != tables:
        raise ValueError("adaptive table identity changed")
    row.update(stream=stream, weight=weight, case=case_content_key(case, xsgen_tables=tables))
    start_transport = perf_counter()
    with (
        patch.object(case_driver, "_spectrum_with_recovery", score),
        patch.object(block_transport, "retry_step_budget", simulate),
        patch.object(block_transport, "_retained_device_prefix", retained_prefix),
        patch.object(independent, "case_measure", observe),
        fp64_fused_observe() as monitor,
    ):
        output = runner.run_case(
            case, transport_core="cuda", keep_segments_on_device=keep_segments_on_device
        )
    row.update(
        sampling=output["adaptive_sampling"],
        monitor=monitor,
        recovery={k: v for k, v in output.items() if k.startswith("_")},
        eta=output["eta"],
        hit_frac=output["hit_frac"],
        n_segments=output["n_segments"],
    )
    filename = f"{offset}-{arm}"
    write_output(folder / f"{filename}.npz", output, row)
    # Include the sampling results and actual scoring route in the checked write.
    metadata = folder / f"{filename}.json"
    metadata.write_text(dump(row))
    digest = file_sha256(metadata)
    if json.loads(metadata.read_text()) != json.loads(dump(row)):
        raise ValueError("request readback mismatch")
    sync()
    row["seconds"] = perf_counter() - started
    row["metadata_sha256"] = digest
    # Bulk row hashes verify pairing only. They are not part of the estimator.
    if keep_segments_on_device and not BACKEND.is_array(held[0]["segs"]["L_ang"]):
        raise ValueError("expected retained segments on the device")
    row["inputs"] = canonical_json_digest(_input_identity(held[0]))
    footprint(row)
    return row


def append_round(folder, row):
    with (folder / "rounds.jsonl").open("a") as handle:
        handle.write(dump(row) + "\n")
    print(
        folder.name,
        row.get("offset", ""),
        row["order"],
        {k: round(row[k]["seconds"], 3) for k in row["order"]},
        flush=True,
    )


def preload_transport(root):
    """Pay for the GPU launcher import before any request owns transport arrays.

    Import frames inside the first observed launch kept full, trimmed and
    joined rows live across requests in job 28092. That changes the headroom
    used to choose electron blocks. Keep this out of request() itself.
    """
    name = "pyrite.montecarlo.transport._jit_launch"
    pool = xp.get_default_memory_pool()
    before = pool.used_bytes()
    present = name in sys.modules
    start = perf_counter()
    launcher = import_module(name)
    sync()
    elapsed = perf_counter() - start
    receipt = dict(
        module=name,
        present=present,
        seconds=elapsed,
        source=file_sha256(launcher.__file__),
        before=before,
        after=pool.used_bytes(),
    )
    (root / "import.json").write_text(dump(receipt))


def run(root, path):
    if (
        BACKEND.name not in ("cuda", "rocm")
        or np.dtype(REAL) != np.float64
        or os.environ.get("PYRITE_BREM_FP64_FUSED") != "auto"
    ):
        raise ValueError("requires pinned FP64 CuPy production auto")
    preload_transport(root)
    chosen = calibration(root, path)
    tables = json.loads((root / "pins.json").read_text())["tables"]
    print("frozen choice", chosen, flush=True)
    for window, first in study.START.items():
        folder = root / window
        folder.mkdir()
        for offset, order in enumerate(("AFP", *study.ORDERS), start=first):
            row = dict(offset=offset, order=order)
            for k in order:
                with attempt(folder, row, k):
                    row[k] = request(folder, window, offset, k, chosen, tables)
            append_round(folder, row)
            if offset == first:
                study.audit_pair(folder, study.read_rows(folder)[0], window, offset, chosen)
    (root / "summary.json").write_text(dump(study.replay(root)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("frozen", type=Path)
    args = parser.parse_args()
    run(args.archive, args.frozen)
