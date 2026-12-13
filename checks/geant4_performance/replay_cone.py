"""Audit/replay cone quadrature on identical captured incident primaries.

Never launches transport. Actual replay is explicit compute; --audit-only checks
retention without importing the scorer, loading tables or accessing a GPU.
No timing ratio, confidence gate or numerical qualification is produced.
"""

import argparse
import json
import resource
import runpy
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

from pyrite._progress import PhaseProgress, progress_heartbeat
from pyrite._util.hashing import file_sha256
from pyrite.perf._track_capture import load_index, read_shard, source_fingerprint

HERE = Path(__file__).resolve().parent


def rules():
    """One-factor detector ladders, the point candidates and the integrated corner."""
    values = {(a, 32) for a in (4, 8, 16, 32)} | {(32, e) for e in (4, 8, 16, 32)}
    values.add((4, 4))
    return [
        dict(id=f"integrated-a{a}-e{e}", mode="fixed", order=a, energy_order=e)
        for a, e in sorted(values)
    ] + [dict(id=f"point-e{e}", mode="point", order=8, energy_order=e) for e in (8, 32)]


def contrasts():
    result = []
    for control in ("angular", "energy"):
        for label, left, right in (("nominal-L3", 4, 32), ("L1-L2", 8, 16), ("L2-L3", 16, 32)):
            names = [
                f"integrated-a{q}-e32" if control == "angular" else f"integrated-a32-e{q}"
                for q in (left, right)
            ]
            result.append(dict(id=f"{control}-{label}", left=names[0], right=names[1]))
    result.extend(
        dict(id=f"point-e{q}-minus-integrated-L3", left=f"point-e{q}", right="integrated-a32-e32")
        for q in (8, 32)
    )
    result.append(dict(id="detector-corner", left="integrated-a4-e4", right="integrated-a32-e32"))
    return result


def audit(root, max_bytes):
    index = load_index(root, max_bytes)
    for shard in index["shards"]:
        read_shard(root, shard)
    return index


def replay(root, index, tables, scorer, chunk, max_score_bytes):
    """Retain per-primary scores/differences; never infer zero-variance convergence."""
    n = index["histories"]
    planned = rules()
    slots = len(planned) + len(contrasts()) + 1
    if chunk <= 0 or n * 8 * slots > max_score_bytes:
        raise ValueError("replay score storage exceeds byte ceiling, or invalid scoring chunk")
    metadata = index["metadata"]
    context = metadata["context"] | dict(brem=tables, chunk=chunk, orders=[])
    values = {rule["id"]: np.empty(n, dtype=np.float64) for rule in planned}
    for shard in index["shards"]:
        segments, ids = read_shard(root, shard)
        for rule in planned:
            scores = scorer(segments, shard["count"], metadata["cone"], context | rule)
            score = np.asarray(scores["cone_source_photons_ge10kev"])
            if score.shape != (ids.size,) or not np.all(np.isfinite(score)) or np.any(score < 0):
                raise ValueError("replay scorer lost incident primaries or produced invalid scores")
            values[rule["id"]][ids] = score
    differences = {
        f"difference-{contrast['id']}": values[contrast["left"]] - values[contrast["right"]]
        for contrast in contrasts()
    }
    return dict(primary_ids=np.arange(n, dtype=np.int64), **values, **differences)


def spectral_replay(root, index, tables, settings, max_score_bytes, timing=None, report=None):
    """Replay B or explicit forward bins, retaining per-primary count and energy arrays."""
    from pyrite.perf.detector_scoring import replay_cone_spectrum, spectral_bin_edges

    if settings.get("workload") == "B":
        from pyrite.perf._source_4pi import replay_source_capture

        return replay_source_capture(
            root, index, tables, settings, max_score_bytes, timing=timing, report=report
        )
    edges = spectral_bin_edges(settings["bin_edges_eV"])
    n = index["histories"]
    bins = edges.size - 1
    max_shard = max(shard["count"] for shard in index["shards"])
    stages = {"C": ("source",), "D": ("escape",), "CD": ("source", "escape")}[
        settings.get("workload", "CD")
    ]
    if 8 * (n + 2 * len(stages) * bins * (n + max_shard)) > max_score_bytes:
        raise ValueError("spectral replay score storage exceeds byte ceiling")
    metadata = index["metadata"]
    if metadata["transport_arguments"]["beam_dir"] != [0.0, 0.0, 1.0]:
        raise ValueError("forward spectral replay requires the incident beam along +z")
    context = metadata["context"]
    values = {
        f"{stage}_{field}": np.empty((n, bins), dtype=np.float64)
        for stage in stages
        for field in ("photons", "energy_eV")
    }
    progress = (
        PhaseProgress("scoring replay", report, unit="histories", total=n)
        if report is not None
        else None
    )
    if progress is not None:
        progress.update(0)
    heartbeat = (
        progress_heartbeat(progress.poll, progress.interval)
        if progress is not None
        else nullcontext()
    )
    with heartbeat:
        for shard in index["shards"]:
            started = time.perf_counter()
            segments, _ = read_shard(root, shard)
            loaded = time.perf_counter()
            scores = replay_cone_spectrum(
                segments,
                composition=context["composition"],
                energy_keV=context["energy_keV"],
                bremslib_tables=tables,
                **settings,
            )
            if timing is not None:
                timing["shard_read_s"] += loaded - started
                timing["score_s"] += time.perf_counter() - loaded
            reduced = time.perf_counter() if timing is not None else 0.0
            first = shard["offset"]
            for name, array in scores.items():
                if not np.all(np.isfinite(array)) or np.any(array < 0):
                    raise ValueError("spectral replay produced nonfinite or negative scores")
                values[name][first : first + shard["count"]] = array
            del scores  # Retain only the request outputs while loading the next shard.
            if timing is not None:
                timing["reduction_s"] += time.perf_counter() - reduced
            done = first + shard["count"]
            if progress is not None and done < n:
                progress.update(done)
    if progress is not None:
        progress.update(n, final=True)
    return dict(primary_ids=np.arange(n, dtype=np.int64), **values)


def _score_difference(archived, actual):
    if archived.dtype != actual.dtype or archived.shape != actual.shape:
        return f"expected {archived.dtype} {archived.shape}, got {actual.dtype} {actual.shape}"
    changed = support = 0
    max_abs = 0.0
    # Bound temporary storage even for large primary-by-bin archives.
    for start in range(0, actual.size, 65536):
        block = slice(start, start + 65536)
        left, right = archived.flat[block], actual.flat[block]
        changed += np.count_nonzero(left != right)
        support += np.count_nonzero((left == 0) != (right == 0))
        max_abs = max(max_abs, np.abs(left - right).max())
    return f"changed={changed}, support_changes={support}, max_abs={max_abs:.9g}"


def _check_reference_scores(reference_scores, arrays):
    differences = []
    with np.load(reference_scores, allow_pickle=False) as reference:
        if set(reference.files) != set(arrays):
            raise ValueError("archived spectral score fields differ from the replay")
        for name, array in arrays.items():
            archived = reference[name]
            if archived.dtype != array.dtype or not np.array_equal(archived, array):
                differences.append(f"{name}: {_score_difference(archived, array)}")
            del archived
    if differences:
        raise ValueError("archived spectral scores differ for " + "; ".join(differences))


def _reference_scores(path, result, settings):
    reference = json.loads(path.read_text())
    if (
        reference.get("schema") != "pyrite.geant4-performance.spectral-replay.v1"
        or reference.get("spectral_rule") != settings
        or reference.get("capture_sha256") != result["capture_sha256"]
        or reference.get("capture_manifest_sha256") != result["capture_manifest_sha256"]
    ):
        raise ValueError("archived spectral reference differs in capture or replay rule")
    scores = path.with_suffix(".npz")
    if file_sha256(scores) != reference.get("raw_scores_sha256"):
        raise ValueError("archived spectral score checksum mismatch")
    return scores


def _measure_spectral_replay(
    root, index, tables, settings, max_score_bytes, warm_repeats, report, reference_scores=None
):
    args = root, index, tables, settings, max_score_bytes

    def measure():
        phase = dict(shard_read_s=0.0, score_s=0.0, reduction_s=0.0)
        start = time.perf_counter()
        arrays = spectral_replay(*args, timing=phase, report=report)
        elapsed = dict(request_s=time.perf_counter() - start, **phase)
        if reference_scores is not None:
            _check_reference_scores(reference_scores, arrays)
        return arrays, elapsed

    arrays, first = measure()
    warm = []
    for _ in range(warm_repeats):
        del arrays
        arrays, elapsed = measure()
        warm.append(elapsed)
    return arrays, first, warm


def _source_4pi_settings(parser, args):
    from pyrite.montecarlo.spectrum._brem_source_4pi import ESTIMATOR
    from pyrite.perf.detector_scoring import spectral_bin_edges

    if args.audit_only or args.bin_edges is None:
        parser.error("--source-4pi needs --bin-edges and an actual replay")
    if (
        any(
            value is not None
            for value in (
                args.half_angle_deg,
                args.angular_order,
                args.source_angular_frame,
                args.escape_angle_tile,
                args.escape_angular_frame,
                args.escape_route,
                args.survival_order,
                args.photon_endpoint,
                args.workload,
            )
        )
        or args.photon_tile != 128
    ):
        parser.error(
            "--source-4pi does not use angular, escape, endpoint, workload or tile options"
        )
    order = 8 if args.energy_order is None else args.energy_order
    if min(order, args.chunk) < 1:
        parser.error("source B requires positive energy order and row chunk")
    edges = spectral_bin_edges(json.loads(args.bin_edges.read_text()))
    return dict(
        workload="B",
        estimator=ESTIMATOR,
        bin_edges_eV=edges.tolist(),
        energy_order=order,
        chunk=args.chunk,
        score_floor_eV=args.score_floor_ev,
    )


def spectral_settings(parser, args):
    if args.source_4pi:
        return _source_4pi_settings(parser, args)
    options = (args.bin_edges, args.half_angle_deg, args.angular_order, args.energy_order)
    if all(
        option is None
        for option in (
            *options,
            args.source_angular_frame,
            args.escape_angle_tile,
            args.escape_angular_frame,
            args.escape_route,
            args.survival_order,
            args.photon_endpoint,
            args.score_floor_ev,
            args.workload,
        )
    ):
        return None
    if args.audit_only or any(option is None for option in options):
        parser.error("spectral replay requires all four bin edge, angle and order options")
    if (
        not 0 < args.half_angle_deg <= 90
        or min(args.angular_order, args.energy_order, args.photon_tile, args.chunk) < 1
    ):
        parser.error("spectral replay requires a forward cone and positive orders and tile sizes")
    if args.survival_order is not None and (
        args.survival_order < 1 or args.escape_angular_frame != "electron-relative"
    ):
        parser.error("--survival-order needs a positive value and an electron-relative D frame")
    from pyrite.perf.detector_scoring import (
        effective_photon_endpoint,
        spectral_bin_edges,
        validate_escape_route,
    )

    if args.escape_route is not None:
        try:
            validate_escape_route(
                args.escape_route,
                args.workload or "CD",
                args.escape_angular_frame or "lab",
            )
        except ValueError as error:
            parser.error(f"--escape-route: {error}")

    try:
        endpoint = effective_photon_endpoint(
            args.photon_endpoint,
            args.workload or "CD",
            args.source_angular_frame or "lab",
            args.escape_angular_frame or "lab",
        )
    except ValueError as error:
        parser.error(f"--photon-endpoint: {error}")

    edges = spectral_bin_edges(json.loads(args.bin_edges.read_text()))
    settings = dict(
        bin_edges_eV=edges.tolist(),
        center_deg=0.0,
        half_angle_deg=args.half_angle_deg,
        angular_order=args.angular_order,
        energy_order=args.energy_order,
        photon_tile=args.photon_tile,
        chunk=args.chunk,
        source_angular_frame=args.source_angular_frame or "lab",
        escape_angle_tile=args.escape_angle_tile,
        escape_angular_frame=args.escape_angular_frame or "lab",
        survival_order=args.survival_order,
        photon_endpoint=endpoint,
        score_floor_eV=args.score_floor_ev,
    )
    if args.workload is not None:
        settings["workload"] = args.workload
    if args.escape_route is not None:
        settings["escape_route"] = args.escape_route
    return settings


def _log_progress(message):
    print(message, file=sys.stderr, flush=True)


@contextmanager
def _reported_phase(label, enabled):
    if not enabled:
        yield
        return
    progress = PhaseProgress(label, _log_progress)
    progress.update()
    with progress_heartbeat(progress.poll, progress.interval):
        yield
    progress.update(final=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output JSON; replay also writes an adjacent score NPZ",
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument(
        "--held-track-reference",
        type=Path,
        help="allow a new scorer revision only with exact parity to this archived spectral JSON/NPZ",
    )
    parser.add_argument(
        "--no-progress", action="store_true", help="suppress replay progress on stderr"
    )
    parser.add_argument("--max-capture-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--max-score-bytes", type=int, default=512 * 1024**2)
    parser.add_argument("--chunk", type=int, default=20000)
    parser.add_argument("--bin-edges", type=Path, help="spectral replay, JSON array in eV")
    parser.add_argument(
        "--source-4pi", action="store_true", help="continuous B source: SDCS, no cone or escape"
    )
    parser.add_argument("--half-angle-deg", type=float, help="forward spectral cone half-angle")
    parser.add_argument("--angular-order", type=int, help="Gauss nodes in cos(theta)")
    parser.add_argument("--energy-order", type=int, help="Gauss nodes per energy panel")
    parser.add_argument("--photon-tile", type=int, default=128, help="energy nodes per scorer call")
    parser.add_argument(
        "--source-angular-frame",
        choices=["lab", "electron-relative"],
        help="source C angular rule for spectral replay (default: lab)",
    )
    parser.add_argument(
        "--escape-angle-tile", type=int, help="rays per bounded D packet for spectral replay"
    )
    parser.add_argument(
        "--escape-angular-frame",
        choices=["lab", "electron-relative"],
        help="escape D angular rule: lab rays or electron-relative rings (default: lab)",
    )
    parser.add_argument(
        "--survival-order",
        type=int,
        help="electron-relative D survival nodes per ring region (default: angular order)",
    )
    parser.add_argument(
        "--escape-route",
        choices=["legacy", "packed", "slab"],
        help="electron-relative D implementation (default: legacy)",
    )
    parser.add_argument(
        "--photon-endpoint",
        choices=["shared", "row-clipped"],
        help="endpoint-bin photon rule: shared nodes or each row's clipped panels "
        "(default: row-clipped when every stage is electron-relative, else shared)",
    )
    parser.add_argument("--score-floor-ev", type=float, help="zero score below this photon energy")
    parser.add_argument(
        "--warm-repeats",
        type=int,
        default=0,
        help="repeat spectral replay after warmup, before writing score artifacts",
    )
    parser.add_argument(
        "--workload",
        choices=["C", "D", "CD"],
        help="spectral replay stages to score and time (default: CD)",
    )
    args = parser.parse_args()
    spectral = spectral_settings(parser, args)
    if args.held_track_reference is not None and (args.audit_only or spectral is None):
        parser.error("--held-track-reference requires an actual spectral replay")
    progress = spectral is not None and not args.no_progress
    if args.warm_repeats < 0 or (args.warm_repeats and spectral is None):
        parser.error("--warm-repeats is a nonnegative count for spectral replay")
    if args.output.exists() or args.output.with_suffix(".npz").exists():
        parser.error("output JSON/NPZ must be new")
    index = audit(args.capture, args.max_capture_bytes)
    if not args.audit_only and spectral is None and index["metadata"].get("forward_request"):
        parser.error("a matched forward capture requires spectral replay options")
    result = dict(
        schema="pyrite.geant4-performance.cone-replay.v1",
        purpose="accuracy-only",
        capture_sha256=file_sha256(args.capture / "capture.json"),
        capture_manifest_sha256=index["manifest_sha256"],
        capture_metadata=index["metadata"],
        replay_script_sha256=file_sha256(Path(__file__)),
        histories=index["histories"],
        numerical_gate="unmeasured",
        timing_comparison_eligible=False,
        pairing="identical saved rows and explicit incident-primary IDs; not transport CRN",
        audit_only=args.audit_only,
        scoring_chunk=args.chunk,
    )
    if not args.audit_only:
        metadata = index["metadata"]
        scorer_source = source_fingerprint()
        scorer_harness = file_sha256(HERE / "pyrite_bench.py")
        reference_scores = None
        if args.held_track_reference is not None:
            reference_scores = _reference_scores(args.held_track_reference, result, spectral)
        elif (
            metadata["pyrite_python_source_sha256"] != scorer_source
            or metadata["harness_sha256"] != scorer_harness
        ):
            raise ValueError(
                "source differs from captured scorer/transport; use the matching checkout"
            )
        from pyrite.xsgen.bremslib.tables import load_bremsstrahlung_tables

        context = metadata["context"]
        tables = load_bremsstrahlung_tables([name for name, _ in context["composition"]])
        # The coupled scorer also audits the saved partition for every shard.
        for shard in index["shards"]:
            identity = sorted((el, t.atomic_number, t.key, t.digest) for el, t in tables.items())
            if identity != sorted(
                tuple(v) for v in shard["scalars"]["radiative"]["bremslib_tables"]
            ):
                raise ValueError("replay BremsLib tables differ from captured transport")
        from pyrite._backend import BACKEND, REAL
        from pyrite.perf.precision import primary_moments

        if spectral is None:
            scorer = runpy.run_path(str(HERE / "pyrite_bench.py"))["continuous_cone_scores"]
            arrays = replay(args.capture, index, tables, scorer, args.chunk, args.max_score_bytes)
            result.update(rules=rules(), contrasts=contrasts())
        else:
            arrays, first, timings = _measure_spectral_replay(
                args.capture,
                index,
                tables,
                spectral,
                args.max_score_bytes,
                args.warm_repeats,
                _log_progress if progress else None,
                reference_scores,
            )
            result.update(
                schema="pyrite.geant4-performance.spectral-replay.v1",
                spectral_rule=spectral,
                physics_fallbacks=[],
                first_replay=first,
            )
            if reference_scores is not None:
                result["held_track_parity"] = dict(
                    exact=True,
                    reference_sha256=file_sha256(args.held_track_reference),
                    reference_scores_sha256=file_sha256(reference_scores),
                    scorer_source_sha256=scorer_source,
                    scorer_harness_sha256=scorer_harness,
                )
            if timings:
                result.update(
                    warm_replays=timings,
                    replay_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        raw = args.output.with_suffix(".npz")
        with _reported_phase("writing replay scores", progress), raw.open("xb") as stream:
            np.savez(stream, **arrays)
        # Source B stages and scores in NumPy FP64 whatever backend is configured.
        host_only = spectral is not None and spectral.get("workload") == "B"
        with _reported_phase("reducing replay scores", progress):
            result.update(
                backend="cpu" if host_only else BACKEND.name,
                real_dtype="float64" if host_only else str(np.dtype(REAL)),
                raw_scores_sha256=file_sha256(raw),
                observables={
                    key: primary_moments(value)
                    if value.ndim == 1
                    else {
                        "total": primary_moments(value.sum(axis=1)),
                        "bins": [primary_moments(column) for column in value.T],
                    }
                    for key, value in arrays.items()
                    if key != "primary_ids"
                },
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=1)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                histories=index["histories"],
                audit_only=args.audit_only,
                numerical_gate="unmeasured",
            )
        )
    )


if __name__ == "__main__":
    main()
