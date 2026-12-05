"""Thin adapter for the angle-integrated continuous B benchmark."""

import time
from contextlib import nullcontext

import numpy as np

from pyrite._progress import PhaseProgress, progress_heartbeat
from pyrite.montecarlo.spectrum._brem_source_4pi import score_source_4pi

from ._track_capture import read_shard


def replay_source_spectrum(
    segments,
    *,
    composition,
    bremslib_tables,
    bin_edges_eV,
    energy_order=8,
    chunk=1024,
    score_floor_eV=None,
    timing=None,
):
    """Replay source B in the shared per-primary spectral evidence format."""
    radiative = segments.get("radiative") or {}
    if radiative.get("model") != "bremslib-soft-hard":
        raise ValueError("source B replay requires coupled transport")
    return score_source_4pi(
        segments,
        composition,
        bremslib_tables,
        radiative["cutoff_eV"],
        bin_edges_eV,
        order=energy_order,
        chunk=chunk,
        score_floor_eV=score_floor_eV,
        timing=timing,
    )


def replay_source_capture(root, index, tables, settings, max_score_bytes, timing=None, report=None):
    """Retain only B fields; no fictitious escape tallies or directional acceptance."""
    from .detector_scoring import spectral_bin_edges

    edges = spectral_bin_edges(settings["bin_edges_eV"])
    n = index["histories"]
    bins = edges.size - 1
    max_shard = max(shard["count"] for shard in index["shards"])
    if 8 * (n + 2 * bins * (n + max_shard)) > max_score_bytes:
        raise ValueError("source B score storage exceeds byte ceiling")
    values = {
        key: np.empty((n, bins), dtype=np.float64) for key in ("source_photons", "source_energy_eV")
    }
    composition = index["metadata"]["context"]["composition"]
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
            began = time.perf_counter()
            segments, ids = read_shard(root, shard)
            loaded = time.perf_counter()
            score_timing: dict[str, float] = {}
            scores = replay_source_spectrum(
                segments,
                composition=composition,
                bremslib_tables=tables,
                bin_edges_eV=edges,
                energy_order=settings["energy_order"],
                chunk=settings["chunk"],
                score_floor_eV=settings["score_floor_eV"],
                timing=score_timing,
            )
            scored = time.perf_counter()
            for key, array in scores.items():
                values[key][ids] = array
            del scores, segments
            if timing is not None:
                reduced = time.perf_counter()
                # The scorer's own reduction is nested in its wall time.
                score_reduction = score_timing.pop("reduction_s", 0.0)
                timing["shard_read_s"] += loaded - began
                timing["score_s"] += scored - loaded - score_reduction
                timing["reduction_s"] = (
                    timing.get("reduction_s", 0.0) + score_reduction + (reduced - scored)
                )
                for key, elapsed in score_timing.items():
                    timing[key] = timing.get(key, 0.0) + elapsed
            done = shard["offset"] + shard["count"]
            if progress is not None and done < n:
                progress.update(done)
    if progress is not None:
        progress.update(n, final=True)
    return dict(primary_ids=np.arange(n, dtype=np.int64), **values)
