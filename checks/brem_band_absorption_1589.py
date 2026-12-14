"""Exact-zero census and absorption-rejection A/B for CUDA FP32 band scoring (#1589).

Usage (from a frozen-batch probe): ``run_absorption(fixture, out_json, reps=6)``.
``fixture`` supplies ``score`` (zero-argument callable returning the complete
per-primary band vector), ``synchronize`` (device fence) and ``metadata``.

* ``census``: one untimed call. Each band launch is mirrored by a census kernel
  that calls the FP32 device functions (``_transmission_scalar``,
  ``_bremslib_or_fallback_weighted_scalar``) on every launched row-node cell
  (the production kernel's ``_band_cell_scalar`` hoists the dielectric square,
  so with plasma > 0 a cross section may differ by one ulp; the transmission
  and exact-zero-transmission counts are identical)
  and counts, per node: exact-zero transmission, exact-zero FP32 product,
  transmission below 1e-6 and 1e-3, zero cross section, and non-finite
  factors. It also sums the FP64 band-weighted yield of every cell and of the
  cells below each transmission floor, i.e. the aggregate omitted yield an
  approximate ``T < eps`` tier would drop. Nodes are grouped into intervals
  between attenuation edges, detected as nodes where any layer's ``mu`` rises
  with photon energy (no monotonicity is assumed inside an interval).
* ``ab``: interleaved warm timings of full evaluation
  (``_EVALUATE_ABSORBED = True``) against the production exact rejection.
  FP32 row sums are compared bitwise through per-launch SHA-256 digests taken
  in an untimed pass; per-primary vectors are compared against each arm's own
  repeat spread (FP64 primary atomics, the CUDA grouping route, are unordered).

Measurement record only; it changes no production path.
"""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

FLOORS = (1e-6, 1e-3)
COUNTS = (
    "cells",
    "zero_cross_section",
    "zero_transmission",
    "zero_product",
    "below_1e-06",
    "below_1e-03",
    "nonfinite",
)
YIELDS = ("total", "below_1e-06", "below_1e-03")
THREADS = 128
ROW_SPLITS = 256


@contextmanager
def _evaluate_absorbed(enabled):
    from pyrite.montecarlo.spectrum import brem_band_jit

    with patch.object(brem_band_jit, "_EVALUATE_ABSORBED", bool(enabled)):
        yield


def _census_kernel():
    from cupyx import jit

    from pyrite.montecarlo.spectrum.brem_jit_kernel import (
        _bremslib_or_fallback_weighted_scalar,
        _transmission_scalar,
    )

    f32_zero = np.float32(0.0)
    floor_6, floor_3 = (np.float32(value) for value in FLOORS)

    @jit.rawkernel()
    def census(
        kinetic_energies_keV,
        incident_momenta,
        bethe_heitler_prefactor,
        eedl_weight,
        eedl_lower_panel,
        eedl_panel_fraction,
        eedl_available,
        path_flat,
        mu_flat,
        energies_eV,
        panel_probability,
        bremslib_weight,
        bremslib_lower_top,
        bremslib_upper_top,
        bremslib_energy_fraction,
        bremslib_available,
        bremslib_lower_values,
        bremslib_upper_values,
        nominal_ratio,
        band_weights,
        node_begin,
        n_nodes,
        n_splits,
        counts,
        yields,
        atomic_number,
        plasma_eV,
        n_segments,
        n_energies,
        n_layers,
    ):
        local = jit.blockIdx.x * jit.blockDim.x + jit.threadIdx.x
        split = jit.blockIdx.y
        if local < n_nodes:
            node = node_begin + local
            photon_eV = energies_eV[node]
            weight = np.float64(band_weights[node])
            cells = np.uint32(0)
            zero_cross_section = np.uint32(0)
            zero_transmission = np.uint32(0)
            zero_product = np.uint32(0)
            below_6 = np.uint32(0)
            below_3 = np.uint32(0)
            nonfinite = np.uint32(0)
            total = np.float64(0.0)
            omitted_6 = np.float64(0.0)
            omitted_3 = np.float64(0.0)
            line_id = split
            while line_id < n_segments:
                transmission = _transmission_scalar(
                    path_flat, mu_flat, line_id, node, n_layers, n_energies
                )
                cross_section = _bremslib_or_fallback_weighted_scalar(
                    kinetic_energies_keV[line_id],
                    photon_eV,
                    node,
                    line_id,
                    incident_momenta[line_id],
                    bethe_heitler_prefactor[line_id],
                    eedl_weight[line_id],
                    eedl_lower_panel[line_id],
                    eedl_panel_fraction[line_id],
                    eedl_available[line_id],
                    panel_probability,
                    bremslib_weight[line_id],
                    bremslib_lower_top[line_id],
                    bremslib_upper_top[line_id],
                    bremslib_energy_fraction[line_id],
                    bremslib_available[line_id],
                    bremslib_lower_values,
                    bremslib_upper_values,
                    nominal_ratio,
                    n_energies,
                    atomic_number,
                    plasma_eV,
                )
                product = cross_section * transmission
                contribution = np.float64(product) * weight
                cells += np.uint32(1)
                if cross_section == f32_zero:
                    zero_cross_section += np.uint32(1)
                if transmission == f32_zero:
                    zero_transmission += np.uint32(1)
                if product == f32_zero:
                    zero_product += np.uint32(1)
                if transmission < floor_6:
                    below_6 += np.uint32(1)
                    omitted_6 += contribution
                if transmission < floor_3:
                    below_3 += np.uint32(1)
                    omitted_3 += contribution
                # x - x is NaN exactly when x is NaN or +-inf.
                if (
                    cross_section - cross_section != f32_zero
                    or transmission - transmission != f32_zero
                ):
                    nonfinite += np.uint32(1)
                total += contribution
                line_id += n_splits
            base = (split * n_nodes + local) * np.uint32(7)
            counts[base] = cells
            counts[base + np.uint32(1)] = zero_cross_section
            counts[base + np.uint32(2)] = zero_transmission
            counts[base + np.uint32(3)] = zero_product
            counts[base + np.uint32(4)] = below_6
            counts[base + np.uint32(5)] = below_3
            counts[base + np.uint32(6)] = nonfinite
            out = (split * n_nodes + local) * np.uint32(3)
            yields[out] = total
            yields[out + np.uint32(1)] = omitted_6
            yields[out + np.uint32(2)] = omitted_3

    return census


def _launch_census(kernel, arguments, band_weights):
    """Per-node counts and yields for one band launch (untimed)."""
    import cupy as cp

    # Packed launches add route flags after the offsets.
    values, offsets = band_weights[:2] if isinstance(band_weights, tuple) else (band_weights, None)
    offsets = (
        np.array([0, values.size]) if offsets is None else cp.asnumpy(offsets).astype(np.int64)
    )
    n_rows = int(arguments[0].size)
    tail = arguments[20:]  # atomic_number, plasma_eV, n_segments, n_energies, n_layers
    per_node = {}
    for begin, end in zip(offsets[:-1], offsets[1:], strict=True):
        n_nodes = int(end - begin)
        if n_nodes == 0:
            continue
        counts = cp.zeros(ROW_SPLITS * n_nodes * len(COUNTS), dtype=cp.uint32)
        yields = cp.zeros(ROW_SPLITS * n_nodes * len(YIELDS), dtype=cp.float64)
        kernel(
            ((n_nodes + THREADS - 1) // THREADS, ROW_SPLITS),
            (THREADS,),
            (
                *arguments[:19],
                values,
                np.uint32(begin),
                np.uint32(n_nodes),
                np.uint32(ROW_SPLITS),
                counts,
                yields,
                *tail,
            ),
        )
        node_counts = cp.asnumpy(counts.reshape(ROW_SPLITS, n_nodes, -1).astype(cp.int64).sum(0))
        node_yields = cp.asnumpy(yields.reshape(ROW_SPLITS, n_nodes, -1).sum(0))
        assert (node_counts[:, 0] == n_rows).all()
        for i, node in enumerate(range(int(begin), int(end))):
            per_node[node] = (node_counts[i], node_yields[i])
    return per_node


def _edge_nodes(arguments, nodes):
    """Nodes where attenuation rises with energy in any layer (absorption edges)."""
    import cupy as cp

    n_layers = int(arguments[24])
    energies = cp.asnumpy(arguments[9]).astype(np.float64)
    mu = cp.asnumpy(arguments[8]).reshape(n_layers, energies.size).astype(np.float64)
    rising = np.zeros(energies.size, dtype=bool)
    rising[1:] = (mu[:, 1:] > mu[:, :-1]).any(axis=0)
    return energies, [int(node) for node in nodes if rising[node]]


def _summary(counts, yields):
    cells = int(counts[0]) or 1
    row = {name: int(counts[i]) for i, name in enumerate(COUNTS)}
    row.update({f"{name}_share": int(counts[i]) / cells for i, name in enumerate(COUNTS[1:], 1)})
    row["yield_total"] = float(yields[0])
    for i, name in enumerate(YIELDS[1:], 1):
        row[f"omitted_yield_{name}"] = float(yields[i])
        row[f"omitted_yield_{name}_fraction"] = float(yields[i] / yields[0]) if yields[0] else 0.0
    return row


def census_pass(fixture):
    from pyrite.montecarlo.spectrum import brem_band_jit

    kernel = _census_kernel()
    original = brem_band_jit.run_bremslib_band_kernel
    counts, yields, layout = None, None, {}

    def observed(arguments, band_weights, row_electron, out, n_threads):
        nonlocal counts, yields
        per_node = _launch_census(kernel, arguments, band_weights)
        if not layout:
            energies, edges = _edge_nodes(arguments, sorted(per_node))
            layout.update(energies=energies, edges=edges, nodes=sorted(per_node))
        if sorted(per_node) != layout["nodes"]:
            raise RuntimeError("band launches disagree on the launched node set")
        launch_counts = np.array([per_node[n][0] for n in layout["nodes"]])
        launch_yields = np.array([per_node[n][1] for n in layout["nodes"]])
        counts = launch_counts if counts is None else counts + launch_counts
        yields = launch_yields if yields is None else yields + launch_yields
        layout["launches"] = layout.get("launches", 0) + 1
        return original(arguments, band_weights, row_electron, out, n_threads)

    with (
        _evaluate_absorbed(True),
        patch.object(brem_band_jit, "run_bremslib_band_kernel", observed),
    ):
        fixture["score"]()
    nodes = np.array(layout["nodes"])
    energies = layout["energies"][nodes]
    edge_positions = [int(np.searchsorted(nodes, edge)) for edge in layout["edges"]]
    bounds = [0, *edge_positions, nodes.size]
    intervals = []
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        if hi > lo:
            interval = _summary(counts[lo:hi].sum(0), yields[lo:hi].sum(0))
            interval.update(k_eV_min=float(energies[lo]), k_eV_max=float(energies[hi - 1]))
            intervals.append(interval)
    return {
        "launches": layout["launches"],
        "launched_nodes": int(nodes.size),
        "edge_k_eV": [float(layout["energies"][edge]) for edge in layout["edges"]],
        "totals": _summary(counts.sum(0), yields.sum(0)),
        "edge_intervals": intervals,
        "per_node": {
            "k_eV": energies.tolist(),
            "zero_transmission_share": (counts[:, 2] / counts[:, 0]).tolist(),
            "below_1e-06_share": (counts[:, 4] / counts[:, 0]).tolist(),
            "below_1e-03_share": (counts[:, 5] / counts[:, 0]).tolist(),
        },
    }


def _row_sum_digests(fixture, evaluate_absorbed):
    """SHA-256 of every launch's FP32 row sums, in launch order (untimed)."""
    import cupy as cp

    from pyrite.montecarlo.spectrum import brem_band_jit

    group_rows = brem_band_jit._group_primary_rows
    digests = []

    def grouped(row_sum, row_electron, out, n_bands):
        digests.append(hashlib.sha256(cp.asnumpy(row_sum).tobytes()).hexdigest())
        return group_rows(row_sum, row_electron, out, n_bands)

    with (
        _evaluate_absorbed(evaluate_absorbed),
        patch.object(brem_band_jit, "_group_primary_rows", grouped),
    ):
        fixture["score"]()
    return digests


def ab_pass(fixture, reps):
    """Interleaved full evaluation vs exact rejection on identical frozen inputs."""
    from pyrite._backend import _to_cpu

    fence = fixture["synchronize"]
    arms = {"full": [], "rejected": []}
    vectors = {"full": [], "rejected": []}
    for arm in ("full", "rejected"):  # warm both compiled kernels
        with _evaluate_absorbed(arm == "full"):
            fixture["score"]()
    for rep in range(reps):
        for arm in ("full", "rejected") if rep % 2 == 0 else ("rejected", "full"):
            with _evaluate_absorbed(arm == "full"):
                fence()
                start = perf_counter()
                values = fixture["score"]()
                fence()
            arms[arm].append(perf_counter() - start)
            vectors[arm].append(np.array(_to_cpu(values), dtype=np.float64))
    full_digests = _row_sum_digests(fixture, True)
    rejected_digests = _row_sum_digests(fixture, False)
    reference = vectors["full"][0]
    peak = float(np.max(np.abs(reference))) or 1.0

    def spread(group):
        return max(float(np.max(np.abs(v - w))) for v in group for w in group)

    cross = max(float(np.max(np.abs(v - w))) for v in vectors["full"] for w in vectors["rejected"])
    return {
        "wall_s": arms,
        "speedup": float(np.mean(arms["full"]) / np.mean(arms["rejected"])),
        "row_sums_bitwise_equal": full_digests == rejected_digests,
        "row_sum_launches": len(full_digests),
        "peak": peak,
        "max_abs_full_vs_rejected": cross,
        "max_abs_within_full": spread(vectors["full"]),
        "max_abs_within_rejected": spread(vectors["rejected"]),
        "peak_normalized_full_vs_rejected": cross / peak,
        "cross_within_spread": cross <= max(spread(vectors["full"]), spread(vectors["rejected"])),
        "primaries": int(reference.size),
    }


def run_absorption(fixture, output, *, reps=6):
    output = Path(output)
    record = {"metadata": fixture.get("metadata"), "reps": reps}

    def save():
        output.write_text(json.dumps(record, indent=2, default=str))

    fixture["score"]()  # warm JIT, pools and caches before any pass
    record["census"] = census_pass(fixture)
    save()
    record["ab"] = ab_pass(fixture, reps)
    save()
    return record


if __name__ == "__main__":
    raise SystemExit(__doc__)
