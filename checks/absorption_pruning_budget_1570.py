"""Compare absorption-pruning omissions with their exact certificates (#1570).

On one frozen production trajectory this scores the final BremsLib continuum
three times under the same photon blocking:

1. analog, ``A(E_k)``;
2. pruned at threshold ``eps``, ``P(E_k)``; the omission is ``A - P >= 0``;
3. the *dropped* pieces only, with their escape paths set to zero, so each
   transmits 1. This is the omitted unattenuated source
   ``U(E_k) = sum_dropped S_p(E_k)``, the right-hand side of
   ``absorption-pruning-escape-bound`` divided by ``eps``.

From these it reports the observed omission against the certificate ``eps U``
for each node, each energy band, the integrated yield and the peak-normalized
error. Relative certificates divide by the retained yield ``P``, a valid lower
bound on ``A``. It also reports the share of nodes, above spectral floors,
where the certified per-node relative error stays below fixed tolerances, and
the cost of pass 3 relative to analog scoring. Pass 3 is the exact-fallback
certificate: it costs as much as scoring the dropped pieces, so it measures
what a cheaper conservative envelope must beat.

Pass 4 replaces that rescoring with the table-cell DDCS envelope
(``eq-pruning-cell-certificate``): the depth-weighted dropped pieces are
grouped by the scorer's own ``(ln T row, angle cell)`` brackets and each
cell is bounded by its staged node maximum over the cell's ``k/T`` range,
at ``O(cells x nodes)`` cost. Calls outside the atomic BremsLib spectrum
route (band integrals, lattice shares, uncovered elements) fall back to
exact rescoring and are counted.
"""

import argparse
import json
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from escape_pruning_profile_1568 import prepare
from score_qualification_1567_1568 import escape_scope

FLOORS = (1e-3, 1e-6, 1e-9)
TOLERANCES = (1e-6, 1e-3)


@contextmanager
def dropped_unattenuated(depth_weighted=False):
    """Make each pruning call return only its dropped pieces, at zero escape path.

    With ``depth_weighted`` each piece's fraction (a linear source factor) is
    scaled by ``exp(-lambda_p)``, its block-minimum transmission bound, so the
    score is ``sum_dropped S_p exp(-lambda_p)``: a tighter valid certificate.
    """
    from pyrite.montecarlo.spectrum import _escape_pruning

    original = _escape_pruning.prune_brem_pieces

    def invert(owner, fraction, start, end, mu, layer_mu, *args, **kwargs):
        xp = kwargs["xp"]
        kept = original(owner, fraction, start, end, mu, layer_mu, *args, **kwargs)
        if kept[0] is owner:  # bypassed, or nothing dropped
            none = xp.zeros(0, dtype=xp.int64)
            return owner[none], fraction[none], start[none], end[none]
        # Same mask prune_brem_pieces just applied (it gathers flatnonzero(keep)).
        coeff = xp.stack(layer_mu, axis=0) if layer_mu else mu[None, :]
        threshold = _escape_pruning._ACTIVE.get().threshold
        keep = _escape_pruning.piece_keep(start, end, coeff, threshold, xp=xp)
        drop = xp.flatnonzero(~keep)
        if int(drop.size) + int(kept[0].size) != int(owner.size):
            raise RuntimeError("dropped and kept pieces do not partition the call")
        zero = xp.zeros_like(start[drop])
        weight = fraction[drop]
        if depth_weighted:
            minimum = xp.min(xp.asarray(coeff, dtype=xp.float64), axis=1)
            depth = _escape_pruning._piece_depth_lower(
                xp.asarray(start[drop], dtype=xp.float64),
                xp.asarray(end[drop], dtype=xp.float64),
                minimum,
                xp,
            )
            weight = (weight * xp.exp(-depth)).astype(fraction.dtype)
        return owner[drop], weight, zero, zero.copy()

    _escape_pruning.prune_brem_pieces = invert
    try:
        yield
    finally:
        _escape_pruning.prune_brem_pieces = original


def _host(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def _range_max(values):
    """``(C, n, n)`` maxima of ``values[:, lo:hi + 1]`` (zero below the diagonal)."""
    n_cells, n = values.shape
    out = np.zeros((n_cells, n, n), dtype=np.float64)
    for lo in range(n):
        out[:, lo, lo:] = np.maximum.accumulate(values[:, lo:], axis=1)
    return out


def cell_envelope(staged, T_keV, cos_theta, weight, k_eV, coarsen=(1, 1)):
    """``sum_c 1[k <= T+_c] vbar_c(k) sum_{p in c} w_p`` for one staged element [mb/sr].

    ``weight`` is the depth-weighted path weight per piece. Cells are the
    scorer's own brackets (``_angular_brackets``), never a re-binning;
    ``coarsen = (R, A)`` merges ``R`` incident rows by ``A`` angle cells into
    one super-cell whose node maximum spans every bracket its pieces read
    (rows ``r0 .. r0 + R``, angles ``a0 .. a0 + A``): fewer cells, looser bound.

    Validation: absorption-pruning-escape-bound
    """
    from pyrite.montecarlo.spectrum.brem_bremslib import _angular_brackets

    _, _, row, _, cell, _ = _angular_brackets(staged, T_keV, cos_theta)
    values = _host(staged.scaled_ddcs_mb_sr).astype(np.float64)  # (rows, angles, k/T nodes)
    n_rows, n_angles = values.shape[:2]
    R, A = coarsen
    super_angles = -(-n_angles // A)
    key = (_host(row).astype(np.int64) // R) * super_angles + _host(cell).astype(np.int64) // A
    order = np.argsort(key, kind="stable")
    cells, first = np.unique(key[order], return_index=True)
    T_eV = _host(T_keV).astype(np.float64)[order] * 1e3
    w_sum = np.add.reduceat(_host(weight).astype(np.float64)[order], first)
    t_min = np.minimum.reduceat(T_eV, first)
    t_max = np.maximum.reduceat(T_eV, first)
    r, a = (cells // super_angles) * R, (cells % super_angles) * A
    corners = np.zeros((cells.size, values.shape[2]))
    for dr in range(R + 1):
        for da in range(A + 1):
            rr, aa = np.minimum(r + dr, n_rows - 1), np.minimum(a + da, n_angles - 1)
            corners = np.maximum(corners, values[rr, aa])
    inner = _host(staged.nominal_reduced_energy).astype(np.float64)[1:-1]
    top = corners.shape[1] - 1
    lo = np.searchsorted(inner, k_eV[None, :] / t_max[:, None], side="right")
    hi = np.minimum(np.searchsorted(inner, k_eV[None, :] / t_min[:, None], side="right") + 1, top)
    envelope = _range_max(corners)[np.arange(cells.size)[:, None], lo, hi]
    physical = k_eV[None, :] <= t_max[:, None]
    # A floating-point convex combination may exceed its node maximum by ulps.
    slack = 1.0 + 4.0 * float(np.finfo(_host(staged.scaled_ddcs_mb_sr).dtype).eps)
    return slack * np.sum(w_sum[:, None] * envelope * physical, axis=0), int(cells.size)


@contextmanager
def cell_certificate(stats, coarsen=(1, 1)):
    """Replace exact rescoring of the (depth-weighted, dropped) pieces by the cell envelope.

    Use inside :func:`dropped_unattenuated` with ``depth_weighted=True``.
    """
    from pyrite.montecarlo.spectrum import brem

    original = brem.try_fp64_spectrum

    def envelope(comp, staged, covers, *, rows, photons, options, xp, **kwargs):
        seg_E, seg_L, cos_theta = rows[:3]
        model, _plasma, band, shares, Ne, _groove = options
        refused = (
            model != "bremslib"
            or band is not None
            or bool(shares)
            or cos_theta is None
            or any(el not in staged or not covers.get(el, False) for el, _ in comp)
        )
        if refused:
            stats["fallback_calls"] += 1
            return original(
                comp, staged, covers, rows=rows, photons=photons, options=options, xp=xp, **kwargs
            )
        sync = getattr(getattr(xp, "cuda", None), "Device", None)
        sync = sync().synchronize if sync is not None else (lambda: None)
        sync()
        start = perf_counter()
        stats["calls"] += 1
        stats["pieces"] += int(seg_E.size)
        k = _host(photons[0]).astype(np.float64)
        out = np.zeros_like(k)
        for el, density in comp if int(seg_E.size) else ():
            table = staged[el]
            mb_sr, cells = cell_envelope(table, seg_E, cos_theta, seg_L, k, coarsen)
            stats["cells"] += cells
            Z = float(table.table.atomic_number)
            # cm^2/eV/sr with the path in angstrom -> cm and atoms/A^3 -> atoms/cm^3.
            out += 4.0 * np.pi * 1e-27 * Z * Z / k * mb_sr * (density * 1e24 * 1e-8)
        result = xp.asarray(out / (4.0 * np.pi * float(Ne)))
        sync()
        stats["seconds"] += perf_counter() - start
        return result

    brem.try_fp64_spectrum = envelope
    try:
        yield
    finally:
        brem.try_fp64_spectrum = original


@contextmanager
def scorer_timer(stats):
    """Time the exact FP64 rescoring of the dropped pieces (the part the envelope replaces)."""
    from pyrite.montecarlo.spectrum import brem

    original = brem.try_fp64_spectrum

    def timed(*args, xp, **kwargs):
        sync = getattr(getattr(xp, "cuda", None), "Device", None)
        sync = sync().synchronize if sync is not None else (lambda: None)
        sync()
        start = perf_counter()
        out = original(*args, xp=xp, **kwargs)
        sync()
        stats["seconds"] += perf_counter() - start
        stats["calls"] += 1
        stats["handled"] += int(out is not None)
        return out

    brem.try_fp64_spectrum = timed
    try:
        yield
    finally:
        brem.try_fp64_spectrum = original


@contextmanager
def depth_scope(stats):
    with dropped_unattenuated(depth_weighted=True), scorer_timer(stats):
        yield


@contextmanager
def cell_scope(stats, coarsen=(1, 1)):
    with dropped_unattenuated(depth_weighted=True), cell_certificate(stats, coarsen):
        yield


def mc_variance(fixture):
    """Relative standard error of each analog band integral over the primaries.

    The omission is deterministic given the transport; this is the
    statistical uncertainty it should be compared with.
    """
    out = {}
    for name, q in fixture["band_weights"].items():
        values = _host(fixture["band_score"](np.asarray(q, dtype=np.float64)))
        values = np.asarray(values, dtype=np.float64)
        mean = float(values.mean())
        se = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else None
        out[name] = {
            "electrons": int(values.size),
            "mean": mean,
            "relative_standard_error": _ratio(se, mean) if se is not None else None,
        }
    return out


def band_over_mc_error(row, variance):
    """Observed and certified (W, cell) band omissions in units of the band's MC error."""
    out = {}
    for name, stat in variance.items():
        rse = stat["relative_standard_error"]
        if not rse:
            continue
        entry = {}
        for key, label in (("compare", "eps_U"), ("compare_depth", "W"), ("compare_cell", "cell")):
            band = row[key]["bands"].get(name, {})
            if key == "compare":
                entry["observed"] = _ratio(band.get("observed_relative") or 0.0, rse)
            entry[label] = _ratio(band.get("certified_relative") or 0.0, rse)
        out[name] = entry
    return out


def _score(fixture, policy, scope=None):
    sync = fixture.get("synchronize", lambda: None)
    sync()
    start = perf_counter()
    with escape_scope(fixture, policy) as audit:
        if scope is None:
            values = fixture["score"]()
        else:
            with scope():
                values = fixture["score"]()
    sync()
    seconds = perf_counter() - start
    out = values.get() if hasattr(values, "get") else np.asarray(values)
    return np.asarray(out, dtype=np.float64), seconds, audit


def _ratio(num, den):
    return float(num / den) if den > 0 else None


def compare(analog, pruned, certificate, unattenuated, weights, band_weights):
    omitted = analog - pruned
    peak = float(analog.max())
    over = omitted - certificate
    with np.errstate(divide="ignore", invalid="ignore"):
        tight = np.where(certificate > 0, omitted / certificate, np.nan)
        rel_cert = np.where(pruned > 0, certificate / pruned, np.inf)
        rel_obs = np.where(analog > 0, omitted / analog, 0.0)
    result = {
        "min_omitted": float(omitted.min()),
        "max_certificate_violation": float(over.max()),
        "max_violation_over_peak": _ratio(float(over.max()), peak),
        "omitted_over_certificate": {
            "max": float(np.nanmax(tight)) if np.isfinite(tight).any() else None,
            "median": float(np.nanmedian(tight)) if np.isfinite(tight).any() else None,
        },
        "peak_normalized": {
            "observed": _ratio(float(omitted.max()), peak),
            "certified": _ratio(float(certificate.max()), float(pruned.max())),
        },
        "integrated": {
            "observed_relative": _ratio(float(omitted @ weights), float(analog @ weights)),
            "certified_relative": _ratio(float(certificate @ weights), float(pruned @ weights)),
            "unattenuated_dropped_over_analog": _ratio(
                float(unattenuated @ weights), float(analog @ weights)
            ),
        },
        "bands": {},
        "per_node_relative": {},
    }
    for name, q in band_weights.items():
        q = np.asarray(q, dtype=np.float64)
        result["bands"][name] = {
            "analog": float(analog @ q),
            "observed_relative": _ratio(float(omitted @ q), float(analog @ q)),
            "certified_relative": _ratio(float(certificate @ q), float(pruned @ q)),
        }
    for floor in FLOORS:
        mask = analog >= peak * floor
        row = {
            "nodes": int(mask.sum()),
            "max_observed": float(rel_obs[mask].max()) if mask.any() else None,
            "max_certified": float(rel_cert[mask].max()) if mask.any() else None,
        }
        for tol in TOLERANCES:
            row[f"certified_share_below_{tol:g}"] = (
                float(np.mean(rel_cert[mask] <= tol)) if mask.any() else None
            )
        result["per_node_relative"][f"above_{floor:g}_peak"] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("material")
    parser.add_argument("energy", type=float, help="incident energy in keV")
    parser.add_argument("thickness", type=float, help="target thickness in angstrom")
    parser.add_argument("output", type=Path)
    parser.add_argument("--tilt", type=float, default=10.0)
    parser.add_argument("--azimuth", type=float, default=100.0)
    parser.add_argument("--primaries", type=int, default=32)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--inelastic-model", choices=("shell-soft-hard", "continuous"), default="shell-soft-hard"
    )
    parser.add_argument("--threshold", type=float, action="append", help="repeatable; default 1e-8")
    parser.add_argument("--photon-block", type=int, default=512)
    parser.add_argument("--reps", type=int, default=2)
    parser.add_argument(
        "--cell-coarsen",
        action="append",
        metavar="RxA",
        help="extra coarse cell-certificate pass merging R rows x A angle cells; repeatable",
    )
    parser.add_argument(
        "--mc-variance",
        action="store_true",
        help="per-band Monte Carlo relative standard error from per-electron band integrals",
    )
    args = parser.parse_args()
    thresholds = args.threshold or [1e-8]
    args.route, args.adaptive, args.characteristic_group = "bremslib", None, None
    from pyrite.montecarlo.spectrum._escape_pruning_policy import EscapePruningPolicy

    fixture = prepare(args)
    weights = np.asarray(fixture["weights"], dtype=np.float64)
    report = {"issue": 1570, "metadata": fixture["metadata"], "photon_block": args.photon_block}
    analog, _seconds, _audit = _score(fixture, None)  # warm
    analog_seconds = []
    for _ in range(args.reps):
        values, seconds, _audit = _score(fixture, None)
        analog_seconds.append(seconds)
        if not np.array_equal(values, analog):
            report["analog_repeat_differs"] = True
    report["analog_seconds"] = analog_seconds
    if args.mc_variance:
        report["mc_variance"] = mc_variance(fixture)
    report["thresholds"] = []
    for eps in thresholds:
        policy = EscapePruningPolicy(eps, args.photon_block)
        pruned, pruned_seconds, audit = _score(fixture, policy)
        unattenuated, cert_seconds, _cert = _score(fixture, policy, dropped_unattenuated)
        depth_stats = {"calls": 0, "handled": 0, "seconds": 0.0}
        weighted, depth_seconds, _cert = _score(fixture, policy, partial(depth_scope, depth_stats))
        cell_stats = {"calls": 0, "fallback_calls": 0, "pieces": 0, "cells": 0, "seconds": 0.0}
        cell, cell_seconds, _cert = _score(fixture, policy, partial(cell_scope, cell_stats))
        bands = fixture["band_weights"]
        row = {
            "threshold": eps,
            "pruned_seconds": pruned_seconds,
            "certificate_seconds": cert_seconds,
            "certificate_over_analog_time": cert_seconds / float(np.median(analog_seconds)),
            "pruning_counts": audit.get("counts"),
            "depth_certificate_seconds": depth_seconds,
            # Certificate 1: eps x omitted unattenuated source (the ledger bound).
            "compare": compare(analog, pruned, eps * unattenuated, unattenuated, weights, bands),
            # Certificate 2: per-piece exp(-lambda_p) x unattenuated source.
            "compare_depth": compare(analog, pruned, weighted, unattenuated, weights, bands),
            # Certificate 3: table-cell envelope of certificate 2.
            "cell_certificate_seconds": cell_seconds,
            "cell_over_depth_time": cell_seconds / depth_seconds,
            "cell_over_analog_time": cell_seconds / float(np.median(analog_seconds)),
            "cell_stats": cell_stats,
            # Exact fused rescoring time inside the depth pass (``handled`` calls only;
            # unhandled calls score on the chunked path outside this timer).
            "depth_scorer_stats": depth_stats,
            "cell_over_depth_scorer_time": _ratio(cell_stats["seconds"], depth_stats["seconds"])
            if depth_stats["handled"] == depth_stats["calls"]
            else None,
            "cell_below_depth": float(np.max(weighted - cell) / max(float(analog.max()), 1e-300)),
            "cell_over_depth_median": float(np.median(cell[weighted > 0] / weighted[weighted > 0]))
            if np.any(weighted > 0)
            else None,
            "compare_cell": compare(analog, pruned, cell, unattenuated, weights, bands),
        }
        row["coarse_cells"] = {}
        for spec in args.cell_coarsen or ():
            factors = tuple(int(v) for v in spec.lower().split("x"))
            stats = {"calls": 0, "fallback_calls": 0, "pieces": 0, "cells": 0, "seconds": 0.0}
            coarse, coarse_seconds, _cert = _score(
                fixture, policy, lambda factors=factors, stats=stats: cell_scope(stats, factors)
            )
            positive = weighted > 0
            row["coarse_cells"][spec] = {
                "stats": stats,
                "pass_seconds": coarse_seconds,
                "envelope_over_depth_scorer_time": _ratio(stats["seconds"], depth_stats["seconds"]),
                "below_depth_over_peak": float(np.max(weighted - coarse) / float(analog.max())),
                "over_depth_median": float(np.median(coarse[positive] / weighted[positive]))
                if positive.any()
                else None,
                "compare": compare(analog, pruned, coarse, unattenuated, weights, bands),
            }
        if args.mc_variance:
            row["band_over_mc_error"] = band_over_mc_error(row, report["mc_variance"])
        report["thresholds"].append(row)
        for key in ("compare", "compare_depth", "compare_cell"):
            print(json.dumps({"threshold": eps, "certificate": key, **row[key]["integrated"]}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
