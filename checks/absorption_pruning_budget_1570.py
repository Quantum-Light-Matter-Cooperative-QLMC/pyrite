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
"""

import argparse
import json
from contextlib import contextmanager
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
    report["thresholds"] = []
    for eps in thresholds:
        policy = EscapePruningPolicy(eps, args.photon_block)
        pruned, pruned_seconds, audit = _score(fixture, policy)
        unattenuated, cert_seconds, _cert = _score(fixture, policy, dropped_unattenuated)
        weighted, depth_seconds, _cert = _score(
            fixture, policy, lambda: dropped_unattenuated(depth_weighted=True)
        )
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
        }
        report["thresholds"].append(row)
        for key in ("compare", "compare_depth"):
            print(json.dumps({"threshold": eps, "certificate": key, **row[key]["integrated"]}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
