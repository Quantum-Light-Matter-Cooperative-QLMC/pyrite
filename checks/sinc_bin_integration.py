"""Bin-mean line quadrature on real trajectories (issue #116 acceptance).

Two measurements, both on ONE pickled transport so a difference is quadrature,
route, or precision and never Monte Carlo:

1. Integrated incoherent line yield. Bin-mean on uniform 3 eV and 0.375 eV
   axes (whose bins tile the same interval) and on a #101 window plan, against
   node sampling with a uniform step at most the smallest per-row vacuum
   ``pi / a_width``. This is a numerical reference for the finite band.
   Node sampling on the coarse axes is reported alongside.
2. Route agreement: the same evaluation in one process per backend and
   precision (CPU FP64, CUDA FP64, CUDA float32). Compare pointwise and in
   yield. Only the bin-mean yield comparisons are gated by ``--rtol``.

Run ``evaluate --bin-reduction pairs`` on all three backends to isolate the
host dense and device near/far pair evaluators. This control leaves the node
reference unchanged. Keep the default reduction in a separate comparison.

``REAL`` is fixed at import, so each backend is its own process::

    pixi run python checks/sinc_bin_integration.py transport --out p.pkl
    PYRITE_MC_BACKEND=cpu pixi run python checks/sinc_bin_integration.py \\
        evaluate --payload p.pkl --out cpu64.npz --expect-dtype float64
    PYRITE_MC_BACKEND=cuda pixi run python checks/sinc_bin_integration.py \\
        evaluate --payload p.pkl --out gpu32.npz --expect-dtype float32
    pixi run python checks/sinc_bin_integration.py yield --evaluation gpu32.npz --rtol 1e-3
    pixi run python checks/sinc_bin_integration.py agree \\
        --reference cpu64.npz --candidate gpu32.npz --rtol 1e-5

Heavy at 300 keV: run through ``pyrite remote`` (lab box), never locally.
A measurement instrument only -- no kernel, default, or policy changes here.

Validation: sinc-bin-integration
"""

import argparse
import json
import pickle
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from pyrite._util.hashing import file_sha256
from pyrite.validation._spectral_error import require_comparable_payloads, require_resolved_density

PAYLOAD_SCHEMA = 1
UNIFORM_SPACINGS_EV = (3.0, 0.375)
BIN_REDUCTIONS = ("default", "pairs")


def _uniform(start, stop, spacing):
    count = int(round((stop - start) / spacing))
    return start + (np.arange(count) + 0.5) * spacing


def cmd_transport(args):
    from pyrite._cxr_windows import build_window_plan
    from pyrite.energy_grid.convergence_case import CaseLadder, build_ladder_case
    from pyrite.montecarlo.spectrum.cxr_seeds import (
        DEFAULT_SEED_PROVIDERS,
        SeedContext,
        collect_feature_seeds,
    )
    from pyrite.montecarlo.spectrum.diagnostics import sinc_feature_spacing

    case = build_ladder_case(
        args.material,
        args.energy,
        args.tilt,
        args.azimuth,
        thickness_ang=args.thickness,
        n_electrons=args.ne,
        seed=args.seed,
    )
    ladder = CaseLadder(case)
    start, stop = ladder.bandwidth_eV
    # Uniform bins tile [start, stop'] with stop' a whole number of 3 eV bins,
    # so both spacings integrate exactly the same interval.
    stop = start + 3.0 * np.floor((stop - start) / 3.0)
    n_hat = np.asarray(ladder.transport["n_hat"], dtype=float)
    width, _aliased, _n = sinc_feature_spacing(
        ladder.segments, n_hat, electron_limit=ladder.transport["Ne_lines"]
    )
    grids = {f"uniform_{s:g}": _uniform(start, stop, s) for s in UNIFORM_SPACINGS_EV}
    narrowest = _narrowest_feature_eV(ladder, n_hat)
    spacing = UNIFORM_SPACINGS_EV[-1]
    while spacing > narrowest:
        spacing /= 2.0
    reference = _uniform(start, stop, spacing)
    if reference.size > args.max_reference_points:
        raise SystemExit(
            f"exact node reference needs {reference.size} points at {spacing:g} eV "
            f"(narrowest feature {narrowest:.4g} eV), above --max-reference-points"
        )
    grids["reference"] = reference
    for samples in (args.window_samples,):
        context = SeedContext(
            case=ladder.case,
            segments=ladder.segments,
            n_hat=n_hat,
            electron_limit=ladder.transport["Ne_lines"],
            start_eV=start,
            stop_eV=stop,
            feature_width_eV=float(width),
            samples_per_feature=int(samples),
        )
        seeds, _summaries = collect_feature_seeds(context, DEFAULT_SEED_PROVIDERS)
        grids[f"windows_{samples}"] = build_window_plan(start, stop, 3.0, seeds).coordinates()
    payload = {
        "schema": PAYLOAD_SCHEMA,
        "case": ladder.fixed_reflection_case(),
        "transport": ladder.transport,
        "fingerprint": ladder.fingerprint,
        "grids": grids,
        "reference": "reference",
        "feature_width_eV": float(width),
        "narrowest_feature_eV": narrowest,
    }
    with Path(args.out).open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
    print(
        json.dumps(
            {
                "fingerprint": ladder.fingerprint,
                "bandwidth_eV": [start, stop],
                "feature_width_eV": float(width),
                "narrowest_feature_eV": narrowest,
                "reference_spacing_eV": spacing,
                "points": {name: int(grid.size) for name, grid in grids.items()},
            },
            indent=2,
        )
    )
    return 0


def _narrowest_feature_eV(ladder, n_hat):
    """``min pi / a_width = 2 pi hbar c / ((1 - beta v.n) t_L)`` over line rows.

    Vacuum denominator: the in-medium correction to ``1 - v.n`` is of order the
    refractive decrement, and a spacing at most a hair above ``pi / a_width``
    aliases only the vanishing edge of the ``sinc^2`` spectrum.
    """
    from pyrite.materials.crystal import HBARC_EV_ANG
    from pyrite.montecarlo.transport import beta_from_keV

    segs = ladder.segments
    rows = np.asarray(_to_host(segs["elec_id"])) < int(ladder.transport["Ne_lines"])
    energy = segs["E_repr_keV"] if segs.get("E_repr_keV") is not None else segs["E_keV"]
    beta = np.asarray(beta_from_keV(_to_host(energy)[rows]), dtype=float)
    v_hat = _to_host(segs["v_hat"])[rows]
    t_L = _to_host(segs["L_ang"])[rows] / beta
    denominator = 1.0 - beta * (v_hat @ n_hat)
    return float(np.min(2.0 * np.pi * HBARC_EV_ANG / (denominator * t_L)))


def _to_host(array):
    get = getattr(array, "get", None)
    return np.asarray(get() if get is not None else array, dtype=float)


def _bin_yield(grid, density):
    from pyrite.montecarlo.spectrum.characteristic import _energy_bin_edges_and_widths

    return float(np.sum(density * _energy_bin_edges_and_widths(grid)[1]))


def cmd_evaluate(args):
    from pyrite._backend import BACKEND, REAL
    from pyrite.energy_grid.convergence import segment_fingerprint
    from pyrite.energy_grid.convergence_case import CaseLadder
    from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override

    real = np.dtype(REAL).name
    if args.expect_dtype and real != args.expect_dtype:
        raise SystemExit(f"backend REAL is {real} on {BACKEND.name}, expected {args.expect_dtype}")
    with Path(args.payload).open("rb") as stream:
        payload = pickle.load(stream)  # noqa: S301 - our own measurement artifact
    if payload.get("schema") != PAYLOAD_SCHEMA:
        raise SystemExit(f"{args.payload} is not a schema-{PAYLOAD_SCHEMA} payload")
    wanted = set(args.grids.split(",")) if args.grids else set(payload["grids"])
    if not wanted or not wanted.issubset(payload["grids"]):
        raise SystemExit("select at least one valid grid from the transport payload")
    if payload["case"].get("reflection_selection") is not None:
        raise SystemExit("regenerate the payload to freeze the measured reflections")
    digest = file_sha256(args.payload)
    node = CaseLadder(
        {**payload["case"], "line_quadrature": "node"}, transport=payload["transport"]
    )
    if segment_fingerprint(node.segments) != payload["fingerprint"]:
        raise SystemExit("pickled segments do not match their stored fingerprint")
    binned = CaseLadder(
        {**payload["case"], "line_quadrature": "bin-mean"}, transport=payload["transport"]
    )
    arrays, rows = {}, {}
    for name, grid in payload["grids"].items():
        if name not in wanted:
            continue
        for quadrature, ladder in (("node", node), ("bin-mean", binned)):
            if quadrature == "node" and name != payload["reference"] and args.skip_node:
                continue
            started = time.perf_counter()
            pairs = quadrature == "bin-mean" and args.bin_reduction == "pairs"
            with bin_reduction_override("pairs") if pairs else nullcontext():
                line = _to_host(ladder.lines(grid))
            key = f"{name}:{quadrature}"
            require_resolved_density(grid, line, key)
            arrays[key] = line
            arrays[f"{name}:grid"] = grid
            rows[key] = {
                "yield": _bin_yield(grid, line),
                "points": int(grid.size),
                "wall_s": time.perf_counter() - started,
            }
            print(key, json.dumps(rows[key]), flush=True)
    meta = {
        "backend": BACKEND.name,
        "real": real,
        "reference": payload["reference"],
        "bin_reduction": args.bin_reduction,
        "fingerprint": payload["fingerprint"],
        "payload_sha256": digest,
        "rows": rows,
    }
    np.savez(args.out, meta=np.array(json.dumps(meta)), **arrays)
    return 0


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["meta"]))
        data = {k: archive[k] for k in archive.files if k != "meta"}
    if meta.setdefault("bin_reduction", "default") not in BIN_REDUCTIONS:
        raise SystemExit(f"{path} has an unknown bin reduction")
    rows = meta["rows"]
    if not any(k.endswith(":bin-mean") for k in rows):
        raise SystemExit(f"{path} has no bin-mean comparison")
    if set(rows) != {k for k in data if not k.endswith(":grid")}:
        raise SystemExit(f"{path} has inconsistent yield records")
    for key, row in rows.items():
        grid = data[key.rsplit(":", 1)[0] + ":grid"]
        require_resolved_density(grid, data[key], key)
        value = _bin_yield(grid, data[key])
        if (
            not np.isfinite(value)
            or value <= 0
            or not np.isclose(value, row["yield"], rtol=1e-12, atol=0)
        ):
            raise SystemExit(f"{path} has invalid {key} yield")
    return meta, data


def cmd_yield(args):
    meta, _data = _load(args.evaluation)
    rows = meta["rows"]
    reference_key = f"{meta['reference']}:node"
    if reference_key not in rows:
        raise SystemExit("yield comparison requires the reference node evaluation")
    if args.rtol is not None and (not np.isfinite(args.rtol) or args.rtol < 0):
        raise ValueError("a comparison tolerance must be finite and nonnegative")
    reference = rows[reference_key]["yield"]
    report = {
        "backend": meta["backend"],
        "real": meta["real"],
        "bin_reduction": meta["bin_reduction"],
        "reference": f"{meta['reference']}:node",
        "reference_yield": reference,
        "relative": {key: row["yield"] / reference - 1.0 for key, row in rows.items()},
    }
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    binned = [abs(v) for k, v in report["relative"].items() if k.endswith(":bin-mean")]
    if args.rtol is not None and max(binned) > args.rtol:
        print(f"FAIL: bin-mean yield deviation {max(binned):.3g} > {args.rtol:g}", file=sys.stderr)
        return 1
    return 0


def cmd_agree(args):
    if not 0 <= args.floor < 1:
        raise ValueError("the pointwise floor must be in [0, 1)")
    ref_meta, ref = _load(args.reference)
    worst = 0.0
    report = {
        "reference": ref_meta["backend"] + "/" + ref_meta["real"],
        "bin_reduction": ref_meta["bin_reduction"],
        "candidates": [],
    }
    for path in args.candidate:
        meta, data = _load(path)
        require_comparable_payloads(
            ref_meta.get("payload_sha256"), meta.get("payload_sha256"), args.rtol
        )
        if meta["fingerprint"] != ref_meta["fingerprint"]:
            raise SystemExit(f"{path} was evaluated on different segments")
        if meta["bin_reduction"] != ref_meta["bin_reduction"]:
            raise SystemExit(f"{path} used a different bin reduction")
        rows = {}
        for key in meta["rows"]:
            if key not in ref:
                if key.endswith(":bin-mean"):
                    raise SystemExit(f"{path} lacks a matching bin-mean reference for {key}")
                continue
            axis = key.rsplit(":", 1)[0] + ":grid"
            if not np.array_equal(ref[axis], data[axis]):
                raise SystemExit(f"{path} was evaluated on a different grid for {key}")
            a, b = ref[key], data[key]
            peak = float(np.abs(a).max())
            significant = np.abs(a) > args.floor * peak
            pointwise = float(np.max(np.abs(b[significant] / a[significant] - 1.0)))
            yield_rel = meta["rows"][key]["yield"] / ref_meta["rows"][key]["yield"] - 1.0
            rows[key] = {"yield_rel": yield_rel, "pointwise_rel": pointwise}
            if key.endswith(":bin-mean"):
                worst = max(worst, abs(yield_rel))
        report["candidates"].append(
            {"path": path, "backend": meta["backend"], "real": meta["real"], "rows": rows}
        )
    print(json.dumps(report, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2))
    if args.rtol is not None and worst > args.rtol:
        print(f"FAIL: bin-mean route yield deviation {worst:.3g} > {args.rtol:g}", file=sys.stderr)
        return 1
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    transport = commands.add_parser("transport", help="transport once and pickle the grids")
    transport.add_argument("--material", default="hopg")
    transport.add_argument("--energy", type=float, default=300.0)
    transport.add_argument("--tilt", type=float, default=5.0)
    transport.add_argument("--azimuth", type=float, default=95.0)
    transport.add_argument("--thickness", type=float, default=1.0e7)
    transport.add_argument("--ne", type=int, default=200)
    transport.add_argument("--seed", type=int, default=0)
    transport.add_argument("--window-samples", type=int, default=2)
    transport.add_argument("--max-reference-points", type=int, default=4_000_000)
    transport.add_argument("--out", required=True)

    evaluate = commands.add_parser("evaluate", help="evaluate every grid on one backend")
    evaluate.add_argument("--payload", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--expect-dtype", default=None)
    evaluate.add_argument(
        "--bin-reduction",
        choices=BIN_REDUCTIONS,
        default="default",
        help="pairs uses the dense CPU and near/far device control for bin means only",
    )
    evaluate.add_argument("--grids", default=None, help="comma-separated subset")
    evaluate.add_argument(
        "--skip-node", action="store_true", help="node-sample only the reference grid"
    )

    yield_ = commands.add_parser("yield", help="bin-mean yields against the node reference")
    yield_.add_argument("--evaluation", required=True)
    yield_.add_argument("--json-out", default=None)
    yield_.add_argument("--rtol", type=float, default=None)

    agree = commands.add_parser("agree", help="route/precision agreement against a reference")
    agree.add_argument("--reference", required=True)
    agree.add_argument("--candidate", action="append", required=True)
    agree.add_argument("--floor", type=float, default=1e-3, help="pointwise mask, x peak")
    agree.add_argument("--json-out", default=None)
    agree.add_argument("--rtol", type=float, default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    handler = {
        "transport": cmd_transport,
        "evaluate": cmd_evaluate,
        "yield": cmd_yield,
        "agree": cmd_agree,
    }[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
