"""Complete-family BremsLib path-predictor pilot (#1901).

Run on a pinned deployment. The separate family scoring pass is diagnostic
and excluded from the production continuum timing. The measured target is
directional continuum integrated over the declared bins, in photons/sr/root.
"""

import argparse
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from checks.transport_core_parity_1618 import build_case, production_call

EDGES_EV = np.array([10_000, 30_000, 100_000, 300_000, 700_000, 1_300_000, 1_900_000])
NODES_PER_BIN = 17
PROXIES = ("18deg", "25deg", "smooth")
CORE = "lockstep"


def path_proxies(segments, direction, roots):
    """Track-length sums in Å, including zero-row primaries in the population."""
    ids = np.asarray(segments["electron_id"], dtype=np.intp)
    if np.any(ids < 0) or np.any(ids >= roots):
        raise ValueError("the pilot expects one transported track per primary")
    lengths = np.asarray(segments["L_ang"], dtype=float)
    cos = np.clip(np.asarray(segments["v_hat"], dtype=float) @ direction, -1.0, 1.0)
    # Fixed smooth cone with half weight at 18 degrees. A bounded silhouette
    # isolates the path-angle predictor before adding an energy response model.
    cos18, cos25 = np.cos(np.deg2rad([18.0, 25.0]))
    smooth = np.exp2((cos - 1.0) / (1.0 - cos18))
    return np.column_stack(
        [
            np.bincount(ids, weights=lengths * weight, minlength=roots)
            for weight in (cos >= cos18, cos >= cos25, smooth)
        ]
    )


def pilot_grid():
    """Common edges shared by all arms and included explicitly in the grid."""
    bins = [
        np.geomspace(lo, hi, NODES_PER_BIN)
        for lo, hi in zip(EDGES_EV[:-1], EDGES_EV[1:], strict=True)
    ]
    return np.concatenate([bins[0], *(nodes[1:] for nodes in bins[1:])])


def fixed_band_weights(grid):
    from pyrite.montecarlo.runner.adaptive import band_weights

    for index, (lo, hi) in enumerate(zip(EDGES_EV[:-1], EDGES_EV[1:], strict=True)):
        first = index * (NODES_PER_BIN - 1)
        yield band_weights(grid[first : first + NODES_PER_BIN], lo, hi)


def band_means(density, ordinary_grid=None):
    if ordinary_grid is not None:
        from pyrite.montecarlo.runner.adaptive import band_weights

        masses = [
            band_weights(ordinary_grid, lo, hi) @ density
            for lo, hi in zip(EDGES_EV[:-1], EDGES_EV[1:], strict=True)
        ]
        return np.array([sum(masses), *masses])
    grid = pilot_grid()
    masses = []
    for index, weights in enumerate(fixed_band_weights(grid)):
        first = index * (NODES_PER_BIN - 1)
        masses.append(weights @ density[first : first + NODES_PER_BIN])
    return np.array([sum(masses), *masses])


def run_seed(seed, roots, *, family=True, proxy=True, fine=True, ordinary=False, near_axis=False):
    from pyrite._backend import BACKEND
    from pyrite.montecarlo.runner._case_geometry import _case_geometry
    from pyrite.montecarlo.runner.case_driver import simulate_trajectories
    from pyrite.montecarlo.runner.emission import _brem_wide_from_segments
    from pyrite.montecarlo.runner.emission_adapters import select_continuum

    if near_axis and BACKEND.name != "cuda":
        raise RuntimeError("the near-axis campaign pins the exact CUDA backend")
    if not near_axis and BACKEND.xp is not np:
        raise RuntimeError("the original pilot pins the CPU backend")
    scene = SimpleNamespace(
        material="hbn", thickness_um=1000, energy_keV=2000, tilt=10, azimuth=100, ne=roots
    )
    case = build_case(scene, seed)
    if near_axis:
        case["theta_obs_rad"] = np.deg2rad(15.0)
    args, kwargs = production_call(case, "cuda" if near_axis else CORE)
    _, ordinary_grid, _, direction, groove = _case_geometry(case)
    adapter = select_continuum(case)
    if adapter.descriptor.model != "bremslib" or adapter.route != "coupled":
        raise RuntimeError("expected the coupled BremsLib continuum")
    if ordinary and family:
        raise ValueError("family diagnostics use the fixed pilot grid")
    grid = ordinary_grid if ordinary else pilot_grid()

    start = time.perf_counter()
    trajectories = simulate_trajectories(*args, **kwargs)
    BACKEND.synchronize()
    transport_seconds = time.perf_counter() - start
    if int(trajectories["Ne"]) != roots or any(
        trajectories.get(key) is not None for key in ("cone_split", "cascade", "secondaries")
    ):
        raise RuntimeError("expected the analog, single-track #1618 route")

    start = time.perf_counter()
    proxy_rows = (
        {k: BACKEND.to_cpu(trajectories[k]) for k in ("electron_id", "L_ang", "v_hat")}
        if near_axis and proxy
        else trajectories
    )
    proxies = path_proxies(proxy_rows, direction, roots) if proxy else None
    proxy_seconds = time.perf_counter() - start

    def score(nodes, weights=None):
        return _brem_wide_from_segments(
            trajectories,
            nodes,
            case,
            direction,
            case.get("abs_layers"),
            groove,
            roots,
            electron_band_weights=weights,
        )

    audit = {}
    start = time.perf_counter()
    if near_axis and fine:
        from pyrite.montecarlo.spectrum._brem_fp64_fused import fp64_fused_observe

        with fp64_fused_observe() as audit:
            density = BACKEND.to_cpu(score(grid))
    else:
        density = score(grid) if fine else None
    production_seconds = time.perf_counter() - start
    family_scores = []
    start = time.perf_counter()
    if family:
        for index, weights in enumerate(fixed_band_weights(grid)):
            first = index * (NODES_PER_BIN - 1)
            band = slice(first, first + NODES_PER_BIN)
            nodes = grid[band]
            values = BACKEND.to_cpu(score(nodes, weights))
            np.testing.assert_allclose(
                values.mean(), weights @ density[band], rtol=3e-6 if near_axis else 1e-9, atol=0
            )
            family_scores.append(values)
    diagnostic_seconds = time.perf_counter() - start
    return {
        "seed": seed,
        "proxies": proxies,
        "scores": np.column_stack(family_scores) if family else None,
        "density": density,
        "ordinary_grid": ordinary_grid if ordinary else None,
        "transport_seconds": transport_seconds,
        "proxy_seconds": proxy_seconds,
        "production_seconds": production_seconds,
        "diagnostic_seconds": diagnostic_seconds,
        "table_identity": json.dumps(trajectories["radiative"]["bremslib_tables"]),
        "fused_audit": json.dumps(audit),
    }


def coefficients(scores, proxies):
    """Fit a separate scalar slope for each (proxy, bin), with a free intercept."""
    centered_scores = scores - scores.mean(axis=0)
    centered_proxies = proxies - proxies.mean(axis=0)
    spread = np.sum(centered_proxies**2, axis=0)[:, None]
    cov = centered_proxies.T @ centered_scores
    return np.divide(cov, spread, out=np.zeros_like(cov), where=spread > 0)


def estimate(fine, paired_proxy, independent_proxy, beta):
    """Return continuum mean and its two conditional variance contributions.

    Input rows are whole independent roots. The fine and paired proxy rows
    share a root in the same order. The independent proxy sample shares no
    roots with either the paired sample or the frozen coefficient fit. The
    result follows from linearity and variance of independent sample means.
    With beta = 0 the ordinary fine mean and its variance are recovered.

    Validation: bremslib-path-control-variate
    """
    if fine.shape != paired_proxy.shape or fine.shape[1:] != independent_proxy.shape[1:]:
        raise ValueError("the two samples must use the same continuum columns")
    if min(len(fine), len(independent_proxy)) < 2:
        raise ValueError("each evaluation sample must contain at least two roots")
    residual = fine - beta * paired_proxy
    cheap = beta * independent_proxy
    return (
        residual.mean(axis=0) + cheap.mean(axis=0),
        residual.var(axis=0, ddof=1) / len(residual),
        cheap.var(axis=0, ddof=1) / len(cheap),
    )


def summarize(scores, proxies, beta):
    """Evaluate one frozen slope matrix on complete, held-out families."""
    centered_y = scores - scores.mean(axis=0)
    centered_z = proxies - proxies.mean(axis=0)
    residual = centered_y[:, None, :] - centered_z[:, :, None] * beta
    var_y = scores.var(axis=0, ddof=1)
    var_z = proxies.var(axis=0, ddof=1)
    residual_var = residual.var(axis=0, ddof=1)
    rho = coefficients(scores, proxies) * np.sqrt(var_z[:, None])
    rho = np.divide(rho, np.sqrt(var_y), out=np.zeros_like(rho), where=var_y > 0)
    return {
        "mean": scores.mean(axis=0),
        "variance": var_y,
        "proxy_variance": var_z,
        "top_share": np.divide(
            scores.max(axis=0),
            scores.sum(axis=0),
            out=np.zeros(scores.shape[1]),
            where=scores.sum(axis=0) > 0,
        ),
        "rho": rho,
        "residual_variance": residual_var,
        "residual_fourth_moment": np.mean(residual**4, axis=0),
        "largest_centered_residual": np.max(np.abs(residual), axis=0),
    }


def read_capture(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def analyze(train, heldout):
    captures = [*train, *heldout]
    if len({int(row["seed"]) for row in captures}) != len(captures):
        raise ValueError("training and held-out captures must use unique seeds")
    for key in ("table_identity", "revision", "host"):
        if len({str(row[key]) for row in captures}) != 1:
            raise ValueError(f"mixed {key} across captures")

    def population(rows):
        scores = np.concatenate([row["scores"] for row in rows])
        proxies = np.concatenate([row["proxies"] for row in rows])
        return np.column_stack((scores.sum(axis=1), scores)), proxies

    train_y, train_z = population(train)
    y, z = population(heldout)
    beta = coefficients(train_y, train_z)
    result = summarize(y, z, beta)
    timings = {
        field: [float(row[field]) for row in heldout]
        for field in (
            "transport_seconds",
            "proxy_seconds",
            "production_seconds",
            "diagnostic_seconds",
        )
    }
    return {
        "edges_eV": EDGES_EV.tolist(),
        "columns": [
            "all",
            *[f"{lo}-{hi} eV" for lo, hi in zip(EDGES_EV[:-1], EDGES_EV[1:], strict=True)],
        ],
        "proxies": PROXIES,
        "training_roots": train_y.shape[0],
        "heldout_roots": y.shape[0],
        "beta": beta.tolist(),
        "timings_s": timings,
        **{k: v.tolist() for k, v in result.items()},
    }


def run_arm(plan, repeat, arm, output):
    fine_seed = plan["first_fine_seed"] + repeat
    ordinary = plan.get("grid") == "ordinary"
    start = time.perf_counter()
    if arm == "baseline":
        fine = run_seed(fine_seed, plan["fine_roots"], family=False, proxy=False, ordinary=ordinary)
        result = band_means(fine["density"], fine["ordinary_grid"])
        cheap = None
    else:
        fine = run_seed(fine_seed, plan["fine_roots"], family=False, ordinary=ordinary)
        cheap = run_seed(
            plan["first_cheap_seed"] + repeat, plan["cheap_roots"], family=False, fine=False
        )
        proxy_index = PROXIES.index(plan["proxy"])
        proxy_difference = (
            cheap["proxies"][:, proxy_index].mean() - fine["proxies"][:, proxy_index].mean()
        )
        result = (
            band_means(fine["density"], fine["ordinary_grid"])
            + np.asarray(plan["beta"]) * proxy_difference
        )
    stages = {"fine": phase_times(fine)}
    if cheap is not None:
        if cheap["table_identity"] != fine["table_identity"]:
            raise ValueError("fine and independent transports used different BremsLib tables")
        stages["cheap"] = phase_times(cheap)
    if fine["table_identity"] != plan["table_identity"]:
        raise ValueError("confirmation used different BremsLib tables from training")
    with output.open("x") as handle:
        json.dump({"estimate": result.tolist(), "stage_seconds": stages}, handle, allow_nan=False)
    return time.perf_counter() - start


def phase_times(row):
    return {
        field: row[field] for field in ("transport_seconds", "proxy_seconds", "production_seconds")
    }


def confirm(plan, output):
    count = plan["repeats"]
    fine = range(plan["first_fine_seed"], plan["first_fine_seed"] + count)
    cheap = range(plan["first_cheap_seed"], plan["first_cheap_seed"] + count)
    screening = set(plan["screening_seeds"])
    if (
        count < 2
        or min(fine.start, cheap.start) < 1
        or set(fine).intersection(cheap)
        or screening.intersection((*fine, *cheap))
        or not 2 <= plan["fine_roots"] < plan["cheap_roots"]
        or np.shape(plan["beta"]) != EDGES_EV.shape
        or not np.all(np.isfinite(plan["beta"]))
        or plan["proxy"] not in PROXIES
        or plan.get("grid", "fixed") not in {"fixed", "ordinary"}
    ):
        raise ValueError("invalid independent confirmation design")
    output.mkdir(parents=True, exist_ok=False)
    run_seed(0, plan["fine_roots"], family=False, ordinary=plan.get("grid") == "ordinary")
    wall = []
    for repeat in range(count):
        arms = ("baseline", "corrected")
        if repeat % 2:
            arms = arms[::-1]
        timing = {arm: run_arm(plan, repeat, arm, output / f"{repeat}-{arm}.json") for arm in arms}
        wall.append(timing)
        print(repeat, timing, flush=True)
    (output / "wall.json").write_text(json.dumps(wall, indent=2) + "\n")


def near_axis_capture(seed, roots, cheap_seed, cheap_roots):
    """Capture complete primary arrays. Warm cost shares the same fine pass across arms."""
    start = time.perf_counter()
    cheap = run_seed(cheap_seed, cheap_roots, family=False, fine=False, near_axis=True)
    cheap_wall = time.perf_counter() - start
    start = time.perf_counter()
    fine = run_seed(seed, roots, near_axis=True)
    fine_wall = time.perf_counter() - start - fine["diagnostic_seconds"]
    if cheap["table_identity"] != fine["table_identity"]:
        raise ValueError("independent and fine samples used different BremsLib tables")
    return {
        **fine,
        "cheap_seed": cheap_seed,
        "cheap_proxies": cheap["proxies"],
        "cheap_wall": cheap_wall,
        "fine_wall": fine_wall,
    }


def write_capture(payload, dest, revision):
    pending = dest.with_suffix(".partial")
    with pending.open("xb") as handle:
        payload.pop("ordinary_grid")
        np.savez_compressed(handle, revision=revision, host=platform.node(), **payload)
    pending.rename(dest)
    print(dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--seeds", nargs="+", type=int, required=True)
    capture.add_argument("--roots", type=int, required=True)
    capture.add_argument("--revision", required=True)
    capture.add_argument("--near-axis", action="store_true")
    capture.add_argument("--cheap-seed-offset", type=int, default=100_000)
    capture.add_argument("--cheap-ratio", type=int, default=2)
    capture.add_argument("--out", type=Path, required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("--train", nargs="+", type=Path, required=True)
    analysis.add_argument("--heldout", nargs="+", type=Path, required=True)
    confirmation = sub.add_parser("confirm")
    confirmation.add_argument("--plan", type=Path, required=True)
    confirmation.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "confirm":
        confirm(json.loads(args.plan.read_text()), args.out)
        return
    if args.mode == "analyze":
        print(
            json.dumps(
                analyze(list(map(read_capture, args.train)), list(map(read_capture, args.heldout))),
                indent=2,
                allow_nan=False,
            )
        )
        return
    if args.roots < 2 or min(args.seeds) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("use at least two roots and unique positive seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        if (args.out / f"{seed}.npz").exists():
            parser.error(f"capture already exists for seed {seed}")
    if args.near_axis:
        cheap_seeds = {seed + args.cheap_seed_offset for seed in args.seeds}
        if args.cheap_ratio < 2 or min(cheap_seeds) < 1 or cheap_seeds.intersection(args.seeds):
            parser.error("use disjoint fine and cheap seeds and a cheap ratio of at least two")
        near_axis_capture(0, args.roots, 1, args.roots * args.cheap_ratio)
    else:
        run_seed(0, args.roots, family=False)  # Excluded production-path warmup.
    for seed in args.seeds:
        payload = (
            near_axis_capture(
                seed, args.roots, seed + args.cheap_seed_offset, args.roots * args.cheap_ratio
            )
            if args.near_axis
            else run_seed(seed, args.roots)
        )
        write_capture(payload, args.out / f"{seed}.npz", args.revision)


if __name__ == "__main__":
    main()
