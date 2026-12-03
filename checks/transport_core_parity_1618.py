"""CPU lockstep versus per-electron transport parity on one production case (#1618).

Remote only at production statistics. Each task transports one ``(core, seed)``
pair with exactly the ``simulate_trajectories`` call ``run_case`` builds for the
case (captured from the production driver, then replayed with the core pinned),
so physics switches, cutoffs, tables and beam are the production ones. No line
grid is resolved and no CXR is scored: the observables are transport moments,
the path length heading into cones about the detector direction ``n_hat``
(the tail that drives the directional bremsstrahlung and line yields of a
sideways detector) and, with ``--brem-stride``, the production bremsstrahlung
scorer on every ``stride``-th node of the case's brem grid; ``--characteristic``
adds the production characteristic scorer's line area on a 0.5 eV grid over
50-1000 eV (light-element K lines; Kossel gain omitted).

Modes:

* ``run``: tasks for ``--cores`` x ``--seeds`` on ``--workers`` processes, one
  JSON row per task (appended to ``--out`` as JSON lines as each task finishes,
  so a killed job keeps its finished rows and a rerun with the same case
  settings skips them).
* ``summary``: per observable, mean and seed-spread SE per core, the
  per-electron/lockstep ratio with a seed-bootstrap 90 % interval, a delta-method
  z, and the two one-sided test at ``--margin`` (the #1533 +-5 % margin by
  default; equivalence when the 90 % interval lies inside ``1 +- margin``).

Measurement only; the verdict is recorded in ledger ``gpu-transport-core``.

    python checks/transport_core_parity_1618.py run --material hbn \
        --thickness-um 1000 --energy-keV 2000 --ne 1536 --seeds 1000:1512 \
        --workers 8 --out out/parity.jsonl
    python checks/transport_core_parity_1618.py summary out/parity.jsonl
"""

import argparse
import fcntl
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from pathlib import Path

import numpy as np

CORES = ("lockstep", "per-electron")
CONE_COS = (0.0, 0.5, 0.8, 0.9, 0.95)
COUNTS = ("n_transmitted", "n_backscattered", "n_side_exited", "n_cutoff_stopped")
#: Arguments that define a row's case; rows differing in any of them never mix.
CONFIG = (
    "material",
    "thickness_um",
    "energy_keV",
    "tilt",
    "azimuth",
    "ne",
    "brem_stride",
    "characteristic",
)


def build_case(args, seed):
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.sweep import build_cases

    sweep = material_sweep(
        args.material,
        thickness_ang=float(args.thickness_um) * 1e4,
        energy_keV=float(args.energy_keV),
        tilt_deg=float(args.tilt),
        tilt_azim_deg=float(args.azimuth),
    )
    case = dict(build_cases(sweep, n_electrons=int(args.ne), n_electrons_brem=int(args.ne))[0])
    case["seed"] = int(seed)
    return case


class _Captured(Exception):
    pass


def production_call(case, core):
    """The ``(args, kwargs)`` of the transport call ``run_case`` makes for ``case``."""
    from unittest import mock

    import pyrite.montecarlo.runner.case_driver as driver

    seen = {}

    def capture(*a, **kw):
        seen["call"] = (a, kw)
        raise _Captured

    with mock.patch.object(driver, "simulate_trajectories", capture), suppress(_Captured):
        driver.run_case(case, transport_core=core)
    a, kw = seen["call"]
    if kw["transport_core"] != core:
        raise RuntimeError(f"run_case resolved {core!r} to {kw['transport_core']!r}")
    return a, kw


def observe(r, n_hat):
    L = np.asarray(r["L_ang"], dtype=float)
    v = np.asarray(r["v_hat"], dtype=float)
    E = np.asarray(r["E_keV"], dtype=float)
    cos_n = v @ np.asarray(n_hat, dtype=float)
    w = L / L.sum()
    rad = np.asarray(r.get("hard_radiative_k_eV", np.zeros(0)), dtype=float)
    hard = np.asarray(r.get("hard_W_keV", np.zeros(0)), dtype=float)
    row = {
        "path_ang": float(L.sum()),
        "rows": int(L.size),
        "vz_mean": float((w * v[:, 2]).sum()),
        "vz2_mean": float((w * v[:, 2] ** 2).sum()),
        "E_path_mean_keV": float((w * E).sum()),
        "hard_inelastic_n": int((hard > 0).sum()),
        "hard_inelastic_keV": float(hard.sum()),
        "hard_radiative_n": int((rad > 0).sum()),
        "hard_radiative_keV": float(rad.sum()) * 1e-3,
    }
    row.update({k: int(np.asarray(r[k])) for k in COUNTS if k in r})
    row.update({f"path_cos_n_gt_{c:g}": float(L[cos_n > c].sum()) for c in CONE_COS})
    return row


def task(job):
    args, core, seed = job
    from pyrite.montecarlo.runner._case_geometry import _case_geometry
    from pyrite.montecarlo.runner.case_driver import simulate_trajectories

    case = build_case(args, seed)
    a, kw = production_call(case, core)
    _, E_brem, _, n_hat, _ = _case_geometry(case)
    t0 = time.perf_counter()
    r = simulate_trajectories(*a, **kw)
    row = {"core": core, "seed": int(seed), "ne": int(args.ne), "config": case_config(args)}
    row["t_transport_s"] = time.perf_counter() - t0
    row.update(observe(r, n_hat))
    if args.brem_stride:
        from pyrite.montecarlo.runner.emission import _brem_wide_from_segments

        grid = E_brem[:: args.brem_stride]
        brem = _brem_wide_from_segments(r, grid, case, n_hat, case.get("abs_layers"), None, args.ne)
        row["brem"] = float(np.trapezoid(np.asarray(brem, dtype=float), grid))
    if args.characteristic:
        from pyrite.montecarlo.runner.emission import _characteristic_from_segments

        grid = np.arange(50.0, 1000.0, 0.5)  # B/N K lines; line area, not shape
        spec = _characteristic_from_segments(
            r, grid, case, n_hat, case.get("abs_layers"), None, args.ne
        )
        row["characteristic"] = float(np.trapezoid(np.asarray(spec, dtype=float), grid))
    return row


def seeds_from(text):
    if ":" in text:
        lo, hi = (int(x) for x in text.split(":"))
        return list(range(lo, hi))
    return [int(x) for x in text.split(",")]


def case_config(args):
    return {k: getattr(args, k) for k in CONFIG}


def read_rows(path):
    """Rows of the complete lines of ``path``, and that prefix's size in bytes.

    A job killed mid-write leaves a last line without its newline.
    """
    data = path.read_bytes()
    complete = data[: data.rfind(b"\n") + 1]
    return [json.loads(line) for line in complete.splitlines() if line.strip()], len(complete)


def done_keys(path, output, config):
    rows, size = read_rows(path)
    if any(r.get("config") != config for r in rows):
        sys.exit(f"{path} holds rows of other or unrecorded case settings; use a new --out")
    output.truncate(size)  # drop a partial last line before appending
    return {(r["core"], r["seed"]) for r in rows}


def run(args):
    if os.environ.get("PYRITE_MC_TRANSPORT_CORE"):
        # resolve_transport_core lets this pin override the core each task requests.
        sys.exit("unset PYRITE_MC_TRANSPORT_CORE: it overrides the core under test")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as output:
        try:
            fcntl.flock(output, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"{out} already has a running writer")
        run_pending(args, out, output)


def run_pending(args, out, output):
    finished = done_keys(out, output, case_config(args))
    # Seed-major, core order alternating by seed, so a partial run stays paired.
    jobs = [
        (args, core, seed)
        for seed in dict.fromkeys(seeds_from(args.seeds))
        for core in dict.fromkeys(args.cores if seed % 2 == 0 else args.cores[::-1])
        if (core, seed) not in finished
    ]
    print(f"code {os.environ.get('CODE_SHA', 'unknown')}; {len(jobs)} tasks", flush=True)
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(task, job): job[1:] for job in jobs}
        for future in as_completed(futures):
            try:
                row = future.result()
            except Exception as exc:  # keep writing the tasks that did finish
                failed += 1
                print("FAILED", *futures[future], repr(exc), flush=True)
                continue
            output.write(json.dumps(row) + "\n")
            output.flush()
            print(row["core"], row["seed"], f"{row['t_transport_s']:.1f}s", flush=True)
    if failed:
        sys.exit(f"{failed} tasks failed; rerun to retry them")


def _ratio_stats(x, y, rng, n_boot=20000):
    ratio = y.mean() / x.mean()
    se = ratio * np.hypot(
        x.std(ddof=1) / x.mean() / np.sqrt(x.size), y.std(ddof=1) / y.mean() / np.sqrt(y.size)
    )
    boot = rng.choice(y, (n_boot, y.size)).mean(1) / rng.choice(x, (n_boot, x.size)).mean(1)
    lo, hi = np.percentile(boot, [5.0, 95.0])
    return ratio, se, lo, hi


def summary(args):
    rows = [row for p in args.files for row in read_rows(Path(p))[0]]
    # Key names also separate rows written before "config" was recorded.
    signatures = {
        (json.dumps(r.get("config"), sort_keys=True), r["ne"], tuple(sorted(r))) for r in rows
    }
    if len(signatures) > 1:
        sys.exit("summary: the files mix case settings or scored observables")
    if len({(r["core"], r["seed"]) for r in rows}) != len(rows):
        sys.exit("summary: the files contain duplicate core/seed rows")
    by_core = {core: {r["seed"]: r for r in rows if r["core"] == core} for core in CORES}
    seeds = sorted(set(by_core[CORES[0]]) & set(by_core[CORES[1]]))
    if len(seeds) < 3:
        sys.exit("summary needs at least three seeds run on both cores")
    keys = [
        k
        for k in by_core[CORES[1]][seeds[0]]
        if k not in ("core", "seed", "ne", "config") and not k.startswith("t_")
    ]
    rng = np.random.default_rng(0)
    np.seterr(divide="ignore", invalid="ignore")
    print(f"{len(seeds)} paired seeds; margin +-{args.margin:.0%}; per-electron / lockstep")
    print(
        f"{'observable':22s} {'lockstep':>12s} {'per-electron':>12s} {'ratio':>7s} {'90% CI':>17s} {'z':>6s}  TOST"
    )
    for k in keys:
        x = np.array([by_core["lockstep"][s][k] for s in seeds], dtype=float)
        y = np.array([by_core["per-electron"][s][k] for s in seeds], dtype=float)
        if x.mean() == 0.0:
            if y.mean() != 0.0:
                print(f"{k:22s} {0.0:12.5g} {y.mean():12.5g}  undefined ratio (zero lockstep mean)")
            continue
        ratio, se, lo, hi = _ratio_stats(x, y, rng)
        z = (ratio - 1.0) / se if se > 0 else float("nan")
        tost = "equivalent" if 1 - args.margin < lo and hi < 1 + args.margin else "not shown"
        print(
            f"{k:22s} {x.mean():12.5g} {y.mean():12.5g} {ratio:7.4f} [{lo:.4f}, {hi:.4f}] {z:+6.2f}  {tost}"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("run")
    p.add_argument("--material", default="hbn")
    p.add_argument("--thickness-um", type=float, default=1000.0)
    p.add_argument("--energy-keV", type=float, default=2000.0)
    p.add_argument("--tilt", type=float, default=10.0)
    p.add_argument("--azimuth", type=float, default=100.0)
    p.add_argument("--ne", type=int, default=1536)
    p.add_argument("--seeds", default="1000:1064", help="LO:HI (half-open) or a comma list")
    p.add_argument("--cores", type=lambda s: tuple(s.split(",")), default=CORES)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--brem-stride", type=int, default=0, help="score brem on every Nth node; 0 off")
    p.add_argument(
        "--characteristic",
        action="store_true",
        help="score characteristic K-line area on a 0.5 eV grid over 50-1000 eV",
    )
    p.add_argument("--out", required=True)
    s = sub.add_parser("summary")
    s.add_argument("files", nargs="+")
    s.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args(argv)
    run(args) if args.mode == "run" else summary(args)


if __name__ == "__main__":
    main()
