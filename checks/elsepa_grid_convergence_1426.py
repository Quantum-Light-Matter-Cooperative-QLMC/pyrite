"""ELSEPA energy-grid convergence: interpolated native/L1/L2 laws against fresh L3 nodes.

For each production table of the #1041 refinement plan (Si free-atom, Si
muffin-tin, W free-atom) and each nested refinement level, evaluate the
transport sampler's energy interpolation (log-log ``sigma_el``; angular
quantiles linear in ``ln E``, ``_sample_cos_theta_elsepa``) at every L3 node
that is not a node of the coarser grid, and compare with that node's freshly
generated ELSEPA law. Reported per node, relative to the fresh law:
``sigma_el``, ``sigma_1 = sigma_el*2<mu>``, ``sigma_2 = sigma_el*6<mu(1-mu)>``
and the Wasserstein-1 quantile distance over ``<mu>``, with
``mu = (1 - cos theta)/2`` on the sampler's piecewise-linear angular density.
Both the linear quantile mix (production until #1426) and the geometric
mix (``ln Q`` linear in ``ln E``, production since #1426) are reported.

``--release-sweep`` instead runs a skip-one test on every pinned electron and
positron production table, which has no refined truth: each interior node is
predicted from its neighbours two nodes apart (twice the native spacing) by
both mixes and compared with the node itself.

Run: pixi run python checks/elsepa_grid_convergence_1426.py \
    --evidence ~/dev/pyrite-benches/issue-1041 --output <path.json>
     pixi run python checks/elsepa_grid_convergence_1426.py --release-sweep --output <path.json>
The refinement mode needs the installed production tables and the #1041 raw
evidence archive (``SHA256SUMS.all``); both modes fail closed on missing tables
or mismatched keys and digests. Deterministic; one CPU process. No verdict is
gated.
Validation: elsepa-elastic-sampling
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from pyrite.validation._elsepa_interpolation import _moments, _normalized_row, _quantile
from pyrite.xsgen.store import require

PLAN = Path(__file__).parent / "geant4_performance" / "elsepa-refinement-plan-v1.json"
LABELS = {
    "240a6150bdcf027eac2d9c13171f33776cc96556c258ab8277342d9b83dad860": "Si free-atom",
    "47fa2c31dd413cb42b6569105e85862d1a141b35be26d54d8e5a679b8765d1be": "Si muffin-tin",
    "016589c75e4b80a0737fedab58d71817c45159b6f5b18c9216ab335b9a38dd63": "W free-atom",
}
BANDS_EV = ((1e2, 1e4), (1e4, 1e5), (1e5, 1e6), (1e6, 3e6), (3e6, 1e8 * (1 + 1e-9)))
METRICS = ("sigma_el", "sigma_1", "sigma_2", "w1_over_mean_mu")
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(8)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _refined_tables(evidence, plan):
    """Return ``{baseline_key: {level: (arrays, npz_sha256)}}`` from the archive."""
    out = {}
    for request in plan["requests"]:
        matches = sorted(evidence.glob(f"*/*/*/tables/{request['key']}.npz"))
        if not matches:
            raise FileNotFoundError(f"refined table {request['key']} not in {evidence}")
        digests = {_sha256(path) for path in matches}
        if len(digests) != 1:
            raise ValueError(f"archived copies of {request['key']} differ")
        arrays = dict(np.load(matches[0]))
        if arrays["energy_eV"].size != request["energy_nodes"]:
            raise ValueError(f"{request['key']}: energy node count differs from the plan")
        out.setdefault(request["baseline_key"], {})[request["level"]] = (arrays, digests.pop())
    return out


def _law(arrays, row):
    return _normalized_row(arrays["mu"], arrays["dcs_cm2_sr"][row])


def _quadrature(laws):
    """Gauss nodes on the union of CDF breakpoints, where every quantile is smooth."""
    u = np.unique(np.concatenate([cdf for _, cdf in laws]))
    lo, hi = u[:-1, None], u[1:, None]
    return ((lo + hi) / 2 + (hi - lo) / 2 * GAUSS_X).ravel(), ((hi - lo) / 2 * GAUSS_W).ravel()


def _node_errors(coarse, truth, row, j, f, geometric):
    mu = truth["mu"]
    laws = (_law(coarse, row), _law(coarse, row + 1), _law(truth, j))
    u, w = _quadrature(laws)
    q0, q1, qt = (_quantile(mu, pdf, cdf, u) for pdf, cdf in laws)
    if geometric:
        floor = np.finfo(np.float64).tiny
        qi = np.exp((1 - f) * np.log(np.maximum(q0, floor)) + f * np.log(np.maximum(q1, floor)))
    else:
        qi = (1 - f) * q0 + f * q1
    m1, m2 = (w * qi).sum(), (w * qi * qi).sum()
    t1, t2 = _moments(mu, laws[2][0])
    log_sigma = np.log(coarse["total_elastic_cm2"][row : row + 2])
    sigma = np.exp((1 - f) * log_sigma[0] + f * log_sigma[1])
    ratio = sigma / truth["total_elastic_cm2"][j]
    return (
        ratio - 1,
        ratio * m1 / t1 - 1,
        ratio * (m1 - m2) / (t1 - t2) - 1,
        (w * np.abs(qi - qt)).sum() / t1,
    )


def compare(coarse, truth, *, geometric=False):
    """Rows ``(E_eV, *METRICS)`` at truth nodes strictly inside coarse intervals."""
    log_coarse = np.log(coarse["energy_eV"])
    rows = []
    for j, log_e in enumerate(np.log(truth["energy_eV"])):
        row = int(
            np.clip(np.searchsorted(log_coarse, log_e, side="right") - 1, 0, log_coarse.size - 2)
        )
        f = (log_e - log_coarse[row]) / (log_coarse[row + 1] - log_coarse[row])
        if f <= 0.0 or f >= 1.0 or np.isclose(f, 0.0) or np.isclose(f, 1.0):
            continue
        rows.append((truth["energy_eV"][j], *_node_errors(coarse, truth, row, j, f, geometric)))
    return np.asarray(rows)


def skip_one(arrays, *, geometric=False):
    """``compare`` of each interior node against its neighbours two nodes apart."""
    rows = []
    for parity in (0, 1):
        coarse = dict(arrays)
        for name in ("energy_eV", "total_elastic_cm2", "dcs_cm2_sr"):
            coarse[name] = arrays[name][parity::2]
        rows.append(compare(coarse, arrays, geometric=geometric))
    rows = np.concatenate(rows)
    return rows[np.argsort(rows[:, 0])]


def release_sweep():
    from pyrite.xsgen.elsepa.release import load_release_index

    started = time.perf_counter()
    result = {
        "schema": "pyrite.elsepa-release-skip-one.v1",
        "issue": 1426,
        "spacing": "twice native (skip-one)",
        "projectiles": {},
    }
    for species in ("electron", "positron"):
        release = load_release_index(projectile=species)
        if release is None:
            raise ValueError(f"missing {species} release index")
        tables = {}
        for entry in release.tables:
            stored = require(entry.key)
            if stored.digest != entry.manifest_sha256:
                raise ValueError(f"{species} {entry.label}: release manifest digest differs")
            arrays = stored.arrays()
            tables[entry.label] = {
                "key": entry.key,
                "linear": _summary(skip_one(arrays)),
                "geometric": _summary(skip_one(arrays, geometric=True)),
            }
        result["projectiles"][species] = {
            "release_archive_sha256": release.archive_sha256,
            "tables": tables,
        }
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def _band_max(summary, metric, low_eV):
    """Largest ``max_abs`` of ``metric`` over bands starting at or above ``low_eV``."""
    values = [
        band["max_abs"][metric]
        for name, band in summary["bands"].items()
        if float(name.split("-")[0]) >= low_eV
    ]
    return max(values, default=0.0)


def _print_release(result):
    for species, data in result["projectiles"].items():
        worse = []
        lin_worst = geo_worst = 0.0
        for label, record in data["tables"].items():
            lin = _band_max(record["linear"], "sigma_1", 1e4)
            geo = _band_max(record["geometric"], "sigma_1", 1e4)
            lin_worst, geo_worst = max(lin_worst, lin), max(geo_worst, geo)
            if geo > lin:
                worse.append(f"{label} ({geo:.2e} > {lin:.2e})")
        print(
            f"{species}: {len(data['tables'])} tables; >=10 keV max|d sigma_1| at 2x spacing "
            f"linear {lin_worst:.2e}, geometric {geo_worst:.2e}"
        )
        print(f"  geometric worse than linear: {', '.join(worse) or 'none'}")


def _summary(rows):
    def stats(sel):
        values = rows[sel, 1:]
        return {
            "nodes": int(sel.sum()),
            "mean": dict(zip(METRICS, values.mean(axis=0).tolist(), strict=True)),
            "max_abs": dict(zip(METRICS, np.abs(values).max(axis=0).tolist(), strict=True)),
            "rms": dict(zip(METRICS, np.sqrt((values**2).mean(axis=0)).tolist(), strict=True)),
        }

    bands = {}
    for lo, hi in BANDS_EV:
        sel = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        if sel.any():
            bands[f"{lo:.0e}-{hi:.0e} eV"] = stats(sel)
    return {"all": stats(np.ones(len(rows), dtype=bool)), "bands": bands}


def _nested(native, refined):
    idx = np.searchsorted(refined["energy_eV"], native["energy_eV"])
    return bool(
        np.array_equal(refined["energy_eV"][idx], native["energy_eV"])
        and np.array_equal(refined["dcs_cm2_sr"][idx], native["dcs_cm2_sr"])
        and np.array_equal(refined["total_elastic_cm2"][idx], native["total_elastic_cm2"])
    )


def analyze(evidence):
    started = time.perf_counter()
    plan = json.loads(PLAN.read_text())
    refined = _refined_tables(evidence, plan)
    result = {
        "schema": "pyrite.elsepa-grid-convergence.v1",
        "issue": 1426,
        "plan_sha256": _sha256(PLAN),
        "reference_level": 3,
        "metrics": "relative to the fresh L3 law; w1 is Wasserstein-1 in mu over <mu>",
        "tables": {},
    }
    for baseline in plan["baselines"]:
        key = baseline["key"]
        stored = require(key)
        if stored.digest != baseline["manifest_sha256"]:
            raise ValueError(f"{LABELS[key]}: installed manifest digest differs from the plan")
        levels = {0: stored.arrays()} | {lv: a for lv, (a, _) in refined[key].items()}
        truth = levels[3]
        record = {
            "baseline_key": key,
            "manifest_sha256": stored.digest,
            "refined": {
                f"L{lv}": {
                    "npz_sha256": digest,
                    "nodes": int(a["energy_eV"].size),
                    "native_rows_reproduced": _nested(levels[0], a),
                }
                for lv, (a, digest) in sorted(refined[key].items())
            },
            "linear": {},
            "geometric": {},
        }
        for level in (0, 1, 2):
            for scheme in ("linear", "geometric"):
                rows = compare(levels[level], truth, geometric=scheme == "geometric")
                record[scheme][f"L{level}"] = _summary(rows)
                if level == 0:
                    record[scheme]["L0_nodes"] = [[float(f"{v:.5g}") for v in r] for r in rows]
        result["tables"][LABELS[key]] = record
    result["elapsed_seconds"] = time.perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--evidence", type=Path, help="#1041 raw evidence root")
    parser.add_argument("--release-sweep", action="store_true", help="skip-one over releases")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.release_sweep == (args.evidence is not None):
        parser.error("give exactly one of --evidence and --release-sweep")
    if args.release_sweep:
        result = release_sweep()
    else:
        result = analyze(args.evidence.expanduser())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    if args.release_sweep:
        _print_release(result)
        print("elapsed", round(result["elapsed_seconds"], 1), "s")
        return
    for label, record in result["tables"].items():
        for scheme in ("linear", "geometric"):
            for level in ("L0", "L1", "L2"):
                band = record[scheme][level]["bands"].get("1e+04-1e+05 eV")
                worst = record[scheme][level]["all"]["max_abs"]
                print(
                    f"{label:14s} {scheme:9s} {level}: max|d sigma_1| {worst['sigma_1']:.2e}"
                    f"  max|d sigma_el| {worst['sigma_el']:.2e}"
                    f"  10-100 keV mean d sigma_1 {band['mean']['sigma_1']:+.2e}"
                )
    print("elapsed", round(result["elapsed_seconds"], 1), "s")


if __name__ == "__main__":
    main()
