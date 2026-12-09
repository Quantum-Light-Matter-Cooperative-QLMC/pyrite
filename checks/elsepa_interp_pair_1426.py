"""Paired transport response to the ELSEPA energy-interpolation law (#1426).

Reads the per-primary scores (``<scene>-<arm>-s<seed>.npz``) of the #1426
paired job, run at commit ``b2366dc6a`` with its ``pyrite_bench.py
--elsepa-interpolation`` study switch (removed when the geometric mix became
the production law): arms ``lin`` native grid with the then-production
linear quantile mix, ``geo`` native grid with the geometric mix, ``l3`` fresh
L3 grid with the linear mix as the reference, ``l3geo`` L3 with the geometric
mix. Every arm of one scene and seed shares its random numbers, so each
contrast is the per-primary difference. For each scene, observable and
contrast it reports the mean over seeds of the per-seed mean difference and
the seed-to-seed standard error, ``z = mean/se``, and the ``lin``/``geo``
replays at a second block/launch layout, which must reproduce every electron
transport score bitwise. The detector-cone photon scores (``cone_source_*``)
are keyed by launch layout, are not replay-invariant, and are not analysed.

Run: pixi run python checks/elsepa_interp_pair_1426.py RUNS_DIR --output <path.json>
Deterministic reduction of saved scores; no transport. No verdict is gated.
Validation: elsepa-elastic-sampling
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CONTRASTS = (("geo", "lin"), ("l3", "lin"), ("geo", "l3"), ("l3geo", "l3"))
OBSERVABLES = (
    "transmitted",
    "backscattered",
    "transmitted_energy_keV",
    "path_um",
    "photon_keV_ge10keV",
)
NAME = re.compile(r"^(?P<scene>.+)-(?P<arm>lin|geo|l3|l3geo|lin-alt|geo-alt)-s(?P<seed>\d+)\.npz$")


def _runs(directory):
    runs = defaultdict(dict)
    for path in sorted(Path(directory).glob("*.npz")):
        match = NAME.match(path.name)
        if match is None or path.name.endswith(".grid.npz"):
            continue
        runs[(match["scene"], int(match["seed"]))][match["arm"]] = path
    return runs


def _contrast(scores, a, b, observable):
    """Per-seed mean of the per-primary difference ``a - b``."""
    per_seed = []
    for arms in scores:
        x, y = arms[a][observable], arms[b][observable]
        if x.shape != y.shape:
            raise ValueError("paired arms need the same primaries")
        per_seed.append(float(np.mean(x - y)))
    values = np.asarray(per_seed)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else float("nan")
    return {"seeds": int(values.size), "mean": mean, "se": se, "z": mean / se if se > 0 else None}


def analyze(directory):
    runs = _runs(directory)
    digests = {}
    scenes = defaultdict(list)
    audit = []
    for (scene, seed), arms in sorted(runs.items()):
        loaded = {}
        for arm, path in arms.items():
            digests[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as data:
                loaded[arm] = {name: data[name] for name in data.files}
        for base in ("lin", "geo"):
            alt = f"{base}-alt"
            if alt in loaded and base in loaded:
                keys = [k for k in loaded[base] if not k.startswith("cone_source_")]
                same = all(np.array_equal(loaded[base][k], loaded[alt][k]) for k in keys)
                audit.append(
                    {
                        "scene": scene,
                        "seed": seed,
                        "arm": base,
                        "scores": len(keys),
                        "bitwise": same,
                    }
                )
        if all(arm in loaded for arm in ("lin", "geo", "l3", "l3geo")):
            scenes[scene].append(loaded)
    result = {
        "schema": "pyrite.elsepa-interp-pair.v1",
        "issue": 1426,
        "replay_audit": audit,
        "replay_audit_passed": bool(audit) and all(a["bitwise"] for a in audit),
        "scenes": {},
        "scores_sha256": digests,
    }
    for scene, scores in sorted(scenes.items()):
        record = {"seeds": len(scores), "means": {}, "contrasts": {}}
        for observable in OBSERVABLES:
            if observable not in scores[0]["lin"]:
                continue
            record["means"][observable] = {
                arm: float(np.mean([s[arm][observable].mean() for s in scores]))
                for arm in ("lin", "geo", "l3", "l3geo")
            }
            record["contrasts"][observable] = {
                f"{a}-{b}": _contrast(scores, a, b, observable) for a, b in CONTRASTS
            }
        result["scenes"][scene] = record
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs", type=Path, help="directory of <scene>-<arm>-s<seed>.npz scores")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    print("replay audit passed:", result["replay_audit_passed"], len(result["replay_audit"]))
    for scene, record in result["scenes"].items():
        print(f"{scene} ({record['seeds']} seeds)")
        for observable, contrasts in record["contrasts"].items():
            cells = "  ".join(
                f"{name} {c['mean']:+.4g}±{c['se']:.2g}" for name, c in contrasts.items()
            )
            print(f"  {observable:24s} {cells}")


if __name__ == "__main__":
    main()
