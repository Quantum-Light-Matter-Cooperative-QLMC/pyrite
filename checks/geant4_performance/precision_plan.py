"""Freeze the #821 time-to-precision run plan from variance-pilot evidence.

#510's headline metric is ``T(eps)``: the warm wall time at which every
headline observable of a set meets its target relative standard error, each
arm running the history count it needs. This script reads fixed-history pilot
samples (``run.sbatch``/``pilot*.sbatch`` evidence), estimates the
per-primary coefficient of variation ``CV = sd / mean`` of every observable
for each engine arm, and predicts

    N(eps) = ceil(m (CV / eps)^2)

per (scene, arm, set, target), the largest over the set's headline
observables binding; ``m`` is ``--variance-margin`` (default 1). Re-planning
from held-out evidence with ``m > 1`` (#1041 v3) sizes the runs so a run at
its plan lands below the target instead of on it. Headline membership, sets and targets are frozen in
``scenes.json`` ``precision``. Predicted warm time scales the pilot's warm
seconds per primary; items above ``--max-run-s`` are kept as ``over-budget``
and never run, so they stay explicit unmet targets. The predicted counts are
an input to held-out timed runs (``precision.sbatch``), never a reported time.

``--drop-config`` and ``--only-at CONFIG=EPS`` record a trim in the plan
instead of a hand edit. ``--tail-histories N`` adds one run of at least ``N``
histories per scene for every continuous-estimator configuration, unless a
planned run already has that many: ``analyze.py`` needs ``N >= 50 000`` scores
for a tail slope.

    pixi run python checks/geant4_performance/precision_plan.py evidence/run/2835 \\
        evidence/pilot3/2864 --output precision-plan.json
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze import GE10, config_name, geant4_angular_in_samples, load

HERE = Path(__file__).resolve().parent
BANDS_LOWER_KEV = {"photons_10_50keV": 10, "photons_50_100keV": 50, "photons_ge100keV": 100}
FRACTIONS = ("transmitted", "backscattered", "stopped")


def arm_of(rec):
    """Engine arm: Geant4 thread counts share a population, so pool them."""
    name = config_name(rec)
    if name.startswith("geant4"):
        return "geant4"
    return "pyrite-continuous" if "continuous" in name else "pyrite-discrete"


def observables(scores):
    out = dict(scores)
    if GE10[0] in scores:
        out["photons_ge10keV"] = sum(scores[k] for k in GE10)
    return out


def diagnostic_reason(name, means, scene, floor):
    """Why ``name`` is only a diagnostic for ``scene``; ``None`` for a headline observable."""
    if name in BANDS_LOWER_KEV and BANDS_LOWER_KEV[name] >= scene["energy_keV"]:
        return "band at or above the beam energy"
    if name in FRACTIONS and means[name] < floor["fraction_mean"]:
        return f"fraction {means[name]:.3g} below {floor['fraction_mean']}"
    if name == "transmitted_energy_keV" and means["transmitted"] < floor["fraction_mean"]:
        return "transmission unresolved"
    if name.startswith("photons") and means[name] < floor["photons_per_primary"]:
        return f"yield {means[name]:.3g} below {floor['photons_per_primary']}"
    return None


def plan(
    samples,
    spec,
    max_run_s,
    include_optional,
    variance_margin=1.0,
    drop=(),
    only_at=None,
    tail_histories=0,
):
    angular = geant4_angular_in_samples(samples)
    precision = spec["precision"]
    only_at = only_at or {}
    scenes = {s["id"]: s for s in spec["scenes"]}
    targets = precision["targets_rse"] + (precision["optional_targets_rse"] * include_optional)
    pooled = defaultdict(list)
    for rec in samples:
        pooled[(rec["scene"]["id"], arm_of(rec))].append(rec)
    items, cvs, missing, seconds_per_primary = [], {}, [], {}
    for scene_id, scene in scenes.items():
        for arm, sets in precision["arm_sets"].items():
            recs = pooled.get((scene_id, arm))
            if not recs:
                missing.append(dict(scene=scene_id, arm=arm))
                continue
            scores = [observables(r["scores"]) for r in recs]
            # Warm seconds per primary from each configuration's largest pilot
            # sample (smallest fixed-cost share).
            largest = {}
            for r in recs:
                if r["histories"] >= largest.get(config_name(r), {"histories": 0})["histories"]:
                    largest[config_name(r)] = r
            per_primary = {
                c: r["timings_s"]["warm_request"] / r["histories"] for c, r in largest.items()
            }
            seconds_per_primary.update({(scene_id, c): t for c, t in per_primary.items()})
            for name_set in sets:
                for name in precision["sets"][name_set]:
                    v = np.concatenate([s[name] for s in scores]).astype(float)
                    mean = float(v.mean())
                    cv = float(v.std(ddof=1) / mean) if mean > 0 else math.inf
                    cvs[(scene_id, arm, name)] = dict(mean=mean, cv=cv, n=int(v.size))
            means = {k[2]: c["mean"] for k, c in cvs.items() if k[:2] == (scene_id, arm)}
            if "transmitted" not in means:
                means["transmitted"] = float(
                    np.concatenate([s["transmitted"] for s in scores]).mean()
                )
            for name_set in sets:
                heads = {
                    name: diagnostic_reason(name, means, scene, precision["headline_floor"])
                    for name in precision["sets"][name_set]
                }
                for eps in targets:
                    need = {
                        name: max(
                            precision["min_histories"],
                            math.ceil(
                                variance_margin * (cvs[(scene_id, arm, name)]["cv"] / eps) ** 2
                            ),
                        )
                        for name, why in heads.items()
                        if why is None and math.isfinite(cvs[(scene_id, arm, name)]["cv"])
                    }
                    if not need and all(why for why in heads.values()):
                        continue  # every observable is a diagnostic: no headline set
                    # A headline observable with zero pilot yield has no CV:
                    # the cell stays explicit as unplannable, never silently dropped.
                    binding = max(need, key=need.get) if need else None
                    n = need[binding] if need else None
                    for config, spp in sorted(per_primary.items()):
                        if config in drop or only_at.get(config, eps) != eps:
                            continue
                        predicted = n * spp if n else None
                        items.append(
                            dict(
                                scene=scene_id,
                                arm=arm,
                                config=config,
                                set=name_set,
                                target_rse=eps,
                                histories=n,
                                binding=binding,
                                per_observable_histories=need,
                                diagnostics={k: w for k, w in heads.items() if w},
                                predicted_warm_s=predicted,
                                status=(
                                    "unplannable"
                                    if predicted is None
                                    else "planned"
                                    if predicted <= max_run_s
                                    else "over-budget"
                                ),
                            )
                        )
    runs = sorted(
        {(i["scene"], i["config"], i["histories"]) for i in items if i["status"] == "planned"}
    )
    tail = []
    if tail_histories:
        for scene_id, config in sorted({(s, c) for s, c, _ in runs if "continuous" in c}):
            if max(n for s, c, n in runs if (s, c) == (scene_id, config)) < tail_histories:
                tail.append((scene_id, config, tail_histories))
        runs = sorted(runs + tail)
    return dict(
        schema="pyrite.geant4-performance.precision-plan.v1",
        **({"geant4_brem_angular": angular} if angular == "2bs" else {}),
        pilot=sorted({r["path"] for r in samples}),
        targets_rse=targets,
        max_run_s=max_run_s,
        variance_margin=variance_margin,
        trim=dict(drop=sorted(drop), only_at=only_at),
        tail_runs=[dict(scene=s, config=c, histories=n) for s, c, n in tail],
        # A zero-mean observable has no CV; strict JSON records it as null.
        cv={
            "|".join(k): v | {"cv": v["cv"] if math.isfinite(v["cv"]) else None}
            for k, v in cvs.items()
        },
        items=items,
        missing_pilot=missing,
        runs=[dict(scene=s, config=c, histories=n) for s, c, n in runs],
        predicted_total_warm_s=sum(n * seconds_per_primary[(s, c)] for s, c, n in runs),
    )


def median_cv(cvs, name):
    """Median finite CV of ``name`` over scenes and arms; ``None`` when none is finite."""
    finite = [c["cv"] for k, c in cvs.items() if k.endswith("|" + name) and c["cv"] is not None]
    return statistics.median(finite) if finite else None


def spectral_plan(specification, evidence):
    from pyrite.perf._spectral_resources import BASELINE_D, plan_spectral_resources
    from pyrite.perf.precision import freeze_spectral_core

    options = dict(specification["options"])
    options["targets"] = dict(BASELINE_D, **options.get("targets", {}))
    core = freeze_spectral_core(
        [rec for rec in evidence if rec["status"] == "ok"], **specification["core"]
    )
    return plan_spectral_resources(
        evidence,
        core,
        options,
        specification["timings"],
        specification.get("comparisons", ()),
    )


def _adapter_shard(path, population, planned):
    from pyrite.perf._spectral_primary import geant4_seed, pyrite_seed

    run = json.loads(path.read_text())
    binding = run["primary_evidence"]
    shard_id = binding["shard"]
    shard = planned.get(shard_id)
    if (
        shard is None
        or binding["population_sha256"] != population["sha256"]
        or binding["namespace"] != population["namespace"]
        or run["purpose"] != population["role"]
    ):
        raise ValueError(f"{path}: adapter record does not match the frozen population")
    artifact = Path(binding["path"])
    if artifact.name != str(artifact):
        raise ValueError(f"{path}: primary evidence must be a sibling file")
    payload = path.with_name(artifact.name).read_bytes()
    if hashlib.sha256(payload).hexdigest() != binding["sha256"]:
        raise ValueError(f"{path}: primary evidence file digest differs")
    evidence = json.loads(payload)
    if evidence["shard"] != shard_id:
        raise ValueError(f"{path}: primary evidence has a different shard ID")
    key = population["namespace"], shard["stream"]
    if run["schema"] == "pyrite.geant4-performance.spectral-shard.v1":
        recorded = run["shard"]
        actual = (
            run["request_sha256"],
            recorded["first_primary"],
            recorded["histories"],
            recorded["seed"],
        )
        expected = (population["scene"], shard["start"], shard["count"], geant4_seed(*key))
        engine = "geant4"
    elif run["schema"] == "pyrite.geant4-performance.forward-sample.v1" and run["engine"] in (
        "pyrite-cpu",
        "pyrite-cuda",
    ):
        actual = (run["forward_request"]["request_sha256"], run["histories"], run["seed"])
        expected = (population["scene"], shard["count"], pyrite_seed(*key))
        engine = "pyrite"
    else:
        raise ValueError(f"{path}: unsupported spectral adapter record")
    arm = population["arm"]
    if actual != expected or (arm in ("geant4", "pyrite") and arm != engine):
        raise ValueError(f"{path}: adapter scene, arm, range, count or seed differs")
    return engine, run, evidence


def _warm_shard(run, engine):
    from pyrite._util.hashing import canonical_json_digest
    from pyrite.perf._convergence_resources import _integer, _positive
    from pyrite.perf._spectral_resources import warm_request_boundary

    boundary = warm_request_boundary(engine)
    if run.get("timing_boundary") != boundary or not run["warmup_histories"]:
        raise ValueError("adapter record has no eligible warm shard interval")
    elapsed = _positive(run["timings_s"]["warm_request"], "warm shard seconds")
    if engine == "geant4":
        identity = [run[key] for key in ("executable_sha256", "threads", "source_cotally")]
        host_kib = run["memory"]["peak_rss_kib"]
        device = 0
    else:
        identity = [
            run[key]
            for key in ("device", "controls", "table_audit", "forward_pool", "cone_scoring")
        ]
        identity.extend(run.get(key) for key in ("block", "block_rows", "tables", "environment"))
        host_kib = run["peak_rss_kib"]
        device = 0
        if run["engine"] == "pyrite-cuda":
            device = _integer(run["vram_telemetry"]["peak_device_used_bytes"], "CUDA peak bytes")
    # Preserve the digest for archived runs. New pinned runs can additionally
    # identify the staged deployment and the measured resource layout.
    if "runtime_provenance" in run:
        identity.append(run["runtime_provenance"])
    return (
        elapsed,
        _integer(host_kib, "peak RSS KiB") * 1024,
        device,
        canonical_json_digest([engine, identity]),
    )


def assemble_spectral_population(population_path, paths):
    """Admit the adapter records and assemble evidence for the population's role."""
    from pyrite.perf._spectral_primary import _open, admit_populations, merge_population
    from pyrite.perf._spectral_resources import warm_request_boundary

    population = json.loads(population_path.read_text())
    _open(population)
    planned = {shard["id"]: shard for shard in population["shards"]}
    records = [_adapter_shard(path, population, planned) for path in paths]
    engines, runs, shards = zip(*records, strict=True)
    engine = engines[0]
    if len({run["engine"] for run in runs}) != 1:
        raise ValueError("spectral population has mixed adapters")
    admit_populations(population, engine=engine)
    evidence = merge_population(population, shards)
    role = population["role"]
    if role not in ("profiling", "confirmation"):
        return evidence
    elapsed, rss, device, digests = zip(*(_warm_shard(run, engine) for run in runs), strict=True)
    if len(set(digests)) != 1:
        raise ValueError("warm shards changed adapter runtime configuration")
    timing = dict(
        elapsed_s=math.fsum(elapsed),
        timing_boundary=warm_request_boundary(engine),
        runtime_sha256=digests[0],
        peak_memory_bytes=max(rss),
        peak_device_bytes=max(device),
    )
    if role == "confirmation":
        return dict(evidence=evidence, **timing)
    return dict(
        id=population["sha256"],
        status="ok",
        population=population,
        n=evidence["moments"]["n"],
        **timing,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", nargs="+", type=Path)
    parser.add_argument("--max-run-s", type=float, default=3600.0, help="per-run warm budget")
    parser.add_argument("--optional", action="store_true", help="include optional targets")
    parser.add_argument("--variance-margin", type=float, default=1.0, help="factor on every N(eps)")
    parser.add_argument("--drop-config", action="append", default=[], metavar="CONFIG")
    parser.add_argument(
        "--only-at",
        action="append",
        default=[],
        metavar="CONFIG=EPS",
        help="plan CONFIG at EPS only",
    )
    parser.add_argument(
        "--tail-histories", type=int, default=0, help="continuous-arm tail run size (0: none)"
    )
    parser.add_argument("--protocol-version", type=int, default=2)
    spectral = parser.add_mutually_exclusive_group()
    spectral.add_argument("--spectral", type=Path, help="forward spectral planning specification")
    spectral.add_argument(
        "--assemble-spectral",
        type=Path,
        metavar="POPULATION",
        help="admit adapter JSON shard records for one frozen spectral population",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.spectral or args.assemble_spectral:
        try:
            if args.assemble_spectral:
                result = assemble_spectral_population(args.assemble_spectral, args.evidence)
            else:
                result = spectral_plan(
                    json.loads(args.spectral.read_text()),
                    [json.loads(path.read_text()) for path in args.evidence],
                )
        except (KeyError, OSError, TypeError, ValueError) as error:
            parser.error(str(error))
        output = json.dumps(result, indent=1, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(output)
        else:
            print(output, end="")
        return
    spec = json.loads((HERE / "scenes.json").read_text())
    only_at = {c: float(e) for c, e in (x.split("=") for x in args.only_at)}
    result = plan(
        load(args.evidence),
        spec,
        args.max_run_s,
        args.optional,
        variance_margin=args.variance_margin,
        drop=set(args.drop_config),
        only_at=only_at,
        tail_histories=args.tail_histories,
    )
    result["protocol_version"] = args.protocol_version
    if args.output:
        args.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    print("| scene | config | set | eps | N | binding | predicted warm s | status |")
    print("|---|---|---|---|---|---|---|---|")
    for i in result["items"]:
        print(
            f"| {i['scene']} | {i['config']} | {i['set']} | {i['target_rse']:g} | "
            f"{i['histories']} | {i['binding']} | {i['predicted_warm_s'] or 0:.0f} | {i['status']} |"
        )
    print(
        f"\nruns: {len(result['runs'])}, predicted warm total "
        f"{result['predicted_total_warm_s'] / 3600:.1f} h (x{len(spec['precision']['held_out_seeds'])} seeds)"
    )
    if result["missing_pilot"]:
        print("missing pilot:", json.dumps(result["missing_pilot"]))
    names = sorted({k.split("|")[2] for k in result["cv"]})
    print("median CV by observable:", json.dumps({n: median_cv(result["cv"], n) for n in names}))


if __name__ == "__main__":
    main()
