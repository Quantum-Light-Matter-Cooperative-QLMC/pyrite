"""Geant4 side of the #1660 forward spectral contract (#1663).

``run`` lowers one #1660 request (scene, workload A-D, arm, angle, width and
floor) to ``g4bench --workload``, audits what Geant4 actually built (material,
slab, thresholds, processes, models, EM flags, build and thread binding),
checks the streaming tally against the declared primary range and, with
``--raw-audit``, against a direct calculation from bounded raw rows. It
records timing intervals separately: initialization, warm-up, transport (with
per-primary reduction), in-memory worker reduction and serialized output, plus
peak RSS and the fixed per-worker reservation.

With ``--population`` and ``--population-shard``, ``run`` executes one shard
of a frozen #1665 population: the primary range and seed come from the shard
and its (namespace, stream), the purpose must be the population's role, the
population scene must be the resolved request digest, and
the run also writes the sealed ``pyrite.spectral-primary.v1`` shard record
(``<output stem>.primary.json``) for ``merge_population``.

``merge`` combines independent shard records without concatenating raw events
and refuses gaps, overlaps, duplicate shards, reused seeds and digest drift.

Legacy v3 and #1601 records stay with ``geant4_bench.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import geant4_bench
import numpy as np
import spectral_tally
from benchmark_pilot import spectral_runtime_provenance

HERE = Path(__file__).parent
MANIFEST = HERE / "forward-spectral-2bs.json"
G4INT_MAX = 2**31 - 1
MAX_GLOBAL_PRIMARY = 2**52  # top-score IDs travel as float64
PURPOSES = (
    "pilot",
    "tuning",
    "numerical",
    "accuracy-reference",
    "confirmation",
    "profiling",
    "stress-test",
)
TIMING_PURPOSES = ("tuning", "confirmation", "profiling")
GAMMA_REMOVAL = {"Transportation", "phot", "compt", "Rayl", "conv"}


def validate_population(histories: int, warmup: int, first_primary: int) -> None:
    """Geant4 BeamOn and event IDs are signed 32-bit; global IDs must fit float64."""
    if not 1 <= histories <= G4INT_MAX or not 0 <= warmup <= G4INT_MAX:
        raise ValueError(f"histories must be in [1, {G4INT_MAX}] and warmup in [0, {G4INT_MAX}]")
    if first_primary < 0 or first_primary + histories > MAX_GLOBAL_PRIMARY:
        raise ValueError("global primary range must lie in [0, 2**52]")


def source_cotally(workload: str, purpose: str) -> bool:
    """Reference work co-tallies D source and escape; timing runs only the declared request."""
    return workload == "D" and purpose not in TIMING_PURPOSES


def _brem_angular(request):
    # V1 predates explicit angular identity and always used Modified Tsai.
    angular = request["engines"]["geant4"].get("brem_angular", geant4_bench.HISTORICAL_BREM_ANGULAR)
    if angular not in geant4_bench.BREM_ANGULAR_NAMES:
        raise ValueError(f"unsupported Geant4 bremsstrahlung angular generator {angular!r}")
    return angular


def g4bench_command(
    request: dict[str, Any],
    args: argparse.Namespace,
    work: Path,
    cotally: bool,
    *,
    transport_edges_keV: list[float] | None = None,
) -> list[str]:
    """Explicit g4bench arguments for one resolved #1660 request."""
    scene, geometry = request["scene"], request["geometry"]
    if len(scene["composition"]) != 1 or geometry["width_x_mm"] != geometry["width_y_mm"]:
        raise ValueError("g4bench supports single-element square slabs only")
    element = scene["composition"][0]
    workload = request["workload"]
    cmd = [
        str(args.executable.resolve()),
        "--workload",
        workload,
        "--brem-angular",
        _brem_angular(request),
        "--z",
        repr(float(element["atomic_number"])),
        "--a-g-mol",
        repr(float(element["atomic_weight_g_mol"])),
        "--density-g-cm3",
        repr(float(scene["density_g_cm3"])),
        "--thickness-um",
        repr(float(scene["thickness_um"])),
        "--width-mm",
        repr(float(geometry["width_x_mm"])),
        "--energy-kev",
        repr(float(scene["energy_keV"])),
        "--histories",
        str(args.histories),
        "--warmup",
        str(args.warmup),
        "--seed",
        str(args.seed),
        "--threads",
        str(args.threads),
        "--first-primary",
        str(args.first_primary),
        "--batches",
        str(args.batches),
        "--top-k",
        str(args.top_k),
        "--moment-block",
        str(args.moment_block),
        "--output",
        str(work / "rec"),
        "--elastic",
        request["elastic"]["geant4_elastic"],
        "--electron-cutoff-kev",
        repr(float(request["physics"]["electron_tracking_cutoff_keV"])),
    ]
    g4 = request["engines"]["geant4"]
    cmd += ["--bins-per-decade", str(g4["em_table_bins_per_decade"])]
    cmd += ["--step-dr", repr(float(g4["ionization_step_dr_over_range"]))]
    cmd += ["--step-final-um", repr(float(g4["ionization_step_final_range_um"]))]
    if request["elastic"].get("geant4_msc_range_factor") is not None:
        cmd += ["--msc-range-factor", repr(float(request["elastic"]["geant4_msc_range_factor"]))]
    if workload != "A":
        edges = np.asarray(request["fine_edges_keV"], dtype="<f8")
        edges.tofile(work / "edges.f64")
        cmd += ["--edges-file", str(work / "edges.f64")]
        cmd += ["--floor-kev", repr(float(request["score_floor_keV"]))]
        cmd += ["--min-cosine", repr(float(request["acceptance"]["min_cosine"]))]
        cmd += ["--source-cotally", str(int(cotally))]
    else:
        # A scores no photons; a full-range grid keeps the tally layout uniform.
        energy = float(scene["energy_keV"])
        if transport_edges_keV is None:
            edges = np.geomspace(1.0, energy, spectral_tally.FINE + 1)
            edges[-1] = energy
        else:
            # Keep the sealed layout even if geomspace rounds differently on this host.
            edges = np.asarray(transport_edges_keV, dtype=np.float64)
            if (
                edges.shape != (spectral_tally.FINE + 1,)
                or edges[0] != 1.0
                or edges[-1] != energy
                or not np.all(np.diff(edges) > 0)
            ):
                raise ValueError("invalid frozen transport tally edges")
        np.asarray(edges, dtype="<f8").tofile(work / "edges.f64")
        cmd += ["--edges-file", str(work / "edges.f64")]
    if args.raw_audit:
        cmd += ["--raw-photon-capacity", str(args.raw_photon_capacity)]
        cmd += ["--raw-terminal-capacity", str(args.histories)]
    return cmd


def _fields(text: str, tag: str) -> dict[str, str]:
    lines = re.findall(rf"^{tag} (.+)$", text, re.MULTILINE)
    if len(lines) != 1:
        raise RuntimeError(f"missing or duplicate {tag} audit")
    return dict(re.findall(r"(\w+)=(\S+)", lines[0]))


def _audit_brems_split(text: str, request: dict[str, Any]) -> dict[str, float]:
    tag = "G4BENCH_BREM_SPLIT"
    values = {k: float(v) for k, v in _fields(text, tag).items()}
    gamma_cut = values["gamma_cut_keV"]
    model_min = values["model_min_keV"]
    expected = request["engines"]["geant4"]["gamma_production_threshold_keV"]
    if (
        not math.isclose(values["beam_keV"], request["scene"]["energy_keV"])
        or not math.isclose(gamma_cut, expected)
        or not math.isfinite(model_min)
        or model_min < 0
        or not math.isfinite(values["total_keV_per_mm"])
        or not 0 <= values["restricted_keV_per_mm"] <= values["total_keV_per_mm"]
    ):
        raise RuntimeError(f"invalid effective bremsstrahlung split: {values}")
    return dict(values, effective_cut_keV=max(gamma_cut, model_min))


def audit_spectral(text: str, request: dict[str, Any], threads: int) -> dict[str, Any]:
    """Compare the effective runtime with the request; return the audit record."""
    scene, geometry = request["scene"], request["geometry"]
    element = scene["composition"][0]
    geo = {k: float(v) for k, v in _fields(text, "G4BENCH_GEOMETRY").items()}
    expected = dict(
        z=element["atomic_number"],
        atoms_per_ang3=element["number_density_ang3"],
        elements=1,
        half_x_mm=geometry["width_x_mm"] / 2,
        half_y_mm=geometry["width_y_mm"] / 2,
        half_z_um=scene["thickness_um"] / 2,
    )
    for key, value in expected.items():
        if not math.isclose(geo[key], value, rel_tol=1e-9):
            raise RuntimeError(f"effective {key}={geo[key]} differs from request {value}")
    # Geant4 adopts natural-isotope A; the number density is held, mass density moves.
    material_deviation = dict(
        effective_a_g_mol=geo["a_g_mol"],
        requested_a_g_mol=element["atomic_weight_g_mol"],
        effective_density_g_cm3=geo["density_g_cm3"],
        requested_density_g_cm3=scene["density_g_cm3"],
        isotopes=int(geo["isotopes"]),
    )
    flags = {k: int(v) for k, v in _fields(text, "G4BENCH_EMFLAGS").items()}
    if any(flags.values()):
        raise RuntimeError(f"deexcitation or loss fluctuations enabled: {flags}")
    build = _fields(text, "G4BENCH_BUILD")
    if (
        build["multithreaded"] != "1"
        or build["ndebug"] != "1"
        or build["optimized"] != "1"
        or not build["g4version"].startswith("114")
    ):
        raise RuntimeError(f"g4bench is not an optimized Release+MT Geant4 11.4 build: {build}")
    workers = re.findall(
        r"^G4BENCH_WORKER tid=(-?\d+) cpu=(-?\d+) allowed_cpus=(-?\d+)$", text, re.MULTILINE
    )
    if int(build["workers"]) != threads or len(workers) != threads:
        raise RuntimeError(f"expected {threads} workers, saw {build['workers']} / {len(workers)}")
    spectral = _fields(text, "G4BENCH_SPECTRAL")
    if spectral["workload"] != request["workload"]:
        raise RuntimeError("effective workload differs from the request")
    if request["workload"] != "A" and (
        float(spectral["floor_keV"]) != request["score_floor_keV"]
        or float(spectral["min_cosine"]) != request["acceptance"]["min_cosine"]
    ):
        raise RuntimeError("effective floor or acceptance differs from the request")
    gammas = set(re.findall(r"^G4BENCH_PROCESS gamma (\S+)$", text, re.MULTILINE))
    if gammas != (GAMMA_REMOVAL if request["workload"] == "D" else {"Transportation"}):
        raise RuntimeError(f"unexpected photon processes {sorted(gammas)}")
    models = re.findall(
        r"^G4BENCH_MODEL (\S+) (\S+) (\S+) emin_keV=(\S+) emax_keV=(\S+)$", text, re.MULTILINE
    )
    if not any(m[1] == "eBrem" for m in models):
        raise RuntimeError("coupled radiative loss (eBrem) is not active")
    audit = dict(
        geometry=geo,
        material_deviation=material_deviation,
        em_flags=flags,
        build=build,
        workers=[dict(tid=int(t), cpu=int(c), allowed_cpus=int(a)) for t, c, a in workers],
        photon_processes=sorted(gammas),
        models=[
            dict(particle=p, process=q, model=m, emin_keV=float(lo), emax_keV=float(hi))
            for p, q, m, lo, hi in models
        ],
    )
    audit["brems_angular"] = geant4_bench.audit_brem_angular(text, _brem_angular(request))
    if re.search(r"^G4BENCH_BREM_SPLIT ", text, re.MULTILINE):
        audit["brems_split"] = _audit_brems_split(text, request)
    return audit


def frozen_shard(args: argparse.Namespace) -> dict[str, Any] | None:
    """Fix range and seed from a frozen #1665 population shard; refuse conflicts."""
    from pyrite.perf._spectral_primary import admit_populations

    if (args.population is None) != (args.population_shard is None):
        raise ValueError("--population and --population-shard go together")
    if args.population is None:
        return None
    population = json.loads(args.population.read_text())
    admit_populations(population, engine="geant4")
    if population.get("role") != args.purpose:
        raise ValueError("purpose differs from the frozen population role")
    planned = spectral_tally.population_shard(population, args.population_shard)
    for key, value in planned.items():
        given = getattr(args, key)
        if given is not None and given != value:
            raise ValueError(f"--{key.replace('_', '-')} differs from the frozen shard")
        setattr(args, key, value)
    return population


def run(args: argparse.Namespace) -> dict[str, Any]:
    from pyrite.perf.benchmark_matrix import load_spectral_manifest
    from pyrite.perf.comparison import resolve_spectral_request

    provenance = spectral_runtime_provenance()
    population = frozen_shard(args)
    if args.histories is None or args.seed is None:
        raise ValueError("--histories and --seed are required without --population")
    args.first_primary = args.first_primary or 0
    validate_population(args.histories, args.warmup, args.first_primary)
    manifest = load_spectral_manifest(args.manifest)
    request = resolve_spectral_request(
        manifest,
        args.case,
        args.workload,
        args.arm,
        half_angle_deg=args.half_angle,
        width_mm=args.width,
        score_floor_keV=args.floor,
    )
    if population is not None and population["scene"] != request["request_sha256"]:
        raise ValueError("frozen population scene is not this request's digest")
    cotally = source_cotally(args.workload, args.purpose)
    work = args.output.with_suffix("")
    work.mkdir(parents=True, exist_ok=False)
    (work / "request.json").write_text(json.dumps(request, indent=1) + "\n")
    transport_edges = (
        population["edges_keV"] if population is not None and args.workload == "A" else None
    )
    cmd = g4bench_command(request, args, work, cotally, transport_edges_keV=transport_edges)
    start = time.perf_counter()
    with (work / "raw.log").open("w") as log:
        done = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    wall = time.perf_counter() - start
    text = (work / "raw.log").read_text()
    if done.returncode:
        raise RuntimeError(f"g4bench exit {done.returncode}; see {work / 'raw.log'}")
    numerics = dict(
        step_dr=request["engines"]["geant4"]["ionization_step_dr_over_range"],
        step_final_um=request["engines"]["geant4"]["ionization_step_final_range_um"],
        electron_cutoff_keV=request["physics"]["electron_tracking_cutoff_keV"],
        bins_per_decade=request["engines"]["geant4"]["em_table_bins_per_decade"],
    )
    if request["elastic"].get("geant4_msc_range_factor") is not None:
        numerics["msc_range_factor"] = request["elastic"]["geant4_msc_range_factor"]
    elastic = request["elastic"]["geant4_elastic"]
    bounds, _ = geant4_bench.audit_log(text, "Spectral", elastic, expected=numerics)
    bounds["runtime"] = audit_spectral(text, request, args.threads)
    tally_path = work / "rec.tally"
    tally = spectral_tally.read_tally(tally_path)
    spectral_tally.check_identity(tally)
    if tally["header"]["first_primary"] != args.first_primary:
        raise RuntimeError("tally first primary differs from the request")
    raw_audit = None
    if args.raw_audit:
        if tally["header"]["raw_overflow"]:
            raise RuntimeError("raw audit capacity exceeded; raise --raw-photon-capacity")
        stems = sorted(p.with_suffix("") for p in work.glob("rec.w*.photons"))
        photons, terminals = spectral_tally.read_raw(stems)
        ids, cov, fine = spectral_tally.primary_vectors(
            request, args.workload, photons, terminals, source_cotally=cotally
        )
        if not np.array_equal(
            ids, np.arange(args.first_primary, args.first_primary + args.histories)
        ):
            raise RuntimeError("raw audit misses or repeats primaries")
        oracle = spectral_tally.oracle_tally(ids, cov, fine, batches=args.batches, top_k=args.top_k)
        spectral_tally.compare_to_oracle(tally, oracle)
        if oracle["score_checksum"] != tally["header"]["score_checksum"]:
            raise RuntimeError("per-primary score checksum disagrees with the raw oracle")
        raw_audit = dict(
            photon_rows=len(photons),
            terminal_rows=len(terminals),
            verdict="streaming tally equals the direct raw calculation",
        )
        for stem in stems:
            for suffix in (".photons", ".terminals"):
                Path(f"{stem}{suffix}").unlink()
    timing = {k: float(v) for k, v in _fields(text, "G4BENCH_SPECTRAL_TIMING").items()}
    memory = {k: int(v) for k, v in _fields(text, "G4BENCH_MEMORY").items()}
    timings = dict(
        init=timing["init_s"],
        warmup_run=timing["warmup_s"],
        transport=timing["transport_s"],
        reduce=timing["reduce_s"],
        output=timing["output_s"],
        process_wall=wall,
    )
    # Without a warm-up BeamOn the measured run is cold: no warm interval exists.
    if args.warmup > 0:
        timings["warm_request"] = timing["transport_s"] + timing["reduce_s"]
    else:
        timings["cold_serialized_request"] = (
            timing["init_s"] + timing["transport_s"] + timing["reduce_s"] + timing["output_s"]
        )
    shard = dict(
        index=args.shard_index,
        seed=args.seed,
        first_primary=args.first_primary,
        histories=args.histories,
        request_sha256=request["request_sha256"],
        tally_sha256=hashlib.sha256(tally_path.read_bytes()).hexdigest(),
    )
    record = dict(
        schema="pyrite.geant4-performance.spectral-shard.v1",
        engine="geant4",
        purpose=args.purpose,
        timing_request=args.purpose in TIMING_PURPOSES,
        request_sha256=request["request_sha256"],
        contract_sha256=request["contract_sha256"],
        case=args.case,
        workload=args.workload,
        arm=args.arm,
        acceptance=request["acceptance"],
        score_floor_keV=request["score_floor_keV"],
        source_cotally=cotally,
        warmup_histories=args.warmup,
        threads=args.threads,
        shard=shard,
        tally=str(tally_path.relative_to(args.output.parent)),  # relative to the record
        tally_header={k: v for k, v in tally["header"].items() if k != "edges_keV"},
        bounds=bounds,
        raw_audit=raw_audit,
        timings_s=timings,
        memory=dict(memory, tally_bytes=tally_path.stat().st_size),
        executable_sha256=hashlib.sha256(args.executable.read_bytes()).hexdigest(),
        source_sha256={
            name: hashlib.sha256((HERE / "g4bench" / name).read_bytes()).hexdigest()
            for name in ("g4bench.cc", "spectral_tally.hh", "primary_moments.hh")
        },
        raw_log_sha256=hashlib.sha256((work / "raw.log").read_bytes()).hexdigest(),
        observables=_observables(tally),
    )
    if provenance is not None:
        record["runtime_provenance"] = provenance
    if population is not None:
        evidence = spectral_tally.primary_shard(
            tally, population, args.population_shard, seed=args.seed
        )
        primary_path = args.output.with_suffix(".primary.json")
        primary_path.write_text(json.dumps(evidence, allow_nan=False) + "\n")
        record["primary_evidence"] = dict(
            path=primary_path.name,
            population_sha256=population["sha256"],
            shard=args.population_shard,
            namespace=population["namespace"],
            sha256=hashlib.sha256(primary_path.read_bytes()).hexdigest(),
        )
        if args.purpose in TIMING_PURPOSES and args.warmup > 0 and not args.raw_audit:
            from pyrite.perf._spectral_resources import warm_request_boundary

            record["timing_boundary"] = warm_request_boundary("geant4")
    args.output.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    return record


def _observables(tally: dict[str, Any]) -> dict[str, Any]:
    summary = spectral_tally.summarize(tally)
    return summary["aggregates"]


def load_shard(record_path: Path) -> dict[str, Any]:
    record = json.loads(record_path.read_text())
    tally_path = Path(record["tally"])
    if not tally_path.is_absolute():
        tally_path = record_path.parent / tally_path
    if hashlib.sha256(tally_path.read_bytes()).hexdigest() != record["shard"]["tally_sha256"]:
        raise ValueError(f"{tally_path}: tally checksum mismatch")
    tally = spectral_tally.read_tally(tally_path)
    tally["shard"] = record["shard"]
    tally["build_identity"] = build_identity(record)
    return tally


def build_identity(record: dict[str, Any]) -> dict[str, Any]:
    """Binary, source and Geant4 runtime that shards must share; thread layout may differ."""
    build = record["bounds"]["runtime"]["build"]
    return dict(
        executable_sha256=record["executable_sha256"],
        source_sha256=record["source_sha256"],
        build={k: v for k, v in build.items() if k not in ("workers", "run_manager_type")},
    )


def merge(args: argparse.Namespace) -> dict[str, Any]:
    shards = [load_shard(p) for p in args.records]
    identity = shards[0]["build_identity"]
    if any(s["build_identity"] != identity for s in shards):
        raise ValueError("shards were produced by different g4bench builds or Geant4 data")
    merged = spectral_tally.merge_tallies(shards)
    if (
        args.expected_histories is not None
        and merged["header"]["histories"] != args.expected_histories
    ):
        raise ValueError("merged shards do not cover the expected population")
    summary = spectral_tally.summarize(merged)
    np.savez_compressed(
        args.output.with_suffix(".npz"),
        **{k: merged[k] for k in (*spectral_tally.ADDITIVE, "top_value", "top_id")},
        fine_mean=summary["fine_mean"],
        fine_se=summary["fine_se"],
        cov_mean=summary["cov_mean"],
    )
    header = {k: v for k, v in merged["header"].items() if k != "edges_keV"}
    record = dict(
        schema="pyrite.geant4-performance.spectral-merge.v1",
        header=header,
        build_identity=identity,
        observables=summary["aggregates"],
        merged_sha256=hashlib.sha256(args.output.with_suffix(".npz").read_bytes()).hexdigest(),
    )
    args.output.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    return record


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run one shard of a #1660 request")
    r.add_argument("case")
    r.add_argument("--workload", choices=("A", "B", "C", "D"), required=True)
    r.add_argument("--arm", default="ss")
    r.add_argument("--half-angle", type=int, default=None)
    r.add_argument("--width", type=int, default=None)
    r.add_argument("--floor", type=int, default=None)
    r.add_argument("--manifest", type=Path, default=MANIFEST)
    r.add_argument("--histories", type=int, default=None)
    r.add_argument("--warmup", type=int, required=True)
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--threads", type=int, required=True)
    r.add_argument("--first-primary", type=int, default=None)
    r.add_argument("--shard-index", type=int, default=0)
    r.add_argument("--batches", type=int, default=16)
    r.add_argument("--top-k", type=int, default=8)
    r.add_argument("--moment-block", type=int, default=512, help="primaries per moment block")
    r.add_argument("--population", type=Path, default=None, help="frozen #1665 population")
    r.add_argument("--population-shard", default=None, help="shard ID in --population")
    r.add_argument("--purpose", choices=PURPOSES, required=True)
    r.add_argument("--raw-audit", action="store_true", help="bounded raw rows + direct oracle")
    r.add_argument("--raw-photon-capacity", type=int, default=1_000_000, help="per worker")
    r.add_argument("--executable", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("merge", help="merge independent shard records")
    m.add_argument("records", type=Path, nargs="+")
    m.add_argument("--expected-histories", type=int, default=None)
    m.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    record = run(args) if args.command == "run" else merge(args)
    print(json.dumps({"output": str(args.output), "timings_s": record.get("timings_s")}))


if __name__ == "__main__":
    main()
