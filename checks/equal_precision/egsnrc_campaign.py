"""Plan the NIST companion and run only the two bounded W workflow checks."""

import argparse
import fcntl
import json
import os
import re
import resource
import subprocess
import tempfile
from pathlib import Path

import egsnrc_adapter as egs

from pyrite._util.hashing import canonical_json_digest, file_sha256
from pyrite.execution._memory import allocation_bytes
from pyrite.perf._spectral_primary import _open, _sealed, admit_populations, population_statistics
from pyrite.perf.comparison import spectral_comparison_record
from pyrite.validation.check_records import _revision_for

ROOT = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def runtime(args):
    identity = egs.runtime_identity(args.source, args.binary, args.config)
    if "data/nist_brems.data" not in identity["dependencies"]:
        raise ValueError("missing NIST bremsstrahlung data")
    libraries = subprocess.check_output(["ldd", args.binary], text=True)
    if "not found" in libraries:
        raise ValueError("missing EGSnrc runtime library")
    linked = [Path(name) for name in re.findall(r"(/\S+) \(0x", libraries)]
    core = args.source / "HEN_HOUSE" / "egs++" / "dso" / args.config.stem / "libegspp.so"
    if core.resolve() not in [path.resolve() for path in linked]:
        raise ValueError("scorer does not link to the pinned egs++ build")
    return dict(
        identity,
        brems_cross_sections="NIST",
        linked={path.name: file_sha256(path) for path in linked},
        build_log_sha256=file_sha256(args.build_log),
        revision_pyrite=_revision_for(ROOT),
        lock_sha256=file_sha256(ROOT / "pixi.lock"),
        adapter_sha256=file_sha256(Path(egs.__file__)),
        campaign_sha256=file_sha256(Path(__file__)),
    )


def cell(namespace, identity, material, workload, estepe, *, smoke):
    request = egs.resolve(material, workload)
    name = f"{material}-100-{workload}"
    purpose = "smoke" if smoke else "comparison"
    population = egs.make_population(
        request,
        identity,
        estepe,
        200 if smoke else 10_000,
        1 if smoke else 3,
        f"{namespace}/{purpose}/{name}/nist/{estepe}",
    )
    return dict(
        name=name,
        workload=workload,
        request_sha256=request["request_sha256"],
        estepe=estepe,
        population=population,
        seeds=seeds(population),
    )


def seeds(population):
    return [
        list(egs.seed_pair(population["namespace"], row["stream"])) for row in population["shards"]
    ]


def freeze(namespace, identity, reserved):
    if not namespace.strip():
        raise ValueError("require a fresh namespace")
    smoke = [cell(namespace, identity, "tungsten", w, 0.05, smoke=True) for w in "AB"]
    proposal = [
        cell(namespace, identity, material, workload, step, smoke=False)
        for material in ("silicon", "tungsten")
        for workload in "AB"
        for step in (0.05, 0.025)
    ]
    if any(pop["arm"] != "egsnrc" for pop in reserved):
        raise ValueError("only EGSnrc populations can reserve RANMAR seeds")
    populations = [c["population"] for c in smoke + proposal] + reserved
    admit_populations(*populations)
    pairs = [tuple(pair) for pop in populations for pair in seeds(pop)]
    if len(pairs) != len(set(pairs)):
        raise ValueError("reused EGSnrc RANMAR pair across populations")
    return _sealed(
        dict(
            schema="pyrite.egsnrc-campaign.v1",
            namespace=namespace,
            runtime=identity,
            reserved=reserved,
            smoke=smoke,
            comparison_proposal=proposal,
            comparison_released=False,
            smoke_resources=dict(
                workers=1,
                cpu_bind="threads",
                concurrency=1,
                gpus=0,
                minutes=10,
                memory_mib=4096,
                charged_node_hours=None,
            ),
            estimate="Administrative smoke caps. Review site accounting, RSS, wall and archive bytes before expansion.",
        )
    )


def inventory(directory):
    return {
        str(p.relative_to(directory)): file_sha256(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p != directory / "receipt.json"
    }


def inspect(directory, plan, task):
    receipt = read(directory / "receipt.json")
    _open(receipt)
    if receipt["plan"] != plan["sha256"] or receipt["files"] != inventory(directory):
        raise ValueError(f"smoke plan or checksum mismatch in {directory}")
    pop = task["population"]
    (shard,) = pop["shards"]
    app = directory / shard["id"] / "pyrite_slab"
    run = read(app / "run.json")
    request = read(directory / "request.json")
    if (
        request != egs.resolve("tungsten", task["workload"])
        or read(directory / "population.json") != pop
    ):
        raise ValueError("smoke request or population mismatch")
    log = (app / "run.log").read_text()
    controls = egs.audit(log, request, task["seeds"][0], task["estepe"], "NIST")
    if len(run["cpu_affinity"]) != 1 or run["cpu_affinity"] != receipt["affinity"]:
        raise ValueError("expected one bound worker")
    if canonical_json_digest(run["controls"]) != canonical_json_digest(controls):
        raise ValueError("native readback mismatch")
    exact, fine = egs.event_scores(log, request, shard["count"])
    block = egs.reduce_block(pop, shard["id"], shard["start"], exact=exact, fine=fine)
    primary = egs.finish_shard(pop, shard["id"], [block])
    if primary != read(app / "primary.json"):
        raise ValueError("native log and primary scores disagree")
    evidence = spectral_comparison_record(pop, shards=[primary])
    if evidence != read(directory / "evidence.json"):
        raise ValueError("smoke evidence mismatch")
    stats = population_statistics(evidence)
    return dict(
        receipt_sha256=file_sha256(directory / "receipt.json"),
        n=stats["n"],
        means=dict(zip(pop["exact"], stats["mean"][: len(pop["exact"])], strict=True)),
        wall_s=run["wall_s"],
        output_bytes=sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()),
        **{key: receipt[key] for key in ("affinity", "memory_bytes", "peak_rss_kib", "job_id")},
    )


def cpu_identity(cpu):
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    return dict(
        core=int((topology / "core_id").read_text()),
        socket=int((topology / "physical_package_id").read_text()),
        cpu_model=next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
    )


def collect(args, plan, task, directory):
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise ValueError("expected one bound worker")
    (cpu,) = affinity
    hardware = cpu_identity(cpu)
    request = egs.resolve("tungsten", task["workload"])
    pop = task["population"]
    egs.write_json(directory / "request.json", request)
    egs.write_json(directory / "population.json", pop)
    primary = egs.run_shard(
        directory,
        args.binary,
        args.source,
        args.config,
        request,
        pop,
        pop["shards"][0],
        task["seeds"][0],
        task["estepe"],
        "NIST",
    )
    egs.write_json(directory / "evidence.json", spectral_comparison_record(pop, shards=[primary]))
    receipt = _sealed(
        dict(
            plan=plan["sha256"],
            files=inventory(directory),
            affinity=affinity,
            **hardware,
            memory_bytes=allocation_bytes(),
            job_id=os.environ.get("SLURM_JOB_ID"),
            peak_rss_kib={
                name: resource.getrusage(who).ru_maxrss
                for name, who in (
                    ("process", resource.RUSAGE_SELF),
                    ("children", resource.RUSAGE_CHILDREN),
                )
            },
        )
    )
    egs.write_json(directory / "receipt.json", receipt)
    inspect(directory, plan, task)


def execute(args, plan):
    if runtime(args) != plan["runtime"]:
        raise ValueError("runtime differs from frozen campaign")
    if "SLURM_JOB_ID" in os.environ and (
        os.environ.get("PYRITE_PILOT_ENV") != "runtime-cpu"
        or os.environ.get("SLURM_CPUS_PER_TASK") != "1"
        or os.environ.get("PYRITE_PILOT_LOCK_SHA256") != plan["runtime"]["lock_sha256"]
        or os.environ.get("CODE_SHA") != plan["runtime"]["revision_pyrite"]
    ):
        raise ValueError("staged deployment, profile or offline lock mismatch")
    with (args.root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for task in plan["smoke"]:
            final = args.root / task["name"]
            if final.exists():
                inspect(final, plan, task)
                continue
            # Leave interrupted attempts inspectable, outside the verified inventory.
            stage = Path(tempfile.mkdtemp(prefix=f".{task['name']}-", dir=args.root))
            collect(args, plan, task, stage)
            stage.rename(final)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("plan", "smoke", "verify"):
        sub = commands.add_parser(action)
        sub.add_argument("root", type=Path)
        if action == "plan":
            sub.add_argument("--namespace", required=True)
            sub.add_argument("--reserve", action="append", type=Path, default=[])
        else:
            sub.add_argument("--sha256", required=True, help="reviewed plan.json file digest")
        if action != "verify":
            for name in ("source", "binary", "config", "build-log"):
                sub.add_argument(f"--{name}", type=lambda s: Path(s).resolve(), required=True)
    args = parser.parse_args()
    path = args.root / "plan.json"
    if args.action == "plan":
        plan = freeze(args.namespace, runtime(args), [read(p) for p in args.reserve])
        args.root.mkdir(parents=True)
        egs.write_json(path, plan)
        print(file_sha256(path))
        return
    if file_sha256(path) != args.sha256:
        raise ValueError("campaign plan checksum mismatch")
    plan = read(path)
    if plan != freeze(plan["namespace"], plan["runtime"], plan["reserved"]):
        raise ValueError("invalid NIST campaign plan")
    if args.action == "smoke":
        execute(args, plan)
    report = {task["name"]: inspect(args.root / task["name"], plan, task) for task in plan["smoke"]}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
