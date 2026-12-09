"""Freeze, resume and verify bounded #1661 legacy benchmark shards."""

import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from pyrite._util.hashing import canonical_json_digest
from pyrite._util.hashing import file_sha256 as digest

HERE = Path(__file__).resolve().parent
SCENES = ("si-300keV-100um", "w-300keV-10um", "w-1MeV-100um")
ARMS = ("pyrite-cpu", "geant4", "pyrite-cuda")
DEVICES = {"cpu": None, "a100-40": ("A100", 40), "a100-80": ("A100", 80), "h200": ("H200", 141)}


def encode(record):
    return json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"


def freeze(arm, hardware, revision, scratch, runtime_digest=None):
    if (hardware != "cpu") != (arm == "pyrite-cuda"):
        raise ValueError("CUDA requires a specific GPU class; CPU and Geant4 require cpu")
    if not re.fullmatch(r"[0-9a-f]{40,64}", revision):
        raise ValueError("a full pinned Git revision is required")
    if not Path(scratch).is_absolute():
        raise ValueError("scratch must be an absolute shared-filesystem path")
    if arm == "geant4" and not re.fullmatch(r"[0-9a-f]{64}", runtime_digest or ""):
        raise ValueError("Geant4 requires the staged SHA256SUMS digest")
    if arm != "geant4" and runtime_digest is not None:
        raise ValueError("Geant4 runtime digest applies only to Geant4")
    cpus, memory, minutes = 1, 4096, 10
    if arm == "pyrite-cuda":
        cpus, memory = 2, 8192
    tasks = []
    for index, scene in enumerate(SCENES):
        # Distinct measured seeds; the existing harnesses use +1M and +2M
        # for separate startup requests. Never renumber when resuming.
        seed = 166100 + 100 * list(DEVICES).index(hardware) + 10 * ARMS.index(arm) + index
        tasks.append(
            dict(
                index=index,
                id=f"{index:02d}-{scene}",
                scene=scene,
                seed=seed,
                histories=1000 if arm == "geant4" else 256,
                warmup_histories=64,
            )
        )
    return dict(
        schema="pyrite.benchmark.legacy-pilot.v1",
        purpose="offline startup and evidence-collection smoke",
        revision=revision,
        scenes_sha256=digest(HERE / "scenes.json"),
        arm=arm,
        hardware=hardware,
        environment="runtime-nvidia" if arm == "pyrite-cuda" else "runtime-cpu",
        geant4_sha256sums=runtime_digest,
        scratch=scratch,
        resources=dict(
            nodes=1,
            cpus=cpus,
            memory_mib=memory,
            minutes=minutes,
            gpus=int(arm == "pyrite-cuda"),
            concurrency=1,
            cpu_bind="threads",
        ),
        estimate=dict(
            provenance="administrative ceiling; no site timing measurement",
            elapsed_seconds_cap=minutes * 60,
            allocated_node_hours_cap=minutes / 60,
            charged_usage=None,
        ),
        escalation="Verify and archive the first shard before releasing further shards; "
        "review measured startup and resource usage before tuning.",
        tasks=tasks,
    )


def load(path):
    plan = json.loads(path.read_text())
    expected = freeze(
        plan["arm"], plan["hardware"], plan["revision"], plan["scratch"], plan["geant4_sha256sums"]
    )
    if plan != expected or path.read_text() != encode(expected):
        raise ValueError(f"invalid or modified pilot plan: {path}")
    return plan


def output_root(plan, path):
    return Path(plan["scratch"]) / f"pilot-1661-{digest(path)}"


def inspect_shard(directory, task, plan, plan_hash):
    receipt = json.loads((directory / "receipt.json").read_text())
    if receipt["plan_sha256"] != plan_hash or receipt["shard"] != task["id"]:
        raise ValueError(f"shard identity mismatch: {directory}")
    actual = {
        file.relative_to(directory).as_posix(): digest(file)
        for file in directory.rglob("*")
        if file.is_file() and file.name != "receipt.json"
    }
    if (
        actual != receipt["files"]
        or not {"sample.json", "sample.npz", "preflight.json"} <= actual.keys()
    ):
        raise ValueError(f"shard file checksum mismatch: {directory}")
    record = json.loads((directory / "sample.json").read_text())
    observed = (
        record["engine"],
        record["scene"]["id"],
        record["seed"],
        record["histories"],
        record["warmup_histories"],
        record["purpose"],
        record["raw_scores_sha256"],
    )
    expected = (
        plan["arm"],
        *(task[key] for key in ("scene", "seed", "histories", "warmup_histories")),
        "accuracy-only",
        actual["sample.npz"],
    )
    if (
        observed != expected
        or not record["observables"]
        or any(value["n"] != task["histories"] for value in record["observables"].values())
    ):
        raise ValueError(f"shard sample mismatch: {directory}")
    return receipt


def pending(plan, path, indices, *, root=None):
    root = output_root(plan, path) if root is None else root
    remaining = []
    for index in indices:
        task = plan["tasks"][index]
        directory = root / task["id"]
        if directory.is_dir():
            inspect_shard(directory, task, plan, digest(path))
        else:
            remaining.append(index)
    return remaining


def require_first_shard(plan, path, indices):
    if any(index != 0 for index in indices) and pending(plan, path, [0]):
        raise ValueError("verify shard 0 before releasing later shards")


def dry_run(path, plan, *, indices, geant4=None):
    remaining = pending(plan, path, indices)
    require_first_shard(plan, path, remaining)
    if not remaining:
        return []
    resources = plan["resources"]
    array = ",".join(map(str, remaining)) + f"%{resources['concurrency']}"
    command = [
        "sbatch",
        "--parsable",
        f"--array={array}",
        "--nodes=1",
        "--ntasks=1",
        f"--cpus-per-task={resources['cpus']}",
        f"--mem={resources['memory_mib']}M",
        f"--time={resources['minutes']}",
        "--job-name=pilot-1661",
        "--output=" + str(Path(plan["scratch"]) / "pilot-1661-%A_%a.log"),
    ]
    if resources["gpus"]:
        command.append("--gpus=1")
    return command + [str(HERE / "benchmark-pilot.sbatch"), str(path.resolve()), geant4 or "-"]


def hardware_evidence(plan):
    affinity = sorted(os.sched_getaffinity(0))
    expected = plan["resources"]["cpus"]
    if len(affinity) != expected or os.environ.get("SLURM_CPUS_PER_TASK") != str(expected):
        raise ValueError(f"CPU affinity {affinity} disagrees with requested {expected} threads")
    gpu = DEVICES[plan["hardware"]]
    if gpu is None:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "-1", "NoDevFiles"):
            raise ValueError("CUDA device exposed to a CPU pilot")
        return dict(affinity=affinity, gpu=None)

    import cupy as cp

    runtime = cp.cuda.runtime
    if runtime.getDeviceCount() != 1:
        raise ValueError("exactly one GPU must be visible")
    props = runtime.getDeviceProperties(0)
    name, hbm = props["name"].decode(), int(props["totalGlobalMem"])
    model, gib = gpu
    if model not in name or "MIG" in name or not (gib - 3) * 2**30 <= hbm <= (gib + 3) * 2**30:
        raise ValueError(f"expected {model} {gib} GiB; got {name} with {hbm} bytes")
    return dict(
        affinity=affinity,
        gpu=dict(
            name=name,
            hbm_bytes=hbm,
            cupy=cp.__version__,
            cuda_driver=runtime.driverGetVersion(),
            cuda_runtime=runtime.runtimeGetVersion(),
            visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
        ),
    )


def check_geant4_inventory(plan, runtime):
    if runtime is None:
        raise ValueError("the Geant4 pilot requires --geant4 /absolute/runtime")
    inventory = runtime / "SHA256SUMS"
    if not inventory.is_file() or digest(inventory) != plan["geant4_sha256sums"]:
        raise ValueError("staged Geant4 SHA256SUMS mismatch")


def verify_geant4_build(plan, runtime):
    check_geant4_inventory(plan, runtime)
    subprocess.run(
        ["sha256sum", "--strict", "--check", "--quiet", "SHA256SUMS"], cwd=runtime, check=True
    )
    build_file = runtime / "build.json"
    expected_entry = f"{digest(build_file)}  ./build.json"
    if expected_entry not in (runtime / "SHA256SUMS").read_text().splitlines():
        raise ValueError("Geant4 SHA256SUMS must cover ./build.json")
    build = json.loads(build_file.read_text())
    if build != {
        "version": "11.4.2",
        "build_type": "Release",
        "multithreaded": True,
        "source_sha256": digest(HERE / "g4bench/g4bench.cc"),
        "cmake_sha256": digest(HERE / "g4bench/CMakeLists.txt"),
        "binary_sha256": digest(runtime / "bin/g4bench"),
    }:
        raise ValueError("staged Geant4 build disagrees with the pinned harness")


def prepare_geant4(plan, runtime, env):
    verify_geant4_build(plan, runtime)
    env.update(
        G4LEDATA=str(runtime / "data/EMLOW8.8"),
        G4ENSDFSTATEDATA=str(runtime / "data/ENSDFSTATE3.0"),
        LD_LIBRARY_PATH=str(runtime / "lib"),
    )
    return ["--threads", "1", "--executable", str(runtime / "bin/g4bench")]


def run_shard(path, plan, index, geant4):
    require_first_shard(plan, path, [index])
    task = plan["tasks"][index]
    root = output_root(plan, path)
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{task['id']}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if pending(plan, path, [index]):
            publish_shard(root, plan, path, task, geant4)


def publish_shard(root, plan, path, task, geant4):
    final = root / task["id"]
    with tempfile.TemporaryDirectory(prefix=f".{task['id']}-", dir=root) as temporary:
        stage = Path(temporary)
        collect_sample(plan, task, stage, geant4)
        receipt = dict(
            plan_sha256=digest(path),
            shard=task["id"],
            files={
                f.relative_to(stage).as_posix(): digest(f)
                for f in sorted(stage.rglob("*"))
                if f.is_file()
            },
        )
        (stage / "receipt.json").write_text(encode(receipt))
        inspect_shard(stage, task, plan, digest(path))
        stage.rename(final)


def pinned_lock_digest():
    """Return the deployment lock digest after matching the staged runtime's record."""
    lock_digest = digest(Path("pixi.lock"))
    recorded = os.environ.get("PYRITE_PILOT_LOCK_SHA256")
    if recorded is None:
        raise ValueError("set PYRITE_PILOT_LOCK_SHA256 to the lock digest that staged the runtime")
    if recorded != lock_digest:
        raise ValueError("offline runtime lock digest disagrees with the pinned deployment")
    return lock_digest


def cpu_layout(affinity):
    """Record the CPU model and bound SMT, NUMA and socket shape without CPU IDs."""
    env = dict(os.environ, LC_ALL="C")
    summary = json.loads(subprocess.check_output(["lscpu", "--json"], env=env, text=True))
    model = next((row["data"] for row in summary["lscpu"] if row["field"] == "Model name:"), None)
    topology = subprocess.check_output(
        ["lscpu", "--parse=CPU,CORE,SOCKET,NODE"], env=env, text=True
    )
    cores = defaultdict(Counter)
    seen = set()
    for line in topology.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu, core, socket, node = line.split(",")
        if int(cpu) in affinity:
            if not core or not socket:
                raise ValueError("CPU topology lacks a bound core or socket ID")
            cores[socket, node][core] += 1
            seen.add(int(cpu))
    if not model or seen != affinity:
        raise ValueError("CPU topology does not identify the model and all bound CPUs")
    sockets = defaultdict(list)
    for (socket, _node), occupancy in cores.items():
        sockets[socket].append(sorted(occupancy.values()))
    # Each NUMA domain lists the logical threads bound on each occupied core.
    return dict(model=model, threads_per_core=sorted(sorted(nodes) for nodes in sockets.values()))


def spectral_runtime_provenance():
    """Identify a staged spectral run when invoked through the campaign wrapper."""
    runtime_digest = os.environ.get("PYRITE_SPECTRAL_RUNTIME_SHA256")
    if runtime_digest is None:
        return None
    affinity = os.sched_getaffinity(0)
    affinity_threads = len(affinity)
    if str(affinity_threads) != os.environ.get("SLURM_CPUS_PER_TASK"):
        raise ValueError("spectral shard CPU affinity disagrees with SLURM_CPUS_PER_TASK")
    return dict(
        deployment=os.environ["CODE_SHA"],
        lock_sha256=pinned_lock_digest(),
        runtime_sha256=runtime_digest,
        profile=os.environ["PYRITE_PILOT_ENV"],
        cluster=os.environ["SLURM_CLUSTER_NAME"],
        affinity_threads=affinity_threads,
        cpu_binding=os.environ.get("SLURM_CPU_BIND_TYPE"),
        cpu_layout=cpu_layout(affinity),
    )


def check_pinned_plan(plan):
    if (os.environ.get("CODE_SHA"), os.environ.get("PYRITE_PILOT_ENV")) != (
        plan["revision"],
        plan["environment"],
    ):
        raise ValueError("pinned revision or runtime profile disagrees with the plan")
    interpreter = Path(os.environ.get("PYRITE_PILOT_PYTHON", ""))
    if not interpreter.is_absolute() or interpreter.resolve() != Path(sys.executable).resolve():
        raise ValueError("run with the absolute interpreter staged in PYRITE_PILOT_PYTHON")


def collect_sample(plan, task, stage, geant4):
    lock_digest = pinned_lock_digest()
    deployment = json.loads(Path(".pyrite-deployment.json").read_text())
    catalog = Path(os.environ["PYRITE_CATALOG"])
    if catalog.resolve() != Path("src/pyrite/data/catalog").resolve():
        raise ValueError("legacy pilot requires the pinned bundled catalog")
    inventory = {
        file.relative_to(catalog).as_posix(): digest(file)
        for file in sorted(catalog.rglob("*"))
        if file.is_file()
    }
    catalog_prefix = "src/pyrite/data/catalog/"
    expected_inventory = {
        name.removeprefix(catalog_prefix): sha
        for name, sha in deployment["code"].items()
        if name.startswith(catalog_prefix)
    }
    if not inventory or inventory != expected_inventory:
        raise ValueError("pinned catalog inventory mismatch")
    provenance = hardware_evidence(plan)
    provenance.update(
        revision=deployment["revision"],
        code_digest=deployment["code_digest"],
        scientific_data_sha256=canonical_json_digest(deployment["data"]),
        catalog_sha256=canonical_json_digest(inventory),
        lock_sha256=lock_digest,
        runtime=os.environ["PYRITE_PILOT_ENV"],
        python=sys.version,
        python_path=sys.executable,
        geant4_sha256sums=plan["geant4_sha256sums"],
    )
    (stage / "preflight.json").write_text(encode(provenance))
    for name, command in {
        "cpu.txt": ["lscpu", "-e=CPU,CORE,SOCKET,NODE,ONLINE"],
        "queue.txt": ["squeue", "-j", os.environ["SLURM_JOB_ID"]],
        "allocation.txt": ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]],
    }.items():
        (stage / name).write_text(subprocess.check_output(command, text=True))
    env = dict(os.environ, PYRITE_MC_BACKEND="cpu")
    warmup_flag = "--warmup-histories"
    if plan["arm"] == "geant4":
        harness, warmup_flag = "geant4_bench.py", "--warmup"
        extra = prepare_geant4(plan, geant4, env)
    else:
        harness = "pyrite_bench.py"
        core = "cuda" if plan["arm"] == "pyrite-cuda" else "per-electron"
        env["PYRITE_MC_BACKEND"] = "cuda" if core == "cuda" else "cpu"
        extra = ["--transport-core", core, "--transport-precision", "fp64"]
        if core == "cuda":
            extra += ["--pool-fraction", "0.1", "--scratch-mib", "256"]
    command = [
        sys.executable,
        str(HERE / harness),
        task["scene"],
        "--histories",
        str(task["histories"]),
        "--seed",
        str(task["seed"]),
        warmup_flag,
        str(task["warmup_histories"]),
        "--accuracy-only",
        "--output",
        str(stage / "sample.json"),
        *extra,
    ]
    subprocess.run(command, env=env, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("plan")
    create.add_argument("arm", choices=ARMS)
    create.add_argument("hardware", choices=DEVICES)
    create.add_argument("revision")
    create.add_argument("scratch")
    create.add_argument("--geant4-sha256sums")
    for name in ("preview", "run", "verify"):
        command = commands.add_parser(name)
        command.add_argument("plan", type=Path)
        if name == "verify":
            command.add_argument("--evidence", type=Path)
            command.add_argument("--first", action="store_true")
        else:
            command.add_argument("--geant4", type=lambda value: Path(value).resolve())
        if name == "run":
            command.add_argument("index", type=int, choices=range(len(SCENES)))
        if name == "preview":
            command.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.command == "plan":
        print(
            encode(
                freeze(args.arm, args.hardware, args.revision, args.scratch, args.geant4_sha256sums)
            ),
            end="",
        )
        return
    plan = load(args.plan)
    if args.command == "preview":
        try:
            check_pinned_plan(plan)
            pinned_lock_digest()
            if plan["arm"] == "geant4":
                check_geant4_inventory(plan, args.geant4)
            indices = range(len(SCENES)) if args.all else [0]
            submit = dry_run(
                args.plan,
                plan,
                indices=indices,
                geant4=str(args.geant4) if args.geant4 else None,
            )
        except ValueError as error:
            parser.error(str(error))
        print(shlex.join(submit))
    elif args.command == "verify":
        indices = [0] if args.first else range(len(SCENES))
        missing = pending(plan, args.plan, indices, root=args.evidence)
        if missing:
            parser.error(f"missing shard indices: {missing}")
        print(f"verified {len(indices)} shards")
    else:
        try:
            check_pinned_plan(plan)
            run_shard(args.plan, plan, args.index, args.geant4)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
