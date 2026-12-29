"""Seal, check streams, run, resume, and audit a paired confirmation inventory."""

import argparse
import fcntl
import json
import os
import platform
import signal
import subprocess
from contextlib import contextmanager, suppress
from pathlib import Path
from time import perf_counter, time
from uuid import uuid4

from pyrite._util.hashing import file_sha256

from .audit import admit_completed, attempt_evidence, audit
from .live_confirmation import Interrupted, LiveArtifacts, WorkerFailure, live_attempt
from .protocol import (
    archive_inputs,
    declare,
    harness_digests,
    input_digests,
    open_seal,
    read_json,
    save,
)
from .timing import pair_order


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another process owns run directory {root}") from exc
        yield


def worker_exchange(process, action, **message):
    try:
        if action is not None:
            print(json.dumps(dict(action=action, **message)), file=process.stdin, flush=True)
        line = process.stdout.readline()
    except BrokenPipeError as exc:
        raise Interrupted("worker_exit", f"worker pipe closed (exit {process.poll()})") from exc
    if not line:
        raise Interrupted("worker_exit", f"worker response ended (exit {process.poll()})")
    response = json.loads(line)
    if action is None and response["status"] == "ready":
        return response["device"]
    if response["status"] == "interrupted":
        raise Interrupted(response["classification"], response["reason"])
    if response["status"] != "ok":
        raise WorkerFailure(response)
    return response["payload"]


@contextmanager
def science_worker(bundle, science):
    config = read_json(bundle / "config.json")
    policy = read_json(bundle / "policy.json")
    harness = Path(__file__).resolve().parents[2]
    manifest = science / ".pyrite-deployment.json"
    if manifest.is_file():
        subprocess.run(
            [str(science / "preflight")],
            cwd=science,
            check=True,
            env={**os.environ, "CODE_SHA": policy["revision"]},
        )
    else:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=science, text=True
        ).strip()
        if revision != policy["revision"]:
            raise ValueError("science checkout differs from numerical policy")
        subprocess.run(["git", "diff", "--quiet", "HEAD", "--"], cwd=science, check=True)
    # Load the adapter from the harness checkout while resolving pyrite in the science environment.
    bootstrap = (
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module('scripts.reliable_precision.worker', run_name='__main__')"
    )
    args = [
        "pixi",
        "run",
        "--locked",
        "-e",
        config["science_env"],
        "python",
        "-u",
        "-c",
        bootstrap,
        str(harness),
        str(bundle),
    ]
    env = {
        **os.environ,
        "CODE_SHA": policy["revision"],
        "PYRITE_MC_BACKEND": config["backend"],
        "PYRITE_HOME": str(science),
        "PYRITE_DATA_DIR": str(science),
        "PYRITE_CACHE_DIR": str(science / "cache"),
        "PYRITE_CATALOG": str(science / "src/pyrite/data/catalog"),
        "PYRITE_USER_CATALOG": str(science / "user-catalog"),
    }
    if "continuum" in config["scoring"]["output"]:
        env.update(
            PYRITE_FP64="1",
            PYRITE_MC_TRANSPORT_PRECISION="fp64",
            PYRITE_BREM_FP64_FUSED="auto",
            PYRITE_MATH="reproducible",
        )
    env.pop("PIXI_WORKSPACE_MANIFEST", None)
    with subprocess.Popen(
        args,
        cwd=science,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            device = worker_exchange(process, None)
            yield lambda action, **message: worker_exchange(process, action, **message), device
        finally:
            with suppress(BrokenPipeError):
                process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def interrupted_signal(signum, _frame):
    raise Interrupted("signal", signal.Signals(signum).name)


@contextmanager
def session(root, seal):
    for path in (root / "sessions").glob("*.json"):
        old = read_json(path)
        if old["status"] == "running":
            old.update(
                status="interrupted",
                classification="unclean_exit",
                reason="session ended without a final record",
            )
            save(path, old)
    session_id = uuid4().hex
    path = root / "sessions" / f"{session_id}.json"
    row = dict(
        id=session_id,
        status="running",
        started_unix_s=time(),
        seal_sha256=seal["sha256"],
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
    )
    save(path, row)
    try:
        yield row, lambda: save(path, row)
    except KeyboardInterrupt as exc:
        row.update(
            status="interrupted",
            classification=getattr(exc, "classification", "keyboard_interrupt"),
            reason=str(exc) or "keyboard interrupt",
        )
        raise
    except Exception as exc:
        row.update(
            status="failed", classification="driver_error", reason=f"{type(exc).__name__}: {exc}"
        )
        raise
    else:
        row["status"] = "completed"
    finally:
        save(path, row)


def retain_interruption(root, stage, classification, reason):
    start = stage / "started.json"
    meta = read_json(start) if start.exists() else {"id": stage.name}
    event = stage / "interruption.json"
    if not event.exists():
        save(
            event,
            {**meta, "classification": classification, "reason": reason, "retained_unix_s": time()},
        )
    destination = root / "interruptions"
    destination.mkdir(exist_ok=True)
    stage.rename(destination / meta["id"])


def pending_campaigns(root, seal):
    pending = []
    for arm, contract in seal["contracts"].items():
        for repeat, offsets in seal["plan"][arm].items():
            run = root / f"{repeat}-{arm}"
            staging = root / ".inflight" / run.name
            for stage in sorted(staging.glob("*")):
                if (stage / "complete.json").exists():
                    if run.exists():
                        raise ValueError(f"duplicate completed attempt: {run}")
                    admit_completed(stage, seal["sha256"], contract, repeat, offsets)
                    stage.rename(run)
                else:
                    retain_interruption(
                        root, stage, "unclean_exit", "campaign ended without a completion receipt"
                    )
            if run.exists():
                admit_completed(run, seal["sha256"], contract, repeat, offsets)
            else:
                pending.append((arm, repeat, contract, offsets, run, staging))
    if plan := seal.get("timing_contrast"):
        pending.sort(key=lambda item: pair_order(plan, item[0], item[1]))
    return pending


def warm_worker(worker, root, pending, session_id):
    start = perf_counter()
    warmed = set()
    for arm, _, contract, _, _, _ in pending:
        if arm in warmed:
            continue
        source = contract["request"]["source"]
        worker("setup", arm=arm)
        directory = root / "warmup" / session_id / arm
        directory.mkdir(parents=True)
        response = worker("score", offset=source["warmup_offset"], directory=str(directory))
        campaign = next(iter(contract["campaigns"].values()))
        if response["stream"] != source["warmup_stream"] or response["draws"] != campaign["draws"]:
            raise ValueError(f"warmup stream changed for {arm}")
        warmed.add(arm)
    return perf_counter() - start if pending else 0.0


def run_campaigns(worker, root, seal, row, persist):
    pending = pending_campaigns(root, seal)
    row["warmup_seconds"] = warm_worker(worker, root, pending, row["id"])
    persist()
    for arm, repeat, contract, offsets, run, staging in pending:
        stage = staging / uuid4().hex
        save(
            stage / "started.json",
            dict(
                id=stage.name,
                session_id=row["id"],
                arm=arm,
                campaign=repeat,
                seal_sha256=seal["sha256"],
                started_unix_s=time(),
            ),
        )
        try:
            artifacts = LiveArtifacts(worker, contract, repeat)
            report = live_attempt(stage, repeat, contract, offsets, artifacts)
            _, inventory, _ = attempt_evidence(stage, offsets, contract, repeat)
            save(stage / "complete.json", dict(seal_sha256=seal["sha256"], artifacts=inventory))
            stage.rename(run)
        except (KeyboardInterrupt, Exception) as exc:
            if stage.exists() and not (stage / "complete.json").exists():
                classification = (
                    "keyboard_interrupt" if isinstance(exc, KeyboardInterrupt) else "driver_error"
                )
                retain_interruption(
                    root,
                    stage,
                    getattr(exc, "classification", classification),
                    str(exc) or classification,
                )
            raise
        print(arm, repeat, report["status"], len(report["realizations"]), flush=True)


def runtime_identity(device):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".pyrite-deployment.json"
    revision = (
        read_json(manifest)["revision"]
        if manifest.is_file()
        else subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            text=True,
        ).strip()
    )
    return dict(
        reducer_revision=revision,
        platform=platform.platform(),
        reducer_lock=file_sha256(Path("pixi.lock")),
        worker_device=device,
    )


def check_reservation(worker, root, bundle, runtime):
    seal = open_seal(root)
    if seal["inputs"] != input_digests(bundle) or seal["scripts"] != harness_digests():
        raise ValueError("input or harness digests differ from the run seal")
    # Re-query the science worker for every reserved stream before allowing scoring.
    fresh = declare(worker, bundle, runtime)
    if fresh["sha256"] != seal["sha256"]:
        raise ValueError("runtime or reserved streams differ from the run seal")
    return seal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("seal", "streams", "run", "resume", "audit"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--science", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.action != "audit" and args.science is None:
        parser.error("--science is required for worker actions")
    if args.action == "seal" and args.bundle is None:
        parser.error("--bundle is required to seal a run")
    signal.signal(signal.SIGTERM, interrupted_signal)
    with run_lock(root):
        if args.action == "audit":
            print(json.dumps(audit(root), indent=2, allow_nan=False))
            return
        science = args.science.resolve()
        if args.action == "seal":
            if (root / "seal.json").exists():
                raise FileExistsError(f"run is already sealed: {root}")
            bundle = archive_inputs(args.bundle.resolve(), root)
        else:
            bundle = root / "inputs" if args.bundle is None else args.bundle.resolve()
        if args.action in {"run", "resume"}:
            if args.action == "run" and any((root / "sessions").glob("*.json")):
                parser.error("run has already started; use resume")
            seal = open_seal(root)
            with (
                session(root, seal) as (row, persist),
                science_worker(bundle, science) as (worker, device),
            ):
                check_reservation(worker, root, bundle, runtime_identity(device))
                run_campaigns(worker, root, seal, row, persist)
            return
        with science_worker(bundle, science) as (worker, device):
            runtime = runtime_identity(device)
            if args.action == "seal":
                seal = declare(worker, bundle, runtime)
                save(root / "seal.json", seal)
            else:
                seal = check_reservation(worker, root, bundle, runtime)
        print(
            json.dumps(
                dict(
                    seal_sha256=seal["sha256"],
                    stream_sha256=seal["streams_sha256"],
                )
            )
        )


if __name__ == "__main__":
    main()
