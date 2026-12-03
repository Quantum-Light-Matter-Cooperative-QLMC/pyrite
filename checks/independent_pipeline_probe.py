"""One scorer versus two independent CPU-transport-to-GPU pipelines (#1631).

Private benchmark. Every arm runs the unmodified ``_CaseRun.gpu_pipeline``
loop of ``montecarlo.runner.scheduling`` (the production submission order,
bounded window and single scoring owner per process) and swaps only the
executor it constructs, so transport and joined scoring are the production
``_transport_case`` and ``_spectrum_with_recovery``:

=============  =========  ==================  ================  =====
arm            processes  producers/process   handoff           depth
=============  =========  ==================  ================  =====
``wide-proc``  1          2                   pickle and pipe   4
``wide-local`` 1          2                   in-process thread 4
``pair-proc``  2          1                   pickle and pipe   2
``pair-local`` 2          1                   in-process thread 2
=============  =========  ==================  ================  =====

``wide-proc`` is the production configuration with a persistent pool. The pair
arms split the seeds into disjoint halves, halve the CuPy pool cap
(``PYRITE_MC_GPU_SHARE=2``), halve the live window and split the CPU set.
``depth`` is the number of submitted transports; each scorer also holds the
payload it is scoring.

``bench`` is the driver. It spawns the pipeline processes (directly, or as
``srun`` steps holding Slurm GPU shards), releases them together and samples
process-tree PSS, cgroup memory, device memory and utilization. Each arm and
order runs one untimed warm batch, one parity batch, ``--samples`` timed
batches and one more parity batch. Timed batches digest spectra; parity batches
also digest the transport payload at receipt, which is too costly to time.
``--parity-all`` makes every batch a parity batch: an untimed digest audit.
``overbudget`` fills one shard allocation until a device allocation fails while
the other pipeline keeps scoring. ``limits`` prints the device and cgroup
limits seen by this process.

    python checks/independent_pipeline_probe.py bench --histories 1024 \\
        --cases 16 --samples 6 --out report.json [--shards 16]

Cases are the #1602 HOPG fixture (``checks/streamed_scoring_memory.py``, 30 keV,
seeds ``0..cases-1``). Measurement only: no executor, default or physics change.
"""

import argparse
import concurrent.futures as cf
import contextvars
import hashlib
import json
import os
import queue
import runpy
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "@@ "
GIB = 1 << 30
MIB = 1 << 20

# name -> (processes, producers per process, handoff, depth)
ARMS = {
    "wide-proc": (1, 2, "process", 4),
    "wide-local": (1, 2, "thread", 4),
    "pair-proc": (2, 1, "process", 2),
    "pair-local": (2, 1, "thread", 2),
}

# Payload timing and recovery bookkeeping, as in the #1602 strict digest.
_OPERATIONAL_KEYS = frozenset(
    (
        "_t_transport",
        "_t_worker_return",
        "_transport_gpu_oom_retries",
        "_recovery_events",
        "_recovery_path",
        "_t_spectrum",
    )
)


def now():
    """System-wide monotonic seconds, comparable across processes on Linux."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def send(**row):
    sys.stdout.write(PREFIX + json.dumps(row, default=float) + "\n")
    sys.stdout.flush()


# ---- digests and sizes ---------------------------------------------------------


def digest(value):
    """Hash scientific values in order; ignore private runtime/timing fields."""
    import numpy as np

    out = hashlib.sha256()

    def frame(data):
        out.update(len(data).to_bytes(8, "little"))
        out.update(data)

    def walk(item):
        if isinstance(item, Mapping):
            keys = sorted((key for key in item if key not in _OPERATIONAL_KEYS), key=repr)
            frame(b"mapping")
            frame(str(len(keys)).encode())
            for key in keys:
                walk(key)
                walk(item[key])
        elif isinstance(item, (list, tuple)):
            frame(b"sequence")
            frame(str(len(item)).encode())
            for element in item:
                walk(element)
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise TypeError("digest cannot hash object arrays")
            frame(b"ndarray")
            frame(repr((item.shape, item.dtype.descr)).encode())
            with np.nditer(
                item,
                flags=["external_loop", "buffered", "zerosize_ok"],
                op_flags=["readonly", "contig"],
                order="C",
                buffersize=16384,
            ) as blocks:
                for block in blocks:
                    out.update(memoryview(block).cast("B"))
        else:
            frame(type(item).__name__.encode())
            frame(repr(item).encode())

    walk(value)
    return out.hexdigest()


def array_bytes(value):
    """Host ndarray bytes reachable through mappings and sequences."""
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, Mapping):
        return sum(array_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(array_bytes(v) for v in value)
    return 0


# ---- limits --------------------------------------------------------------------


def cgroup_dir():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return Path("/sys/fs/cgroup") / line[3:].lstrip("/")
    return None


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def cgroup_levels():
    """``dmem.*`` and ``memory.*`` of this cgroup and its ancestors, tightest first."""
    rows, path = [], cgroup_dir()
    while path is not None and path != Path("/sys/fs/cgroup") and path != path.parent:
        row = {"cgroup": str(path)}
        for name in ("dmem.max", "dmem.min", "dmem.current", "memory.max", "memory.current"):
            if (text := _read(path / name)) is not None:
                row[name] = text
        rows.append(row)
        path = path.parent
    return rows


def device_record():
    """What the accelerator runtime and the CuPy pool advertise to this process."""
    from pyrite.montecarlo.runner import _RESOURCE_POLICY, BACKEND

    row = {
        "backend": BACKEND.name,
        "gpu": _RESOURCE_POLICY.gpu,
        "device_budget_bytes": _RESOURCE_POLICY.device_budget_bytes,
        "gpu_pool_fraction": _RESOURCE_POLICY.gpu_pool_fraction,
        "gpu_pool_share": _RESOURCE_POLICY.gpu_pool_share,
    }
    if _RESOURCE_POLICY.gpu:
        free, total = BACKEND.cp.cuda.runtime.memGetInfo()
        row.update(
            name=BACKEND.device.name,
            pci=BACKEND.cp.cuda.Device(0).pci_bus_id,
            total_bytes=BACKEND.device.total_memory_bytes,
            mem_info_free=int(free),
            mem_info_total=int(total),
        )
    return row


def pool_record():
    from pyrite.montecarlo.runner import _RESOURCE_POLICY, BACKEND

    if not _RESOURCE_POLICY.gpu:
        return {}
    pool = BACKEND.cp.get_default_memory_pool()
    return {
        "used_bytes": int(pool.used_bytes()),
        "reserved_bytes": int(pool.total_bytes()),
        "limit_bytes": int(pool.get_limit()),
    }


# ---- producer side -------------------------------------------------------------


def timed_transport(fn, case, *args, **kwargs):
    start = now()
    payload = fn(case, *args, **kwargs)
    return payload, {"start": start, "end": now(), "pid": os.getpid()}


def thread_transport(fn, pin, case, *args, **kwargs):
    """Transport on a pipeline thread: one Numba thread, core pinned per context."""
    import numba

    from pyrite.montecarlo.realization import core_pin_override

    numba.set_num_threads(1)
    with core_pin_override(pin):
        return timed_transport(fn, case, *args, **kwargs)


def warm_transport(case):
    from pyrite.montecarlo import runner

    runner._transport_case(case)
    return os.getpid()


def inherited_pin():
    """The pin ``_worker_init`` would put in a worker's environment."""
    from pyrite._util.env import env_value

    inherited = env_value("PYRITE_MC_TRANSPORT_CORE", "").strip().lower()
    return "lockstep" if inherited in ("", "auto", "cuda") else inherited


class Feed:
    """The executor ``gpu_pipeline`` sees; wraps one persistent pool."""

    def __init__(self, handoff, workers):
        self.handoff, self.workers = handoff, workers
        self.pin = inherited_pin()
        self.records = {}
        self.futures = []
        self.outstanding = 0
        self.payload_digests = None
        self.wire = False
        if handoff == "thread":
            self.inner = cf.ThreadPoolExecutor(workers, thread_name_prefix="transport")
        else:
            from pyrite.montecarlo._worker_bootstrap import _worker_init
            from pyrite.montecarlo.runner import _process_pool_kwargs

            self.inner = _PROCESS_POOL(
                max_workers=workers, initializer=_worker_init, **_process_pool_kwargs()
            )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        # The pool outlives the batch, but a failed batch still drains its
        # submitted transports, as production's executor shutdown does. The
        # outer futures resolve only after their done callback has finished.
        self.outstanding = sum(not f.done() for f in self.futures)
        cf.wait(self.futures)
        return False

    def submit(self, fn, case, *args, **kwargs):
        outer = cf.Future()
        record = self.records[int(case.get("seed"))] = {"submitted": now()}
        if self.handoff == "thread":
            context = contextvars.copy_context()
            inner = self.inner.submit(
                context.run, thread_transport, fn, self.pin, case, *args, **kwargs
            )
        else:
            inner = self.inner.submit(timed_transport, fn, case, *args, **kwargs)

        def done(future):
            received = now()
            if future.cancelled():
                outer.cancel()
                return
            if (error := future.exception()) is not None:
                outer.set_exception(error)
                return
            try:
                payload, meta = future.result()
                record.update(
                    transport_start=meta["start"],
                    transport_end=meta["end"],
                    received=received,
                    payload_bytes=array_bytes(payload),
                )
                if self.payload_digests is not None:
                    self.payload_digests[int(case.get("seed"))] = digest(payload)
                if self.wire:
                    from multiprocessing.reduction import ForkingPickler

                    record["wire_bytes"] = len(ForkingPickler.dumps(payload))
            except Exception as exc:  # concurrent.futures would only log it
                outer.set_exception(exc)
                return
            outer.set_result(payload)

        self.futures.append(outer)
        inner.add_done_callback(done)
        return outer


_PROCESS_POOL = cf.ProcessPoolExecutor


# ---- one pipeline process ------------------------------------------------------


class Pipeline:
    def __init__(self, args):
        from pyrite.montecarlo.runner import _RESOURCE_POLICY

        build = runpy.run_path(str(ROOT / "checks/streamed_scoring_memory.py"))["_case"]
        self.seeds = [int(s) for s in args.seeds.split(",")]
        self.cases = [build("hopg", args.histories, 30.0, 1.0e4, seed) for seed in self.seeds]
        self.tiny = build("hopg", 64, 30.0, 1.0e4, 0)
        self.workers = args.workers
        _RESOURCE_POLICY.pipeline_prefetch_ahead = args.depth - args.workers
        self.depth = args.depth
        self.feed = Feed(args.handoff, args.workers)
        cf.ProcessPoolExecutor = lambda max_workers, **_ignored: self._feed_for(max_workers)

    def _feed_for(self, max_workers):
        if max_workers != self.workers:
            raise RuntimeError(f"pipeline asked for {max_workers} workers, not {self.workers}")
        return self.feed

    def warm(self):
        start = now()
        if self.feed.handoff == "thread":
            warm_transport(self.tiny)
        else:
            seen = set()
            for _ in range(20):
                jobs = [
                    self.feed.inner.submit(warm_transport, self.tiny) for _ in range(self.workers)
                ]
                seen.update(job.result() for job in jobs)
                if len(seen) == self.workers:
                    break
        pool_start = now() - start
        row = self.batch(parity=False)
        if row["error"]:
            raise RuntimeError(f"warm batch failed: {row['error']}")
        return {"pool_start_s": pool_start, "warm_batch_s": row["end"] - row["start"]}

    def batch(self, parity, inject=None):
        """One pass of the production pipeline loop over this process's cases."""
        from pyrite.montecarlo import runner
        from pyrite.montecarlo.runner import scheduling

        count = len(self.cases)
        depth = scheduling._gpu_pipeline_prefetch(self.workers, count)
        if depth != min(self.depth, count):
            raise RuntimeError(f"host budget clamped the window to {depth}, wanted {self.depth}")
        self.feed.records = {}
        self.feed.futures = []
        self.feed.payload_digests = {} if parity else None
        self.feed.wire = parity and self.feed.handoff == "process"
        spectra, scored, delivered, timing = {}, {}, {}, []

        def callback(i, case, out):
            seed = int(case.get("seed"))
            delivered[seed] = now()
            spectra[seed] = digest(out)

        run = scheduling._CaseRun(
            self.cases,
            progress_label="probe",
            show_bars=False,
            callback=callback,
            should_stop=None,
            engine="gpu",
            use_gpu=True,
            keep_results=False,
            on_timing=timing.append,
            on_activity=None,
            transport_only=False,
            trajectory_capture=None,
            observation_directions=None,
            fallback_reason=None,
        )
        score = run._pipeline_spectrum

        def timed_score(i, tp, learned):
            seed = self.seeds[i]
            if inject is not None:
                inject(i)
            start = now()
            out = score(i, tp, learned)
            scored[seed] = (start, now())
            return out

        run._pipeline_spectrum = timed_score
        error = None
        start = now()
        pool = {}
        try:
            run.gpu_pipeline(self.workers)
            if runner._RESOURCE_POLICY.gpu:
                runner.BACKEND.synchronize()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        end = now()
        try:  # a lost device context also fails the allocator queries
            pool = pool_record()
        except Exception as exc:
            error = error or f"{type(exc).__name__}: {exc}"
        retries = [
            {k: row[k] for k in ("gpu_oom_retry_count", "backend_fallback_reason") if row.get(k)}
            for row in timing
        ]
        for seed, record in self.feed.records.items():
            if seed in scored:
                record["score_start"], record["score_end"] = scored[seed]
            if seed in delivered:
                record["delivered"] = delivered[seed]
        row = {
            "start": start,
            "end": end,
            "error": error,
            "submitted": len(self.feed.records),
            # Transports still running when the loop left the executor; the
            # executor then drained them before this report.
            "outstanding_at_exit": self.feed.outstanding,
            "undrained": sum(not f.done() for f in self.feed.futures),
            "delivered": len(delivered),
            "cases": count,
            "window": depth,
            "spectrum_digests": spectra,
            "records": self.feed.records,
            "retries": [r for r in retries if r],
            "pool": pool,
        }
        if parity:
            row["payload_digests"] = self.feed.payload_digests
        return row

    def overbudget(self, args):
        """Hold device memory up to the allocation failure, then let scoring meet it.

        The blocks stay held after the failed batch until ``release``.
        """
        from pyrite.montecarlo.runner import BACKEND

        cp = BACKEND.cp
        self.held, report = [], {"ceiling_bytes": args["ceiling_bytes"]}

        def inject(i):
            if i != 1:
                return
            cp.get_default_memory_pool().free_all_blocks()
            report["dmem_before"] = cgroup_levels()
            report.update(fill_device(self.held, args["ceiling_bytes"]))
            report["dmem_at_limit"] = cgroup_levels()
            report["pool_at_limit"] = pool_record()
            report["filled_at"] = now()

        try:
            row = self.batch(parity=True, inject=inject)
        except Exception as exc:  # the failure may escape the pipeline's own guard
            row = {"error": f"{type(exc).__name__}: {exc}"}
        report["batch"] = row
        return report

    def release(self, args):
        """Drop the held blocks, then show the same bytes can be allocated again."""
        from pyrite.montecarlo.runner import BACKEND

        cp = BACKEND.cp
        report = {"dmem_still_held": cgroup_levels()}
        self.held.clear()
        cp.get_default_memory_pool().free_all_blocks()
        cp.cuda.get_current_stream().synchronize()
        report["dmem_after_release"] = cgroup_levels()
        report["pool_after_release"] = pool_record()
        again = []
        report["refill"] = fill_device(again, args["ceiling_bytes"])
        again.clear()
        cp.cuda.get_current_stream().synchronize()
        return report


def fill_device(held, ceiling):
    """Allocate and touch device blocks outside the pool until one fails or ``ceiling``."""
    from pyrite.montecarlo.runner import BACKEND

    cp = BACKEND.cp
    total, errors = 0, {}
    for size in (256 * MIB, 16 * MIB, MIB):
        while total + size <= ceiling:
            try:
                block = cp.cuda.memory.Memory(size)
                cp.cuda.runtime.memset(block.ptr, 1, size)
                cp.cuda.get_current_stream().synchronize()
            except Exception as exc:
                errors[str(size)] = f"{type(exc).__name__}: {exc}"
                break
            held.append(block)
            total += size
    return {"held_bytes": total, "reached_ceiling": not errors, "allocation_errors": errors}


def pipeline_main(args):
    if args.cpus:
        os.sched_setaffinity(0, [int(c) for c in args.cpus.split(",")])
    started = now()
    before = cgroup_levels()
    pipeline = Pipeline(args)
    device = device_record()
    initialised = now() - started
    warm = pipeline.warm()
    send(
        event="ready",
        pid=os.getpid(),
        device=device,
        cgroup_before=before,
        cgroup=cgroup_levels(),
        affinity=sorted(os.sched_getaffinity(0)),
        env={k: v for k, v in os.environ.items() if k.startswith("SLURM_SHARD")},
        pool=pool_record(),
        init_s=initialised,
        window=pipeline.depth,
        **warm,
    )
    for line in sys.stdin:
        command = json.loads(line)
        if command["cmd"] == "exit":
            break
        if command["cmd"] == "batch":
            send(event="batch", **pipeline.batch(parity=command["parity"]))
        elif command["cmd"] == "overbudget":
            send(event="overbudget", **pipeline.overbudget(command))
        elif command["cmd"] == "release":
            send(event="release", **pipeline.release(command))
    pipeline.feed.inner.shutdown(wait=True)
    send(event="exit", cgroup=cgroup_levels())


# ---- driver --------------------------------------------------------------------


class Child:
    def __init__(self, command, env, log):
        self.log = open(log, "ab")  # noqa: SIM115 -- held open for the child's lifetime
        self.process = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
        )
        self.rows = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            if line.startswith(PREFIX):
                self.rows.put(json.loads(line[len(PREFIX) :]))
            else:
                self.log.write(line.encode())
        self.rows.put(None)

    def command(self, **row):
        self.process.stdin.write(json.dumps(row) + "\n")
        self.process.stdin.flush()

    def expect(self, event, timeout=900):
        row = self.rows.get(timeout=timeout)
        if row is None:
            raise RuntimeError(
                f"pipeline exited (rc={self.process.wait()}) while waiting for {event}; see its log"
            )
        if row["event"] != event:
            raise RuntimeError(f"expected {event}, got {row['event']}")
        return row

    def abort(self):
        """Stop the child; SIGTERM lets ``srun`` end its step and release shards."""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()

    def close(self):
        if self.process.poll() is None:
            self.command(cmd="exit")
            self.expect("exit")
        code = self.process.wait(timeout=300)
        self.log.close()
        return code


class Sampler:
    """Peaks of host and device memory, and GPU activity, while a batch runs."""

    def __init__(self, interval=0.02, pss_every=5):
        self.interval, self.pss_every = interval, pss_every
        cards = sorted(Path("/sys/class/drm").glob("card[0-9]*/device"))
        self.card = next((c for c in cards if (c / "gpu_busy_percent").exists()), None)
        cg = cgroup_dir()
        if cg is None:
            raise SystemExit("needs a cgroup v2 hierarchy (no 0:: line in /proc/self/cgroup)")
        # The job cgroup holds every step; fall back to this process's own.
        self.cgroup = next((p for p in [cg, *cg.parents] if p.name.startswith("job_")), cg)

    def _pids(self):
        """Every other process of this job: pipelines, workers and ``srun``."""
        pids = set()
        for procs in self.cgroup.rglob("cgroup.procs"):
            pids.update(int(p) for p in (_read(procs) or "").split())
        return pids - {os.getpid()}

    def sample(self, pss=True):
        import psutil

        row = {"kfd_vram": {}}
        pids = self._pids()
        if pss:
            row["pss"] = 0
            for pid in pids:
                try:
                    row["pss"] += psutil.Process(pid).memory_full_info().pss
                except (psutil.Error, AttributeError):
                    continue
        for pid in pids:
            kfd = Path("/sys/class/kfd/kfd/proc") / str(pid)
            if used := sum(int(_read(f) or 0) for f in kfd.glob("vram_*")):
                row["kfd_vram"][pid] = used
        row["cgroup_memory"] = int(_read(self.cgroup / "memory.current") or 0)
        for line in (_read(self.cgroup / "dmem.current") or "").splitlines():
            region, _, value = line.rpartition(" ")
            if region.endswith("vram"):
                row["cgroup_dmem_vram"] = int(value)
        if self.card is not None:
            for key, name in (
                ("vram_used", "mem_info_vram_used"),
                ("gtt_used", "mem_info_gtt_used"),
                ("busy_percent", "gpu_busy_percent"),
            ):
                if (text := _read(self.card / name)) is not None:
                    row[key] = int(text)
        return row

    def _run(self):
        count = 0
        while not self._stop.wait(self.interval):
            count += 1
            self.rows.append(self.sample(pss=count % self.pss_every == 0))

    def __enter__(self):
        self.rows = []
        self._stop = threading.Event()
        self.rows.append(self.sample())
        self._thread = threading.Thread(target=self._run)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()

    def report(self):
        rows = self.rows
        peak = {
            key: max(r.get(key, 0) for r in rows)
            for key in ("pss", "cgroup_memory", "cgroup_dmem_vram", "vram_used", "gtt_used")
        }
        per_process = {}
        for r in rows:
            for pid, used in r["kfd_vram"].items():
                per_process[pid] = max(per_process.get(pid, 0), used)
        peak["kfd_vram_by_pid"] = per_process
        peak["kfd_vram_sum"] = max(sum(r["kfd_vram"].values()) for r in rows)
        busy = [r["busy_percent"] for r in rows if "busy_percent" in r]
        return {
            "samples": len(rows),
            "peak_bytes": peak,
            "gpu_busy_percent_mean": sum(busy) / len(busy) if busy else None,
        }

    def baseline(self):
        return self.sample()


def union_length(intervals):
    total, last = 0.0, None
    for start, end in sorted(intervals):
        if last is None or start > last:
            total, last = total + end - start, end
        elif end > last:
            total, last = total + end - last, end
    return total


def summarise(rows):
    """Aggregate one simultaneously released batch across its pipelines."""
    start = min(r["start"] for r in rows)
    end = max(r["end"] for r in rows)
    wall = end - start
    scoring = [
        [(v["score_start"], v["score_end"]) for v in r["records"].values() if "score_end" in v]
        for r in rows
    ]
    busy = [union_length(s) for s in scoring]
    union = union_length([i for s in scoring for i in s])
    latency, transport, handoff = [], [], []
    for r in rows:
        for v in r["records"].values():
            if "delivered" in v:
                latency.append(v["delivered"] - v["submitted"])
                transport.append(v["transport_end"] - v["transport_start"])
                handoff.append(v["received"] - v["transport_end"])
    return {
        "wall_s": wall,
        "release_skew_s": max(r["start"] for r in rows) - start,
        "finish_skew_s": end - min(r["end"] for r in rows),
        "delivered": sum(r["delivered"] for r in rows),
        "cases": sum(r["cases"] for r in rows),
        "scorer_busy_s": busy,
        "scorer_union_s": union,
        "scorer_overlap_s": sum(busy) - union,
        "latency_s": latency,
        "transport_s": transport,
        "handoff_s": handoff,
        "payload_bytes": sum(
            v.get("payload_bytes", 0) for r in rows for v in r["records"].values()
        ),
        "wire_bytes": sum(v.get("wire_bytes", 0) for r in rows for v in r["records"].values()),
    }


class Parity:
    """Every digest against the first one seen for its seed."""

    def __init__(self, reference):
        self.reference = reference or {"payload": {}, "spectrum": {}}
        self.checked = {"payload": 0, "spectrum": 0}
        self.mismatches = []

    def check(self, rows, label):
        for row in rows:
            for kind in ("payload", "spectrum"):
                for seed, value in row.get(f"{kind}_digests", {}).items():
                    expected = self.reference[kind].setdefault(str(seed), value)
                    self.checked[kind] += 1
                    if value != expected:
                        self.mismatches.append({"kind": kind, "seed": seed, "batch": label})


def child_env(pipelines):
    env = dict(os.environ)
    env["PYRITE_MC_GPU_SHARE"] = str(pipelines)
    return env


def cpu_split(pipelines):
    """Disjoint halves of this job's CPUs, by physical core."""
    cpus = sorted(os.sched_getaffinity(0))
    if pipelines == 1:
        return [cpus]
    cores = {}
    for cpu in cpus:
        siblings = _read(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"))
        cores.setdefault(siblings or str(cpu), []).append(cpu)
    groups = list(cores.values())
    return [sorted(c for g in groups[i::pipelines] for c in g) for i in range(pipelines)]


def spawn(args, arm, shards, workdir, tag):
    """Start the arm's pipeline processes; ``shards`` lists each one's Slurm shards."""
    pipelines, workers, handoff, depth = ARMS[arm]
    seeds = list(range(args.cases))
    split = cpu_split(pipelines)
    children = []
    for index in range(pipelines):
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "pipeline",
            "--handoff",
            handoff,
            "--workers",
            str(workers),
            "--depth",
            str(depth),
            "--histories",
            str(args.histories),
            "--seeds",
            ",".join(map(str, seeds[index::pipelines])),
        ]
        if shards:
            # Slurm binds the step's CPUs; the shard count sets its device memory.
            command = [
                "srun",
                "--exact",
                "--unbuffered",
                "--ntasks=1",
                f"--cpus-per-task={len(split[index])}",
                f"--mem={args.step_mem}",
                # Steps accept only the untyped form on Slurm 26.11.
                f"--gres=shard:{shards[index]}",
                *command,
            ]
        else:
            command += ["--cpus", ",".join(map(str, split[index]))]
        children.append(Child(command, child_env(pipelines), workdir / f"{tag}-{arm}-{index}.log"))
    return children


def together(children, event, **command):
    for child in children:
        child.command(**command)
    return [child.expect(event) for child in children]


def run_arm(args, arm, shards, workdir, tag, sampler, parity):
    idle = sampler.baseline()
    start = now()
    children = spawn(args, arm, shards, workdir, tag)
    try:
        ready = [child.expect("ready") for child in children]
        startup = now() - start
        resident = sampler.baseline()
        report = {
            "arm": arm,
            "shards": shards,
            "startup_s": startup,
            "ready": ready,
            "idle": idle,
            "warmed_resident": resident,
            "timed": [],
            "parity": [],
        }

        def batch(is_parity):
            with sampler as sample:
                rows = together(children, "batch", cmd="batch", parity=is_parity)
            parity.check(rows, f"{tag}/{arm}")
            for row in rows:
                if (
                    row["error"]
                    or row["undrained"]
                    or row["outstanding_at_exit"]
                    or row["delivered"] != row["cases"]
                ):
                    raise RuntimeError(
                        f"{arm}: {row['delivered']}/{row['cases']} delivered, "
                        f"{row['outstanding_at_exit']} outstanding at exit, "
                        f"{row['undrained']} undrained, error={row['error']}"
                    )
            out = summarise(rows)
            out["memory"] = sample.report()
            out["pools"] = [r["pool"] for r in rows]
            out["retries"] = [r["retries"] for r in rows]
            return out

        report["parity"].append(batch(True))
        report["timed"] = [batch(args.parity_all) for _ in range(args.samples)]
        report["parity"].append(batch(True))
    except BaseException:
        for child in children:
            child.abort()
        raise
    report["exit_codes"] = [child.close() for child in children]
    report["after_exit"] = sampler.baseline()
    return report


def bench(args):
    out = Path(args.out)
    workdir = out.parent / (out.stem + "-logs")
    workdir.mkdir(parents=True, exist_ok=True)
    reference = json.loads(Path(args.reference).read_text())["digests"] if args.reference else None
    parity = Parity(reference)
    sampler = Sampler()
    shards = None
    if args.shards:
        shards = [args.shards, args.shards]
    arms = args.arms.split(",")
    if shards and any(ARMS[a][0] != 2 for a in arms):
        raise SystemExit("--shards applies to the pair arms")
    orders = args.orders.split(",")
    if bad := set(orders) - {"forward", "reverse"}:
        raise SystemExit(f"--orders takes forward and reverse, not {sorted(bad)}")
    report = environment(args)
    report["parity_all"] = args.parity_all
    report["runs"] = []
    for order in orders:
        for arm in arms if order == "forward" else arms[::-1]:
            tag = f"{order}"
            run = run_arm(args, arm, shards, workdir, tag, sampler, parity)
            run["order"] = order
            report["runs"].append(run)
            walls = [b["wall_s"] for b in run["timed"]]
            print(f"{order:8s} {arm:11s} wall_s={[round(w, 4) for w in walls]}", flush=True)
            report["digests"] = parity.reference
            report["parity_checked"] = parity.checked
            report["parity_mismatches"] = parity.mismatches
            out.write_text(json.dumps(report, default=float))
    if parity.mismatches:
        raise SystemExit(f"digest mismatches: {parity.mismatches[:5]}")
    print(f"parity ok: {parity.checked}", flush=True)


def _ask(child, event, **command):
    """One request; a dead or silent pipeline becomes ``{"error": ...}``."""
    try:
        child.command(**command)
        return child.expect(event, timeout=300)
    except queue.Empty as error:
        # Its late reply would answer the next request: stop the child, so
        # later requests see it exited.
        child.process.kill()
        return {"event": event, "error": f"{type(error).__name__}: {error}"}
    except (OSError, RuntimeError) as error:
        return {"event": event, "error": f"{type(error).__name__}: {error}"}


def _brief(row):
    keys = ("start", "end", "delivered", "cases", "error", "outstanding_at_exit", "undrained")
    return {k: row.get(k) for k in keys}


def overbudget(args):
    """Fail one shard allocation under load and record what the peer does."""
    out = Path(args.out)
    workdir = out.parent / (out.stem + "-logs")
    workdir.mkdir(parents=True, exist_ok=True)
    parity = Parity(json.loads(Path(args.reference).read_text())["digests"])
    sampler = Sampler()
    shards = [args.victim_shards, args.shards]
    report = environment(args)
    report.update(arm=args.arms, shards=shards, idle=sampler.baseline())
    victim, peer = children = spawn(args, args.arms, shards, workdir, "overbudget")
    try:
        report["ready"] = [child.expect("ready") for child in children]
        parity.check(together(children, "batch", cmd="batch", parity=True), "before")
        ceiling = args.victim_shards * args.shard_mib * MIB + args.margin_mib * MIB
        if args.no_fill:  # control: the same sequence with nothing held
            ceiling = 0
        with sampler as sample:
            victim.command(cmd="overbudget", ceiling_bytes=ceiling)
            during = []
            while victim.rows.empty():
                during.append(_ask(peer, "batch", cmd="batch", parity=True))
                if during[-1]["error"]:
                    break
            failed = victim.expect("overbudget")
        report["memory"] = sample.report()
        report["victim"] = failed
        # The failed pipeline still holds its cap while the peer runs again.
        held = []
        for _ in range(2):
            if any(r["error"] for r in during + held):
                break
            held.append(_ask(peer, "batch", cmd="batch", parity=True))
        report["held_sample"] = sampler.baseline()
        report["release"] = _ask(victim, "release", cmd="release", ceiling_bytes=ceiling)
        after = {
            name: _ask(child, "batch", cmd="batch", parity=True)
            for name, child in (("victim", victim), ("peer", peer))
        }
        parity.check(during, "peer-during")
        parity.check(held, "peer-while-held")
        parity.check([failed["batch"]], "victim-partial")
        for name, row in after.items():
            parity.check([row], f"{name}-after")
        report["peer_batches"] = [_brief(r) for r in during]
        report["peer_batches_while_held"] = [_brief(r) for r in held]
        report["after_failure"] = {name: _brief(row) for name, row in after.items()}
        report["exit_codes"] = []
        for child in children:
            try:
                report["exit_codes"].append(child.close())
            except (OSError, RuntimeError, queue.Empty, subprocess.TimeoutExpired) as error:
                child.abort()
                report["exit_codes"].append(f"{type(error).__name__}: {error}")
    except BaseException as error:
        report["driver_error"] = f"{type(error).__name__}: {error}"
        report["parity_mismatches"] = parity.mismatches
        out.write_text(json.dumps(report, default=float))
        for child in children:
            child.abort()
        raise
    report["after_exit"] = sampler.baseline()
    report["parity_checked"] = parity.checked
    report["parity_mismatches"] = parity.mismatches
    out.write_text(json.dumps(report, default=float))
    peer_errors = [r["error"] for r in during + held + [after["peer"]] if r["error"]]
    print(
        f"victim error={failed['batch'].get('error')} delivered={failed['batch'].get('delivered')}; "
        f"peer batches={len(during)}+{len(held)} peer error={peer_errors[:1]} "
        f"exit={report['exit_codes']} mismatches={len(parity.mismatches)}",
        flush=True,
    )
    if parity.mismatches:
        raise SystemExit(f"digest mismatches: {parity.mismatches[:5]}")


def environment(args):
    def git_sha():
        if sha := os.environ.get("CODE_SHA"):
            return sha
        if text := _read(ROOT / "CODE_SHA"):
            return text
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()

    return {
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "source_sha": git_sha(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": sys.version,
        "gil": getattr(sys, "_is_gil_enabled", lambda: True)(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "driver_cgroup": cgroup_levels(),
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(("PYRITE_MC", "PYRITE_MATH", "NUMBA", "OMP_", "SLURM_JOB"))
        },
    }


def limits(args):
    """Advertised and enforced device limits; optionally allocate up to a ceiling."""
    sampler = Sampler()
    row = {"cgroup": cgroup_levels(), "device": device_record()}
    row["env"] = {k: v for k, v in os.environ.items() if k.startswith("SLURM_SHARD")}
    if args.allocate_mib:
        held = []
        row["before"] = sampler.baseline()
        row["fill"] = fill_device(held, args.allocate_mib * MIB)
        row["at_ceiling"] = sampler.baseline()
        row["cgroup_at_ceiling"] = cgroup_levels()
        held.clear()
        row["after_release"] = sampler.baseline()
    print(json.dumps(row, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    one = sub.add_parser("pipeline")
    one.add_argument("--handoff", choices=("process", "thread"), required=True)
    one.add_argument("--workers", type=int, required=True)
    one.add_argument("--depth", type=int, required=True)
    one.add_argument("--histories", type=int, required=True)
    one.add_argument("--seeds", required=True)
    one.add_argument("--cpus")
    one.set_defaults(func=pipeline_main)

    for name, func in (("bench", bench), ("overbudget", overbudget)):
        mode = sub.add_parser(name)
        mode.add_argument("--histories", type=int, required=True)
        mode.add_argument("--cases", type=int, required=True)
        mode.add_argument("--out", required=True)
        mode.add_argument("--reference", required=name == "overbudget")
        mode.add_argument("--shards", type=int, required=name == "overbudget")
        mode.add_argument("--step-mem", default="10G")
        mode.set_defaults(func=func)
        if name == "bench":
            mode.add_argument("--samples", type=int, default=6)
            mode.add_argument("--arms", default=",".join(ARMS))
            mode.add_argument("--orders", default="forward,reverse")
            mode.add_argument(
                "--parity-all",
                action="store_true",
                help="digest payloads in every batch too; walls are then not rates",
            )
        else:
            mode.add_argument("--arms", default="pair-local", choices=("pair-local", "pair-proc"))
            mode.add_argument("--victim-shards", type=int, default=4)
            mode.add_argument("--shard-mib", type=int, default=1024)
            mode.add_argument("--margin-mib", type=int, default=1024)
            mode.add_argument("--no-fill", action="store_true")

    probe = sub.add_parser("limits")
    probe.add_argument("--allocate-mib", type=int, default=0)
    probe.set_defaults(func=limits)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
