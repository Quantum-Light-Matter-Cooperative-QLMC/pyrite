"""Thread-fed versus process-fed CPU transport behind the GPU scoring pipeline (#1595).

Runs the unmodified ``run_cases(engine="gpu")`` pipeline loop
(``_CaseRun.gpu_pipeline``) and swaps only the executor it constructs, so the
prefetch window, submission order, in-flight limit and the single scoring
owner are identical in every arm:

``procs-cold``
    A fresh process pool per batch, as production builds it.
``procs-warm``
    One process pool warmed before the timed batches and reused by them, so
    the batches exclude pool startup.
``threads``
    A disposable ``ThreadPoolExecutor`` in the driver process. Each task runs
    in a copy of the submitting context, sets one Numba thread and pins the
    transport core with ``realization.core_pin_override`` (the per-context
    form of ``_worker_init``'s environment pin). Scoring stays on the driver.
    Unlike the process arms, threads transport on the driver's array backend.

Every task records its CPU transport interval and resolved core; the driver
records handoff (transport end to driver receipt: pickling, the pipe and
unpickling in the process arms), driver wait, GPU scoring time, startup (pool
creation to first task start) and peak tree PSS/USS. Process workers also
print per-result pickle time, wire bytes and PSS, and the driver prints
unpickle time. The first sample of each invocation also hashes every payload
and spectrum by seed, excluding ``_``-prefixed and wall-clock keys.

    PYRITE_MC_BACKEND=rocm PYRITE_MC_TRANSPORT_CORE=per-electron \\
    pixi run python scripts/thread_fed_pipeline_probe.py ARM NE CASES WORKERS [SAMPLES]
    pixi run python scripts/thread_fed_pipeline_probe.py trials NE CASES WORKERS

``ARM`` is ``procs-cold``, ``procs-warm`` or ``threads``. ``trials`` runs the
bounded-submission, cancellation and worker-failure trials on the
``procs-cold`` and ``threads`` executors. Cases are the #611/#1458 HOPG slab
(``checks/streamed_scoring_memory.py``, 30 keV) with seeds ``0..CASES-1``.
``PROBE_LOCAL_SMOKE=1`` lets a host without an accelerator drive the
pipeline loop on the NumPy spectrum path (smoke only, not a measurement).
Output is one JSON object per line. Measurement only: no executor, default or
physics changes.
"""

import concurrent.futures as cf
import contextvars
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import Future
from concurrent.futures.process import _ResultItem
from functools import partial
from multiprocessing.reduction import ForkingPickler
from pathlib import Path

_REAL_PROCESS_POOL = cf.ProcessPoolExecutor
ROOT = Path(__file__).resolve().parents[1]
_ORIGINAL_DUMPS = ForkingPickler.dumps
_ORIGINAL_LOADS = ForkingPickler.loads
_PROCESS_WORKER = False
_SCORING: list[float] = []


def emit(**row):
    print(json.dumps(row, default=float), flush=True)


# ---- digests ------------------------------------------------------------------


def _timing_key(key):
    key = str(key)
    return key.startswith("_") or "seconds" in key or "wall" in key


def digest(obj):
    import numpy as np

    h = hashlib.sha256()

    def walk(x):
        if isinstance(x, dict):
            for k in sorted(x, key=str):
                if _timing_key(k):
                    continue
                h.update(str(k).encode())
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif isinstance(x, np.ndarray):
            h.update(str(x.dtype).encode())
            h.update(np.ascontiguousarray(x).tobytes())
        elif hasattr(x, "get") and hasattr(x, "shape"):  # device array
            walk(x.get())
        else:
            h.update(repr(x).encode())

    walk(obj)
    return h.hexdigest()[:16]


# ---- worker side ----------------------------------------------------------------


def _kfd_open():
    for fd in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{fd}") in ("/dev/kfd", "/dev/nvidiactl"):
                return True
        except OSError:
            pass
    return False


def timed_transport(fn, fail_seed, case, *args, **kwargs):
    """One transport task; returns ``(payload, meta)``."""
    from pyrite.montecarlo import runner

    start = time.perf_counter()
    if fail_seed is not None and case.get("seed") == fail_seed:
        raise RuntimeError(f"injected transport failure for seed {fail_seed}")
    core = runner._case_transport_core(case, "auto")
    payload = fn(case, *args, **kwargs)
    end = time.perf_counter()
    meta = {
        "seed": case.get("seed"),
        "pid": os.getpid(),
        "thread": threading.get_ident(),
        "core": core,
        "start": start,
        "end": end,
        "transport_s": end - start,
    }
    if _PROCESS_WORKER:
        import psutil

        meta["worker_pss_MiB"] = psutil.Process().memory_full_info().pss / 2**20
        meta["device_fd_open"] = _kfd_open()
        meta["cupy_imported"] = "cupy" in sys.modules
    return payload, meta


def thread_transport(fn, fail_seed, pin, case, *args, **kwargs):
    """Transport on a driver thread: one Numba thread, CPU core pinned per context."""
    import numba

    from pyrite.montecarlo.realization import core_pin_override

    numba.set_num_threads(1)  # thread-local in Numba
    with core_pin_override(pin):
        return timed_transport(fn, fail_seed, case, *args, **kwargs)


def probe_worker_init(*initargs):
    """``_worker_init`` plus a timed result pickler."""
    global _PROCESS_WORKER
    import psutil

    from pyrite.montecarlo._worker_bootstrap import _worker_init

    _worker_init(*initargs)
    _PROCESS_WORKER = True
    process = psutil.Process()

    def dumps(cls, item, protocol=None):
        start = time.perf_counter()
        encoded = _ORIGINAL_DUMPS(item, protocol)
        elapsed = time.perf_counter() - start
        if isinstance(item, _ResultItem) and item.exception is None:
            emit(
                event="pickle",
                pid=process.pid,
                wire_bytes=len(encoded),
                pickle_s=elapsed,
                worker_pss_MiB=process.memory_full_info().pss / 2**20,
            )
        return encoded

    ForkingPickler.dumps = classmethod(dumps)


def tiny_transport(case):
    from pyrite.montecarlo import runner

    runner._transport_case(case)
    return os.getpid()


# ---- driver side ----------------------------------------------------------------


def driver_loads(data):
    start = time.perf_counter()
    item = _ORIGINAL_LOADS(data)
    elapsed = time.perf_counter() - start
    if isinstance(item, _ResultItem) and item.exception is None:
        emit(event="unpickle", unpickle_s=elapsed)
    return item


def inherited_pin():
    """The pin ``_worker_init`` would put in a worker's environment."""
    from pyrite._util.env import env_value

    inherited = env_value("PYRITE_MC_TRANSPORT_CORE", "").strip().lower()
    return "lockstep" if inherited in ("", "auto", "cuda") else inherited


def new_process_pool(workers):
    from pyrite.montecarlo.runner import _process_pool_kwargs, _transport_worker_initargs

    return _REAL_PROCESS_POOL(
        max_workers=workers,
        initializer=probe_worker_init,
        initargs=_transport_worker_initargs(),
        **_process_pool_kwargs(cpu_backend=True),
    )


class FedExecutor:
    """The executor ``gpu_pipeline`` sees: wraps a process or thread pool."""

    def __init__(self, arm, inner, *, keep_open=False, fail_seed=None, hash_payloads=False):
        self.arm, self.inner = arm, inner
        self.keep_open, self.fail_seed, self.hash_payloads = keep_open, fail_seed, hash_payloads
        self.created = time.perf_counter()
        self.pin = inherited_pin()
        self.records, self.payload_digests = [], {}
        self.submitted = self.cancelled = self.failed = 0
        self.error_at = None
        self.lock = threading.Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        # Production's ``with ProcessPoolExecutor`` waits for queued work on an
        # error; the thread prototype cancels everything not yet started.
        if exc_type is not None or not self.keep_open:
            self.inner.shutdown(wait=True, cancel_futures=self.arm == "threads")
        return False

    def submit(self, fn, case, *args, **kwargs):
        outer = Future()
        submitted = time.perf_counter()
        if self.arm == "threads":
            ctx = contextvars.copy_context()
            inner = self.inner.submit(
                ctx.run, thread_transport, fn, self.fail_seed, self.pin, case, *args, **kwargs
            )
        else:
            inner = self.inner.submit(timed_transport, fn, self.fail_seed, case, *args, **kwargs)
        with self.lock:
            self.submitted += 1

        def done(f):
            received = time.perf_counter()
            if f.cancelled():
                with self.lock:
                    self.cancelled += 1
                outer.cancel()
                return
            exc = f.exception()
            if exc is not None:
                with self.lock:
                    self.failed += 1
                    self.error_at = self.error_at or received
                outer.set_exception(exc)
                return
            payload, meta = f.result()
            meta.update(submitted=submitted, received=received, handoff_s=received - meta["end"])
            if self.hash_payloads:
                self.payload_digests[meta["seed"]] = digest(payload)
            with self.lock:
                self.records.append(meta)
            outer.set_result(payload)

        inner.add_done_callback(done)
        return outer


class PssSampler:
    """Peak summed PSS/USS (MiB) of this process and its children while running."""

    def __init__(self, interval=0.05):
        self.peak = self.peak_uss = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self):
        import psutil

        me = psutil.Process()
        pss = uss = 0
        for proc in [me, *me.children(recursive=True)]:
            try:
                info = proc.memory_full_info()
                pss, uss = pss + info.pss, uss + info.uss
            except (psutil.Error, AttributeError):
                pass
        self.peak = max(self.peak, pss / 2**20)
        self.peak_uss = max(self.peak_uss, uss / 2**20)

    def _run(self):
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(0.05)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self._sample()


def build_cases(ne, count):
    import runpy

    build = runpy.run_path(str(ROOT / "checks/streamed_scoring_memory.py"))["_case"]
    return [build("hopg", ne, 30.0, 1.0e4, seed) for seed in range(count)]


class Pipeline:
    """Installs one arm's executor where ``gpu_pipeline`` constructs its pool."""

    def __init__(self, arm, workers):
        from pyrite.montecarlo.runner.scheduling import _CaseRun

        self.arm, self.workers = arm, workers
        self.warm_pool = None
        self.last = None
        self.delivered = 0
        if not getattr(_CaseRun._pipeline_spectrum, "probe_timed", False):
            original = _CaseRun._pipeline_spectrum

            def timed_spectrum(run, i, tp, learned):
                start = time.perf_counter()
                out = original(run, i, tp, learned)
                _SCORING.append(time.perf_counter() - start)
                return out

            timed_spectrum.probe_timed = True
            _CaseRun._pipeline_spectrum = timed_spectrum
        cf.ProcessPoolExecutor = self.factory
        ForkingPickler.loads = staticmethod(driver_loads)

    def factory(self, max_workers, **_ignored):
        assert max_workers == self.workers, (max_workers, self.workers)
        options = self.options
        if self.arm == "threads":
            inner = cf.ThreadPoolExecutor(max_workers, thread_name_prefix="transport")
        elif self.arm == "procs-warm":
            inner = self.warm_pool
        else:
            inner = new_process_pool(max_workers)
        self.last = FedExecutor(self.arm, inner, keep_open=self.arm == "procs-warm", **options)
        return self.last

    def warm(self, ne):
        """Start the persistent pool: every worker imports, inits and transports once."""
        start = time.perf_counter()
        self.warm_pool = pool = new_process_pool(self.workers)
        tiny = build_cases(64, 1)[0]
        seen = set()
        rounds = 0
        while len(seen) < self.workers and rounds < 20:
            seen.update(
                f.result() for f in [pool.submit(tiny_transport, tiny) for _ in range(self.workers)]
            )
            rounds += 1
        emit(
            event="warm_pool",
            workers=self.workers,
            distinct=len(seen),
            rounds=rounds,
            startup_s=time.perf_counter() - start,
        )

    def run(self, cases, *, sample, hash_digests=False, **trial):
        from pyrite.montecarlo.runner import scheduling

        self.options = {"hash_payloads": hash_digests, "fail_seed": trial.pop("fail_seed", None)}
        _SCORING.clear()
        self.delivered = 0
        timing, spectra = [], {}
        stop_after = trial.get("stop_after")
        should_stop = None if stop_after is None else (lambda: self.delivered >= stop_after)

        def callback(i, case, out):
            self.delivered += 1
            if hash_digests:
                spectra[case.get("seed")] = digest(out)
            if trial.get("raise_at") == i:
                self.last.error_at = time.perf_counter()
                raise RuntimeError(f"injected callback failure at case {i}")

        self.last = None
        emit(event="sample_start", arm=self.arm, sample=sample)
        error = None
        with PssSampler() as memory:
            start = time.perf_counter()
            try:
                scheduling.run_cases(
                    cases,
                    max_workers=self.workers,
                    engine="gpu",
                    progress=False,
                    keep_results=False,
                    callback=callback,
                    on_timing=timing.append,
                    should_stop=should_stop,
                    on_case_error=trial.get("on_case_error"),
                    gpu_transport_executor="process",
                )
            except Exception as exc:  # trials only
                error = repr(exc)
                emit(event="run_error", error=error)
            finished = time.perf_counter()
            wall = finished - start
        ex = self.last
        if ex is None:
            raise SystemExit("run_cases did not take the GPU pipeline (admission or device)")
        recs = sorted(ex.records, key=lambda r: r["start"])
        waits = [row.get("driver_wait_seconds") for row in timing]
        row = {
            "event": "sample",
            "arm": self.arm,
            "sample": sample,
            "workers": self.workers,
            "cases": len(cases),
            "wall_s": wall,
            "error": error,
            "startup_s": (recs[0]["start"] - ex.created) if recs else None,
            "transport_s": [r["transport_s"] for r in recs],
            "handoff_s": [r["handoff_s"] for r in recs],
            "queue_s": [r["start"] - r["submitted"] for r in recs],
            "driver_wait_s": waits,
            "scoring_s": list(_SCORING),
            "delivered": len(timing),
            "submitted": ex.submitted,
            "cancelled": ex.cancelled,
            "failed": ex.failed,
            "drain_after_error_s": None if ex.error_at is None else finished - ex.error_at,
            "started_after_error": None
            if ex.error_at is None
            else sum(r["start"] > ex.error_at for r in recs),
            "cores": sorted({r["core"] for r in recs}),
            "transport_pids": len({r["pid"] for r in recs}),
            "transport_threads": len({(r["pid"], r["thread"]) for r in recs}),
            "device_fd_in_worker": sorted({r.get("device_fd_open") for r in recs}, key=str),
            "cupy_in_worker": sorted({r.get("cupy_imported") for r in recs}, key=str),
            "worker_pss_MiB_max": max((r.get("worker_pss_MiB", 0) for r in recs), default=0),
            "peak_tree_pss_MiB": memory.peak,
            "peak_tree_uss_MiB": memory.peak_uss,
        }
        if hash_digests:
            row["payload_digests"] = {str(k): v for k, v in sorted(ex.payload_digests.items())}
            row["spectrum_digests"] = {str(k): v for k, v in sorted(spectra.items())}
        emit(**row)
        return row


def measure(arm, ne, count, workers, samples):
    cases = build_cases(ne, count)
    pipe = Pipeline(arm, workers)
    if arm == "procs-warm":
        pipe.warm(ne)
    for sample in range(samples):
        pipe.run(cases, sample=sample, hash_digests=sample == 0)
    if pipe.warm_pool is not None:
        pipe.warm_pool.shutdown(wait=True)


def _skip(skipped, i, case, exc):
    skipped.append(i)
    return True


def trials(ne, count, workers):
    """Bounded submission, cancellation and worker failure, per executor."""
    cases = build_cases(ne, count)
    for arm in ("procs-cold", "threads"):
        pipe = Pipeline(arm, workers)
        base = pipe.run(cases, sample="reference", hash_digests=True)
        pipe.run(cases, sample="bounded", stop_after=3)
        pipe.run(cases, sample="cancel", raise_at=1)
        skipped: list[int] = []
        row = pipe.run(
            cases,
            sample="worker-failure-skip",
            hash_digests=True,
            fail_seed=2,
            on_case_error=partial(_skip, skipped),
        )
        same = all(
            row["spectrum_digests"].get(k) == v
            for k, v in base["spectrum_digests"].items()
            if k != "2"
        )
        emit(
            event="failure_parity",
            arm=arm,
            skipped=skipped,
            others_match_reference=same,
            missing=sorted(set(base["spectrum_digests"]) - set(row["spectrum_digests"])),
        )
        pipe.run(cases, sample="worker-failure-abort", fail_seed=2)


def main():
    import numba

    from pyrite.montecarlo.runner import _RESOURCE_POLICY

    if os.environ.get("PROBE_LOCAL_SMOKE") == "1":
        from pyrite.montecarlo.runner import scheduling

        _RESOURCE_POLICY.gpu = True  # drive the pipeline loop on the NumPy spectrum path
        scheduling._device_budget_fallback = lambda cases, engine: None
    arm, ne, count, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    samples = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    emit(
        event="config",
        arm=arm,
        ne=ne,
        cases=count,
        workers=workers,
        samples=samples,
        python=sys.version.split()[0],
        numba=numba.__version__,
        numba_threads=numba.get_num_threads(),
        affinity=len(os.sched_getaffinity(0)),
        backend=os.environ.get("PYRITE_MC_BACKEND"),
        math=os.environ.get("PYRITE_MATH"),
        core_env=os.environ.get("PYRITE_MC_TRANSPORT_CORE"),
        pin=inherited_pin(),
        gpu=_RESOURCE_POLICY.gpu,
    )
    if arm == "trials":
        trials(ne, count, workers)
    else:
        measure(arm, ne, count, workers, samples)


if __name__ == "__main__":
    if (
        os.environ.get("PYRITE_MC_BACKEND") == "rocm"
        and os.environ.get("PYRITE_1595_ROCM_READY") != "1"
    ):
        os.execvp(
            "bash",
            (
                "bash",
                "-c",
                '. checks/rocm/env.sh && test "$PYRITE_GPU_VENDOR" = amd '
                '&& export PYRITE_1595_ROCM_READY=1 && exec "$@"',
                "1595-rocm",
                sys.executable,
                *sys.argv,
            ),
        )
    main()
