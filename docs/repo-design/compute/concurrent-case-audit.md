# Concurrent cases in one interpreter: audit and thread-scaling probe

Audit for [#1423](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1423),
first taken at main `42413c99c`, rebased onto the #1432 native-CPU audit
(`checks/native_cpu_audit/`), whose kernel inventory and process/thread
topology this page extends. Question: do concurrent cases in one interpreter
offer enough throughput or memory benefit to justify a production executor?

**Recommendation: defer a production executor; threads are not a general
replacement for the process pool.** On the HOPG slab case, four threads nearly
match a four-process pool (2.4-2.6x against 2.5-2.9x serial) at well under half
its PSS, on the workstation and on the remote box, and with adaptive history
counts (2.2x against 2.4x at half the PSS). On other case families they
do not. Planar channeling scales only 1.8x on threads against 3.75x on
processes, because its time is Python-level work under the GIL. The layered
MoS2-on-Si case reaches 1.5-1.7x on either arm. Pure transport scales on
threads when the CPU entry points release the GIL (#1458, measured below).
The memory benefit is family-dependent. A thread executor would have to be opt-in per
workload, with the blockers below fixed and a separate reviewed plan. Digests
equalled serial in every arm. No executor, default, tolerance, seed semantics
or checkpoint format changed.

## Measurement

`scripts/concurrent_case_probe.py` runs 8 independent jobs serially and on N
threads or a warmed `spawn` process pool, with Numba, OpenMP and OpenBLAS pinned
to one thread, and reports best-of-3 wall time, peak summed PSS (and, since
2026-11-26, USS) of the process tree, and whether every result digest equals the serial run. Jobs are the
maintained #611 HOPG case (`checks/streamed_scoring_memory.py`, 30 keV, 1 um,
seeds 0-7): ELSEPA elastic, BremsLib continuum with `bremslib-soft-hard`, fixed
400-node line grid, per-electron core. `pyrite tables verify` passes
(186/186) and a `warnings.catch_warnings` check recorded no physics-fallback
warning. Mott was never selected.

| Environment | Value |
|---|---|
| Host | i7-13620H, 16 logical CPUs (hybrid P/E cores), 30 GiB, shared dev workstation, not the remote box |
| Python / GIL | 3.14.10, GIL enabled |
| NumPy / Numba / llvmlite | 2.5.5 / 0.68.1 / 0.50.0; `NUMBA_NUM_THREADS=1`; threading layer `default` |
| Backend | `PYRITE_MC_BACKEND=cpu`, under `systemd-run MemoryMax=8G` |

Full case (`run_case`, 1024 histories per job, 8 jobs):

| Arm | 1 worker | 2 workers | 4 workers | Speedup at 4 | Peak PSS at 4 |
|---|---|---|---|---|---|
| threads, current source | 8.91 s | 5.96 s | 3.37 s | 2.6x | 1276 MiB (1.8x serial) |
| threads, every `@njit` `nogil` (prototype) | 9.87 s | 5.47 s | 3.46 s | 2.9x | 1340 MiB |
| process pool (`spawn`, warmed) | 9.61 s | 5.37 s | 3.07 s | 3.1x | 2917 MiB (4.1x serial) |

Serial PSS is 707 MiB. The `nogil` prototype adds nothing to full cases: their
time is dominated by GIL-releasing NumPy and Numba work, and transport is a small
share at this size. At 128 histories the same arms gave 2.96 s serial, 1.55 s
(GIL) and 1.60 s (`nogil`) at four threads; at 16 histories 4 threads gave
only 1.2-1.4x because jobs are 0.26 s each.

Transport only (`runner._transport_case`, 40,000 histories per job, 8 jobs):

| Arm | 1 worker | 2 workers | 4 workers |
|---|---|---|---|
| threads, current source | 5.81 s | 6.05 s | 9.61 s |
| threads, every `@njit` `nogil` (prototype) | 5.53 s | 5.05 s | 3.57 s |
| process pool | 5.48 s | 3.86 s | 3.39 s |

With the GIL held, threaded transport is no faster than serial and slower at
four threads (an earlier alternating run measured 16.98 s). Releasing the GIL
recovers 1.55x at four threads, close to the 1.62x of processes. Samples are
noisy (the 2-thread GIL arm ranged 6.05-16.59 s), so read ratios, not
decimals. Transport PSS here (6.2 GiB serial, 9.8-12.3 GiB parallel) is
dominated by the 8 retained result sets, not the working set.

**Repeat with bound CPUs and USS (2026-11-26).** Unbound repeats of the full
case on this hybrid-core host varied 6.9-13.5 s serial between identical runs,
so the arms were rerun under `taskset -c 0,2,4,6` (one SMT thread on each of
four P-cores), Python 3.14.10, branch source after the math-mode merge (#1468;
default `reproducible`). Seeds were submitted in shuffled order and digests
compared by seed.

| Arm, 1024 histories | 1 worker | 2 workers | 4 workers | Speedup at 4 | Peak PSS / USS at 4 |
|---|---|---|---|---|---|
| threads, current source | 7.03 s | 4.03 s | 2.74 s | 2.6x | 1330 / 1325 MiB (1.8x serial) |
| process pool (`spawn`, warmed) | 7.13 s | 3.74 s | 2.45 s | 2.9x | 2914 / 2781 MiB (4.2x / 4.0x serial) |

The memory ratio holds under USS: threads share almost no pages a process pool
would count once, and spawned workers duplicate the tables and JIT state
(serial USS about 0.7 GiB). At 128 histories (2.77 s serial) threads reached
1.55x at two workers and no further gain at four, so a thread executor pays
only for cases of roughly a second or more. Digests equalled serial in every
arm and order.

**Stop, drain and exceptions.** `PROBE_STOP=1` makes job 2 of 8 raise; the
coordinator takes results from `as_completed`, cancels pending futures on the
first exception, then calls `shutdown(wait=True)`. Bound as above, 1024
histories:

| Arm | Workers | Started | Cancelled | Completed after error | Drain |
|---|---|---|---|---|---|
| threads | 2 | 4 | 4 | 2 | 0.9 s |
| threads | 4 | 5 | 3 | 4 | 1.4 s |
| process pool | 2 | 7 | 1 | 5 | 2.3 s |
| process pool | 4 | 8 | 0 | 7 | 2.7 s |

The exception reached the coordinator unchanged in both arms and every
completion was observed on the coordinator thread. Threads cancel every job not
yet running. `ProcessPoolExecutor` moves up to `max_workers + 1` jobs into its
call queue ahead of execution, and `cancel()` fails on those, so after a stop
it ran work that had not started: at four workers nothing could be cancelled.
The #928 contract (drain started tasks, start no more) is therefore easier to
meet with threads. The production `cpu_pool` had the same flaw on a bounded
sweep: it submitted every case up front, so after the deadline up to
`max_workers + 1` queued cases still began. It now keeps at most `max_workers`
cases submitted when bounded ([#1478](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1478)),
as `gpu_pipeline` already did. Running jobs cannot be interrupted in either arm; drain time is the
remainder of the running cases.

**Remote box and more case families (2026-11-26).** qlmc-queen (Ryzen 9
9950X3D, 32 logical CPUs), Python 3.14.10, NumPy/Numba as above, math
`reproducible` (the built-in default). Slurm allocated 8 CPUs but did not bind
them (affinity 0-31), so the node was otherwise idle rather than pinned. Jobs
16062 (`a63978c31`) and 16063 (`434508e53`). `PROBE_FAMILY=layered` is the
#1432 MoS2-on-Si stack (100 keV, 4 histories). `PROBE_FAMILY=channeling` is
the admitted planar Si demo (17 MeV, 2 um, plane (1-10), 50 histories) through
`pyrite.simulate`. HOPG rows are best of 3; the other families are one sample.
Process pools were not run at 8 workers for those families, to stay inside the
node's memory.

| Family | Arm | 1 | 2 | 4 | 8 | PSS at 4 |
|---|---|---|---|---|---|---|
| HOPG, 1024 histories | threads | 4.73 s | 3.03 s | 1.97 s (2.4x) | 1.86 s (2.5x) | 1583 MiB |
| HOPG, 1024 histories | processes | 4.74 s | 2.85 s | 1.90 s (2.5x) | 1.62 s (2.9x) | 2922 MiB |
| HOPG, 128 histories | threads | 2.15 s | 1.58 s | 1.34 s (1.6x) | 1.46 s | 1120 MiB |
| layered MoS2/Si | threads | 130.8 s | 93.0 s | 85.7 s (1.53x) | 83.3 s (1.57x) | 5313 MiB |
| layered MoS2/Si | processes | 130.2 s | 85.4 s | 76.9 s (1.69x) | – | 7337 MiB |
| planar channeling | threads | 98.8 s | 66.3 s | 55.6 s (1.78x) | 54.2 s (1.82x) | 870 MiB |
| planar channeling | processes | 99.2 s | 50.2 s | 26.4 s (3.75x) | – | 1977 MiB |
| HOPG adaptive, 1024-8192 | threads | 8.86 s | 5.60 s | 4.09 s (2.17x) | 4.02 s (2.20x) | 1681 MiB |
| HOPG adaptive, 1024-8192 | processes | 8.77 s | 5.36 s | 3.59 s (2.44x) | – | 3363 MiB |

USS tracks PSS within 3 % for threads and 5-10 % for processes. At 8 HOPG
workers the process tree reached 5138 MiB against 2058 MiB for threads.
Channeling's thread arm stalls at about 1.8x: the planar path spends its time
in Python and in NumPy calls too small to release the GIL usefully, so only
processes scale. Layered stalls on both arms, consistent with #1432's finding
that its node-window reducer dominates. Its share after #1469 was not profiled
here. Memory favours threads in every family, by 1.4x (layered) to 2.3x
(channeling) at four workers.

`PROBE_FAMILY=adaptive` (job 16116, `c6b554721`, best of 3) is the same HOPG
slab with adaptive CXR and brem stopping at target RSE 0.02 between 1024 and
8192 histories. The variance-of-variance guard is relaxed to 0.05, because at
the default 0.01 CXR never stops before the cap. Realized counts differ by seed
(1364-4719 locally), so the eight jobs are unequal and four workers already
leave cores idle at the tail; that limits both arms. Threads give 2.2x at about
half the processes' PSS, the same pattern as fixed-N HOPG. Digests, which
include the realized counts and stop reasons, equalled serial in every arm.

**Not measured, so not claimed.**

- The #1432 audit measured four processes at 1.21x for four identical
  `crystal300` cases on four bound CPUs of a shared GPU node. Its allocation
  differs from this probe's, so the two topology results are not directly
  comparable.
- Cone split, photon, axial MCWF and GPU paths. Repeated
  samples for layered and channeling.
- More than one Numba thread per job with concurrent launches (see row 10).
- A free-threaded interpreter: none could be installed (#1421).
- Memory sampling is PSS and USS of the process tree at 50 ms; no allocator
  breakdown. Shutdown was measured only for a raised exception, not for
  `KeyboardInterrupt` or a killed worker.
- A first-pass probe that called `_simulate_trajectories` directly ran the
  BremsLib-less fallback and an unrelated attempt that hand-built a case dict
  selected Mott; both were discarded, not used above.

## Kernels, `prange` and SVML

**GIL.** The #1423 baseline had 143 `@njit` decorators. An earlier count of
230 also included CuPy `@jit.rawkernel` GPU kernels. Three Numba decorators
declared `nogil=True`
(`spectrum/_population_tail.py:23`, `transport/kinematics.py:281`,
`spectrum/cxr/_fourier_host.py:62`); 12 were `parallel=True`. The per-electron
entry points that Python calls (`core` in `transport/core_adapters.py:160`, and
its grooved, LUT, cone-split and mixed siblings) used `@njit(cache=True)` and held
the GIL for the whole batch. The #1432 report states the same ("no explicit
`nogil`; wrapper GIL overlap is unmeasured"); the transport table above is that
measurement. Numba compilation does not imply `nogil`, and #1432 judges a
blanket `nogil` default unjustified: it would need RNG-parity and performance
evidence per kernel. Only the entry points that Python calls matter for thread
scaling; callees compile into them.

**More `prange`.** Not recommended inside a case. The per-electron core writes
one shared `segments` buffer with counters and replay capacity, so a `prange`
over electrons needs per-thread buffers and a deterministic merge (#1432's
inventory: "counters, segment capacity/replay and buffers need redesign").
Existing `parallel=True` loops already cover independent bins and rows
(`_cpu_reduce`, `_node_window`, `_bin_mean_jit`, `_fourier_host`,
`_brem_cpu_fused`), and #1432 measured four Numba threads in one process slower
than serial on preparation-dominated cases. Case-level concurrency obtains the
same parallelism without touching kernel loops, because every case already owns
its buffers. A thread executor plus `nogil` entry points is therefore the
smaller lever for transport; a new `prange` is not.

**SVML and `fastmath`.** Superseded by
[CPU sine vectorization](cpu-sine-vectorization.md) (#1459), which adopted the
portable `vector_sin` and keeps SVML as an opt-in `svml` environment, and by
[math mode](math-mode.md) (#1468), which owns any `fastmath` variant. Neither
changes the threading question: kernels compiled under either mode still hold
the GIL unless declared `nogil` (row 1), and the `fast` guarantee is
run-to-run determinism at a fixed thread count, which concurrent cases with one
Numba thread each preserve. This audit's earlier single-kernel microbenchmark
is kept with its evidence in `~/dev/pyrite-benches/issue-1423/svml/`.

### CPU transport entry-point ownership (#1458)

`adapt_cpu_transport_core` wraps one compiled body in eight Python-callable
signatures. The host pass constructs the entry state and row buffers for each
transport run. Per-electron batching owns its scratch rows, segment counts,
exit codes and replay snapshots. Lockstep uses a generator created from the
run's seed in `host_pass.py`. Per-electron draws use the run's stream keys and
counters allocated inside the kernel. The CPU path copies caller-supplied secondary
launch positions, directions and energies before mutating them.

| Adapter | Writable arguments |
|---|---|
| Lockstep exact | Electron state, segment rows and straggling output. Exact collision variants can also write hard-inelastic and radiative event columns. |
| Lockstep LUT | Electron state, segment rows and straggling output. The shell variant can also write hard-inelastic columns. |
| Lockstep grooved | Electron state, segment rows, straggling output and vacuum rows. |
| Per-electron exact | Electron state, batch rows, straggling output, segment counts and exit codes. The exact collision variants can add hard-inelastic and radiative event columns. |
| Per-electron LUT | Electron state, batch rows, straggling output, segment counts and exit codes. The shell variant can add hard-inelastic columns. |
| Per-electron grooved | Electron state, batch rows, straggling output, segment counts, exit codes, vacuum rows and vacuum counts. |
| Per-electron cone split | Exact per-electron outputs plus the split counters, kill flags and weighted copy rows allocated by `ConeSplit.core_args`. |
| Per-electron mixed elastic | Exact per-electron outputs. Hinge positions, step lengths and hazard bounds are scratch arrays allocated inside the kernel. |

Electron state comprises the live mask, flight clock, position, direction and
energy. Cutoffs, geometry, material and scattering tables, LUTs, shell and
radiative tables, and RNG keys are read-only to the compiled body. Optical
depths, flight and substep IDs, draw and surface counters, and rate and
cutoff scratch arrays are local to the invocation. The dispatchers share
compiled code and specialization flags. The compiled body writes no mutable
module globals. The zero-capacity vacuum arrays have no writable rows.
Concurrent calls require separately owned writable buffers and a common
process math mode.

### Bound CPU transport measurement (#1458)

Job 16882 compared `0269fcb13` with `47230a7ec` on eight distinct physical
cores of a Ryzen 9950X3D, selected from the Slurm allocation and bound with
`taskset`. The probe (`scripts/concurrent_case_probe.py transport 40000`) ran
eight HOPG cases of 40,000 histories each, with seeds 0–7, on Python 3.13.18
and Numba 0.68.1. It used reproducible math and one Numba, OpenMP and BLAS
thread. Each warm arm ran three samples per worker count.

| Workers | Baseline thread time (s) | GIL-releasing thread time (s) | Baseline process time (s) | GIL-releasing process time (s) | GIL-releasing thread PSS / USS (MiB) | GIL-releasing process PSS / USS (MiB) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.15 | 4.99 | 5.01 | 5.09 | 6177 / 6177 | 6169 / 6169 |
| 2 | 4.75 | 2.85 | 4.18 | 4.09 | 8921 / 8921 | 8508 / 8346 |
| 4 | 4.61 | 1.97 | 3.28 | 3.33 | 12797 / 12797 | 10645 / 10480 |
| 8 | 4.51 | 1.66 | 3.14 | 3.22 | 15928 / 15927 | 15265 / 15091 |

Wall times are medians. Memory columns are peak sampled totals across the
driver and its children. The two one-worker columns for each build are
serial in-process controls. At eight threads, the change sped up the
eight-case batch 2.7× over the baseline thread arm and 3.0× over its own
serial control. The eight-thread arm used slightly more peak host memory
than the warmed eight-process arm on this workload. Every scheduled
payload's digest matched the serial payload for the same build and seed.

Job 16891 interleaved three fresh Numba caches per build. The median first
transport call, including JIT compilation and excluding imports, was 13.18 s
on the baseline (13.17–13.49 s) and 13.66 s on the candidate (13.29–14.04 s).
The ranges overlap. Warm serial controls stayed near 5 s. The 40,000-history
seed-0 payload digest matched across builds in all six cold runs.

Job 16892 confirmed all eight dispatchers ran and compared 32 SHA-256
payload digests across the two builds. The matrix covered 4 and 41 histories
(seeds 17 and 42), exact, LUT and grooved lockstep and per-electron transport,
cone splitting, and mixed elastic with coupled shell and radiative events.
The reproducible and fast run modes both matched the baseline. Both modes
use the same CPU transport dispatchers. The concurrent realization regression
also matched serial digests for separate seeds with and without the marker.

### GPU pipeline transfer measurement (#1458)

AMD job 16885 ran the same HOPG inputs on a Radeon 8060S, with two CPU
transport processes feeding the GPU scoring coordinator. Each of three
batches created a fresh pool. The probe timed the pool's actual result
pickler and unpickler and sampled each worker's PSS during serialization.
The wire record, including the process-pool envelope, was 176.6–178.3 MB
per case (1.42 GB per eight-case batch). Per-case median pickle time was
29–54 ms across batches and median unpickle time was 11–26 ms. Worker PSS at
serialization peaked at 1.61 GiB.

| Batch | Pipeline wall (s) | Driver wait (s) | Driver wait share | First result wait (s) | Later result wait (s) | Peak tree PSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| Initial | 61.08 | 29.71 | 48.7% | 29.18 | 0.53 | 4.99 |
| Repeat 1 | 43.43 | 41.04 | 94.5% | 40.55 | 0.49 | 4.74 |
| Repeat 2 | 7.78 | 5.38 | 69.1% | 4.83 | 0.55 | 4.77 |

In the fastest batch, pickle and unpickle together took 0.50 s summed across
the workers and driver. Those operations overlap transport and scoring.
The wait includes pool startup, CPU transport and IPC. The payload volume,
worker PSS and recurring waits warrant a separate comparison that isolates
startup and measures a longer steady-state batch. The thread-fed prototype
is tracked in [#1595](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1595).

## Shared-state register

Status key: **fixed** = changed in this branch; **blocker** = must change before
a threaded production executor; **ok** = safe for the shape described; **open** =
not evaluated; **n/a** = not reachable by the CPU case path.

| # | State | Owner / reference | Protection and tests today | Missing | Status |
|---|---|---|---|---|---|
| 1 | Hot-kernel GIL | Eight CPU adapters in `transport/core_adapters.py` | Adopt `nogil=True` on the audited entry points (#1458). Concurrent realization, RNG parity and bound scaling evidence above. | Thread-fed pipeline comparison in #1595 | **fixed** for CPU entry points |
| 2 | Transport-core pin | `runner/adaptive.py` `_adaptive_worker_call` used to swap `PYRITE_MC_TRANSPORT_CORE` in `os.environ` | per-process | now `realization.core_pin_override` (a `ContextVar`) read by `resolve_transport_core` and `required_core`; `tests/scan/test_adaptive_api.py::test_adaptive_worker_pin_is_isolated_between_threads` | **fixed** |
| 3 | Worker-wide env/thread setup | `runner/__init__.py` `_worker_init` (`set_canonical_env`, `numba.set_num_threads(1)`, `_RESOURCE_POLICY.gpu = False`); `scheduling._single_thread_blas` | designed for a spawned process | process-global; a thread cannot opt in per case | **blocker** |
| 4 | Environment-driven configuration | 124 distinct `env_value("PYRITE_...")` reads | stable within a process | per-case values cannot differ between threads | **blocker** for per-case env |
| 5 | LRU memos | `materials/atomic.py` `_HENKE_MEMO`, `materials/photon_cross_sections.py` `_TOTAL_MEMO` (`OrderedDict`) | `get` then `move_to_end` raised `KeyError` when another thread evicted the key between the two calls | now locked; `tests/materials/test_memo_thread_safety.py` fails 3/3 with the locks disabled at a 1 us switch interval | **fixed** |
| 6 | Plain-dict caches | `runner/lattice_share.py` `_CACHE`, `transport/stopping.py` `_CROSSOVER_CACHE` | each `get`, `set` and `clear` is atomic; a race only repeats a deterministic computation | none needed | ok |
| 7 | Locked caches | `transport/shell_transport.py` `_table_cache_lock`; `transport/radiative_moment_transport.py` `_cache_lock`; `materials/catalog.py` double-checked `_DEFAULT_CATALOG_LOCK` | locks present | a concurrent test per cache | ok, untested |
| 8 | Lazy module singletons | `lattice_share._KERNEL`; `_BIN_MEAN_KERNEL`, `_TREE_KERNEL` and similar; `_DUMMY_F32` | idempotent assignment | confirm each initializer is idempotent and import-safe | ok, unverified |
| 9 | `functools.cache`/`lru_cache` tables | `photon_cross_sections._table()` and ~35 others | CPython serializes the dict; two threads may both compute the first value | read-only after build | ok |
| 10 | ContextVar state | tuning, spectrum launch, precision, progress, recovery engine, fallback audit, line-data coverage (`runner/transport_options.py:15-22`, `runner/__init__.py:79-82`, `runner/recovery.py:13`, `_physics_fallback.py:18`, `spectrum/cxr/_coverage.py:45`, `_bin_quadrature.py:801`, `transport/beam_prefetch.py:32`) | a new `ThreadPoolExecutor` thread starts with an empty context. The probe set none of them in the caller, so it does not exercise propagation; `stream_overlap.py` and `beam_prefetch.py` call `copy_context()` explicitly, pinned by `tests/montecarlo/runner/test_stream_overlap.py::test_scoring_thread_sees_the_callers_context` and `tests/montecarlo/transport/test_beam_prefetch.py::test_prefetch_worker_sees_the_callers_context` (both fail with the copy removed) | an executor must copy the caller context per submitted case and own a per-case fallback-audit and progress sink | **blocker** for a case executor; existing worker threads ok |
| 11 | Numba `parallel=True` | 12 kernels | `numba.set_num_threads(1)` only in pool workers. Numba documents that `workqueue` is not thread-safe and aborts on nested parallelism; `default` promises nothing and `threadsafe` needs `omp` or `tbb` | pin `NUMBA_THREADING_LAYER=threadsafe` and test two concurrent launches; the probe ran with one Numba thread | **blocker** |
| 12 | RNG and seed ownership | per-case `seed` consumed as `default_rng(p.seed)` or `SeedSequence(seed).spawn(...)`; no `np.random.seed` or global generator in `src/` | the 8 seeds produced digests equal to serial in every thread and process arm above, also with shuffled submission order | cone-split path; channeling, layered and adaptive digests matched serial in the probe only | ok for the measured path and adaptive precision: `tests/scan/test_adaptive_api.py::test_cases_on_threads_match_serial_and_own_their_arrays` runs three seeds on two threads in reverse order, adaptive and fixed-N, and gets serial outputs (and realized counts) bit for bit |
| 13 | `_RESOURCE_POLICY` | `runner/oom.py` mutates `pool_peak_bytes`, `cases_since_free`, `pool_limit_*`; `chunking.py` rebinds `gpu` | single-driver design | CPU path reads only; GPU OOM counters are not thread-safe | **blocker** for any GPU use |
| 14 | Host-memory admission | `runner/host_admission.py`, `transport/host_memory.py` read `MemAvailable`/cgroup headroom per call; the docstring says a projection is not a reservation | check-then-act | N threads admit against the same headroom and can over-commit together; needs a shared reservation ledger | **blocker** |
| 15 | Worker-count and memory budget | `host_admission._cpu_pool_workers` (`worker_mem_mb`, about 5.5 GiB per full-case process measured earlier) | sized for processes | a thread budget needs its own measured per-case footprint (this probe: about 0.19 GiB marginal PSS per extra thread at 1024 histories, against about 0.7 GiB per extra process) | open |
| 16 | Device contexts, streams, pools | `runner/stream_overlap.py` one scoring thread on a non-blocking stream | one owner by design; #1411 owns multi-GPU | none for a CPU slice | n/a |
| 17 | Callbacks, stop and drain | `execution/protocol.py` requires `callback` in the coordinating process and draining of started tasks on `should_stop` | #928 contract; `LocalExecutor` delegates to `run_cases` | probe: exceptions reach the coordinator, completions are observed there, and threads cancel every unstarted job, while a process pool runs up to `max_workers + 1` queued jobs after a stop (above); a production executor still needs these as tests; the bounded process `cpu_pool` no longer overruns a stop (#1478, fixed) | ok for threads (probe only) |
| 18 | Checkpoint and result isolation | callback owns persistence; results returned by value | a process boundary copies today | rule: a `run_case` output owns every array in it, sharing no memory with another case's output or with any case input, so the caller may mutate or keep it; the callback that receives it owns persistence. Checked for adaptive and fixed-N outputs by the test in row 12; channeling and layered outputs are unchecked | ok for adaptive and fixed-N |
| 19 | Concurrent tests | `test_montecarlo.py` and `test_gpu_oom_retry.py` replace `ProcessPoolExecutor` with a synchronous fake | none ran two cases at once; this branch adds the two tests named in rows 2 and 5 | a concurrent test per locked cache (row 7); an executor-level stop/drain test (row 17). Thread digest parity (row 12) and ContextVar propagation at existing worker threads (row 10) are now covered | **blocker** until an executor exists |

## Free-threaded Python

No free-threaded arm was run. Its benefit would depend on rows 3, 4, 10, 11 and
14 being resolved and on Numba and extension modules declaring support. The GIL
must not be disabled around extensions that have not.

## Decision and follow-ups

- **Defer** adoption; do not reject. Threads match processes only where the
  case's time is GIL-releasing native work (HOPG slab). There they use about
  half the memory, on two hosts, with fixed or adaptive history counts. Channeling, which is Python-heavy, scales half
  as well on threads. An executor would therefore be an opt-in per workload,
  never a replacement default.
- Fixed beside this audit: the bounded `cpu_pool` no longer starts queued
  cases after a stop (#1478).
- Done here, valid without any executor: the core pin no longer touches
  `os.environ` (row 2) and the two `OrderedDict` memos are locked (row 5).
- Adopt GIL release at the eight CPU transport entry points (row 1, #1458).
  A production thread executor still depends on rows 3, 4, 10, 11 and 14.
  GPU pipeline sizing warrants the thread-fed prototype in #1595.
  A free-threaded arm for channeling's Python-level work waits for #1421.
- Not pursued: a new `prange` over electrons. SVML and `fastmath` now belong
  to #1459 and #1468.
- Raw logs and the SHA-256 manifest are kept locally in
  `~/dev/pyrite-benches/issue-1423/` (not committed).
