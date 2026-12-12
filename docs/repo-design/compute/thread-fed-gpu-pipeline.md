# Opt-in thread-fed GPU scoring pipeline (proposal)

Status: **private qualification only**. Production gate closure is tracked in
[#1645](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1645).
The initial design is tracked in [#1602](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1602).
The proposal used source `934b1a1f5cbd34ffa262172b8bfb562798e0c18f`. The branch
audit below starts at `2ca07691882b` and includes the subsequent qualification
changes. The process-fed runner is the
production baseline. The private branch entry point takes caller-supplied
experimental byte envelopes and has no public executor selection.

## Decision and evidence

Proceed to staged implementation only after review of the gates below.
Do not enable the thread arm in production until all gates pass. Keep the
process-fed pipeline as default and an independently runnable reference.
The experiment in [#1595](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1595)
justifies investigating the CPU-to-GPU handoff, not a general thread executor.
On AMD job 16942 (source `81f702d7cbd2`, Python 3.13.18, Numba 0.68.1,
12 allocated CPUs, one Numba thread per worker), the 30 keV, 40,000-history
HOPG slab produced roughly 176 MB payloads. The six steady-state samples
(two reversed arm-order passes, excluding each first batch) gave:

| Cases / workers | Threads, median s | Warm processes, median s | Thread / process peak PSS GiB |
| --- | ---: | ---: | ---: |
| 8 / 2 | 3.34 | 4.03 | 3.89 / 4.77 |
| 8 / 4 | 2.99 | 3.50 | 5.64 / 7.88 |
| 32 / 2 | 11.86 | 14.95 | 3.97 / 4.76 |
| 32 / 4 | 9.92 | 11.46 | 6.54 / 7.82 |

Wall time fell 15–21%, sampled peak tree PSS 16–28%; payload and spectrum
hashes agreed for the tested seeds. At 32 cases / 2 workers, transport totals
were 22.90 vs 22.88 s, GPU scoring 8.51 vs 8.40 s and driver wait 3.38 vs
6.51 s. Process handoff was 6.30 s summed, including 1.90 s summed
serialization/deserialization. Overlapping intervals are not additive wall
time. PSS is not a hard allocator limit. No speed, memory or thread-safety
claim follows for smaller cases, different physics or other devices.

The private integration route was measured separately on an RTX 5080 at
`964ea8e792fb` (job 17109). Each of the four case/worker combinations above
used matched depths of four and six for two and four workers, respectively.
Fresh and warmed process controls, reversed passes and six steady batches
per arm gave bitwise payload and spectrum parity. At 40,000 histories,
thread-fed wall time fell 25.1–30.5% versus warmed processes across both
orders. Sampled peak PSS fell 13.9–30.4%. At 1,024 histories, wall time
increased 68.1–107.4% despite a 32.8–49.8% reduction in sampled peak PSS.
The CUDA evidence supports continuing qualification for the large HOPG
fixture. All four small cases miss the proposed wall-time threshold.

The same matrix ran on the ROCm target, a Radeon 8060S, at the same revision
(job 17157): 48 reports, bitwise payload and spectrum parity, every thread
ledger closed, and no cgroup limit or OOM events. Medians below are six
steady batches' thread values relative to warmed processes, forward and
reverse order.

| Histories | Cases / workers | Wall, forward / reverse | Peak PSS, forward / reverse |
| ---: | --- | ---: | ---: |
| 40,000 | 8 / 2 | −19.6% / −17.2% | −18.0% / −18.7% |
| 40,000 | 8 / 4 | −15.2% / −14.4% | −27.6% / −30.9% |
| 40,000 | 32 / 2 | −21.0% / −22.7% | −14.5% / −9.1% |
| 40,000 | 32 / 4 | −7.7% / −8.5% | −17.9% / −20.9% |
| 1,024 | 8 / 2 | +13.4% / +3.0% | −12.2% / −15.3% |
| 1,024 | 8 / 4 | +10.4% / +16.0% | −20.1% / −20.4% |
| 1,024 | 32 / 2 | +7.3% / +8.4% | −27.8% / −28.0% |
| 1,024 | 32 / 4 | −15.5% / +12.7% | −37.4% / −32.9% |

All four large configurations meet the proposed large-workload gate in both
orders, through wall time or, for 32 / 4, through peak PSS. Every small
configuration exceeds the 5% wall limit in at least one order. The 32 / 4
forward result follows a noisy warmed-process batch. Against a fresh process
pool, which is what each production call creates, the thread route was faster
in every configuration; that startup saving does not qualify the steady-state
claim. ROCm job 17156 matched process results after cold and disk-warm table
preparation with ordinary caches evicted, and passed the score-failure and
low-budget trials with no residual claims.

Jobs 17202 (CUDA) and 17211 (ROCm), pinned to `23df61492c28`, located the
crossover with the same fixture, case and worker counts, matched depths and
reversed passes. Each report holds three steady batches, half the sampling of
the matrices above. All 96 reports matched bit for bit, with closed ledgers.
Thread wall time relative to warmed processes, range over both orders:

| Histories | Device | 8 / 2 | 8 / 4 | 32 / 2 | 32 / 4 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | CUDA | +44 to +45% | +38 to +40% | +63 to +66% | +64% |
| 4,096 | ROCm | −5 to −2% | +10 to +16% | −11 to −10% | +13 to +14% |
| 10,000 | CUDA | −15 to −13% | −3 to +6% | −20% | −2 to −1% |
| 10,000 | ROCm | −21% | +3 to +7% | −27 to −26% | −3 to +2% |
| 20,000 | CUDA | −22 to −16% | −22 to −18% | −24% | −22 to −13% |
| 20,000 | ROCm | −17 to −14% | −6 to −4% | −20 to −19% | −7 to −6% |

Peak PSS fell in all of these, by 10% to 42%. At 20,000 histories every
configuration on both devices meets the large-workload gate in both orders.
Where wall time fell by less than 10% there (ROCm, four workers), peak PSS
fell by 21 to 24%. At 10,000 histories the 8 / 4 forward cell exceeds the 5%
wall limit on both devices. At 4,096 the route fails on both. The measured
envelope for this fixture is therefore at least 20,000 histories per case. It
says nothing about other materials, geometries or energies; a production
predicate expressed in payload bytes needs its own measurement.

A separate CUDA trace at the same revision (job 17158) recorded 79 Numba
compile events in transport workers with an empty disk cache. In a fresh
interpreter using the populated cache, workers compiled zero signatures and
still installed the transport adapter overload with three read-only array
arguments. The two batches matched bit for bit. Warm the actual dispatcher
in the same process before a production run measures resident memory. Verify
both zero worker compile events and zero worker overload installations after
that warm-up.

CUDA job 17172 exercised this distinction. After a separate 64-history
calibration batch in the same interpreter, workers installed no overloads
and compiled no signatures in the 1,024- and 40,000-history runs, including
a step-budget retry at 1,024 histories. The normal batches matched their
process references. This qualifies the dispatcher warm-up technique for
that fixture. Production still needs a bounded warm-up before the resident
baseline and verification across the admitted signatures and environments.

### Production-gate qualification (#1645)

The repeated comparison uses the current process runner's CPU-only worker
initialization in both fresh and warmed configurations. The thread coordinator
also stages hard-photon completion on NumPy in binary64, matching that reference
after [#1644](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1644).
GPU spectrum scoring stays on the coordinator.

The focused trials at `d6a80d71e5a6` used eight cases of 1,024 HOPG histories
with two transport workers (ROCm job 17279, CUDA job 17280). Payload and spectrum
digests matched across fresh-process, warm-process and thread arms on each
device. With an initial step budget of 8 and a sub-batch maximum of 257, each
thread run made 199 native launch claims, compared with 8 normally, and matched
the unretried reference. Both devices passed depth-one stop, a failure after
joined GPU scoring, and a one-byte task-budget refusal. Thread ledgers closed
with no live claims in those trials. The kernel cgroup peak across the thread
runs and trials was 1.083 GiB on ROCm and 1.060 GiB on CUDA. The 24 GiB cgroup
limits were active throughout and cgroup memory event counters stayed flat.

Jobs 17287 (Radeon 8060S) and 17288 (RTX 5080) ran the matched matrix at
`e9d85962efef`. Both used eight allocated CPUs, one Numba thread per worker,
a 24 GiB cgroup v2 `memory.max`, and the 16 MiB glibc mmap threshold from
process startup. Each device ran 72 matrix reports with four batches each.
The first batch was kept for startup evidence. The other three in each arm
order supplied six steady samples. All payload and spectrum digests matched
within each device, and the ledger, ownership and device recovery checks
passed. ROCm logged a `SharedSignalPool` warning at process-arm shutdown on
large workloads. The thread arm had no such warning in this matrix.

The memory policy for this fixture is an enforced 24 GiB host cgroup limit.
That limit covers transport, joined scorer outputs and buffers, and
allocator retention collectively. It does not depend on a complete inventory
of scorer allocations. The largest thread-arm kernel memory peaks were
5.064 GiB on ROCm and 4.908 GiB on CUDA, leaving 18.936 and 19.092 GiB of
measured headroom under the enforced limit. The warmed process arms reached
5.674 and 5.820 GiB. No cgroup limit or OOM events occurred. ROCm measured
transport overlap during scoring for up to 31 of 32 cases. The re-run
1,024-history retry overlapped for seven of eight cases. At 40,000 histories,
the ROCm scorer-failure and one-byte refusal trials peaked at 2.798 and
0.353 GiB and closed all claims. Post-batch thread PSS in the 40,000-history
steady samples ranged from 1.07 to 2.38 GiB on ROCm and 1.07 to 2.14 GiB
on CUDA. The repeated runs qualify the 16 MiB threshold for this protocol.
Longer-run ROCm live-heap growth remains tracked in
[#1550](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1550).

| Histories per case | Observed logical row bytes per case, both devices |
| ---: | ---: |
| 1,024 | 3,819,078–4,095,053 |
| 20,000 | 77,489,575–78,903,225 |
| 40,000 | 155,358,200–157,197,275 |

Both devices passed a 40,000-history run with scorer admission restricted to
the combined observed large-payload interval, 77,489,575–157,197,275 bytes.
That interval is a guard for the HOPG fixture with the recorded grids,
reflections, seeds and transport settings. The matrix measured the two
large history counts individually. Intermediate counts and other fixtures
need their own evidence.

Deltas are thread relative to the warmed process arm, forward / reverse order.
Each is the ratio of medians of the steady (non-first-batch) samples in that
order, minus one. The ROCm 40,000-history four-worker cells also pool the seven
steady samples of repeat job 17289 (same source, policy and protocol); all other
cells use three. Raw reports and the recomputation script (`summarize.py`)
are in the run evidence archive. Negative is better.

Median wall time:

| Histories | Device | 8 cases / 2 workers | 8 / 4 | 32 / 2 | 32 / 4 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20,000 | ROCm | −14.0% / −15.3% | −3.4% / −4.0% | −18.7% / −19.6% | −7.4% / −7.1% |
| 20,000 | CUDA | −19.3% / −25.5% | −15.5% / −13.5% | −22.7% / −23.6% | −15.7% / −14.8% |
| 40,000 | ROCm | −16.3% / −15.8% | −8.5% / −8.0% | −22.8% / −20.5% | −9.0% / −8.4% |
| 40,000 | CUDA | −22.2% / −23.1% | −25.6% / −24.1% | −27.5% / −27.6% | −23.4% / −23.7% |

Median peak tree PSS:

| Histories | Device | 8 cases / 2 workers | 8 / 4 | 32 / 2 | 32 / 4 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20,000 | ROCm | −4.7% / +3.3% | −9.2% / −12.2% | −9.1% / −4.2% | −14.5% / −5.7% |
| 20,000 | CUDA | −6.2% / −10.1% | −10.2% / −9.8% | −6.0% / −8.9% | −9.3% / −17.4% |
| 40,000 | ROCm | −5.6% / −3.5% | −9.3% / −9.2% | −7.3% / −4.0% | −3.0% / −10.7% |
| 40,000 | CUDA | −5.5% / −5.4% | −17.8% / −19.2% | −6.3% / −2.6% | −13.8% / −15.8% |

Against the proposed gate (at least 10% median wall or 15% median peak PSS
reduction in at least three of four configurations, the other metric within
5%), CUDA passes at 20,000 and 40,000 histories: every cell clears the 10%
wall threshold in both orders and no PSS cell regresses. ROCm passes only the
two-worker configurations. Every ROCm four-worker cell misses the wall
threshold, and the one PSS cell near 15% (20,000 histories, 32 cases, forward)
reverses to −5.7%. That is two of four configurations, so ROCm does not pass.
Repeat job 17289 resolved the near-threshold 40,000-history four-worker cells:
they sit at −8% to −9% wall, not at the threshold. At 1,024 histories, wall
time regresses by 4–14% on ROCm and 64–92% on CUDA in every cell, which is
the no-go side of the small-workload gate. PSS reductions at 1,024 histories
do not offset that.

### Decision (#1645, 2026-12-03)

- **CUDA: conditional go** for an opt-in limited to the qualified HOPG fixture at
  the measured 20,000 and 40,000 histories per case (intermediate and larger
  counts are unqualified), with scorer admission restricted to the measured
  logical payload interval 77,489,575–157,197,275 bytes per case,
  under an enforced host cgroup limit. Memory bound: the cgroup limit, not
  ledger claims. Retention: 16 MiB glibc mmap threshold set at process startup.
  Warm-up: same-interpreter calibration before the resident sample, with
  worker-side compilation refused after admission.
- **ROCm: no-go for now.** All correctness, memory, retention, warm-up and
  envelope gates pass, but the performance gate fails at four workers. It can
  be requalified for a narrowed worker-count envelope (two workers) as a
  separate pre-declared protocol; the envelope must not be invented from these
  results. ROCm live-heap growth stays under
  [#1550](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1550).
- **No-go at 4,096 histories and below** on both devices.
- The process-fed pipeline remains the default and the reference. This
  decision exposes nothing: a public opt-in needs its own reviewed change.

## Current contracts and insertion point

The owning layer is `montecarlo.runner`, not a new distributed executor.
`execution/protocol.py::Executor` requires coordinator callbacks, draining
started work on graceful stop, and early refusal of unsupported options;
`execution/local.py::LocalExecutor` delegates to the local runner. The sweep
coordinator retains checkpoint and identity ownership. Do not move either
into transport threads.

| Current owner / seam | Existing behavior to preserve or explicitly narrow |
| --- | --- |
| `runner/scheduling.py::run_cases`, `runtime_plan`, `case_runtime_plan` | Resolve engine/device admission and topology; all-device transport is serial, no GPU is CPU pool, zero workers is serial. GPU pipeline is selected only with at least two admitted workers. Check all cases, not just representative planning bins. |
| `runner/pool.py::_gpu_pipeline_workers`, `_gpu_pipeline_prefetch`, `_pipeline_slot_cap` | Clamp workers and prefetch using cgroup-aware host budget; charge both transport and retained payloads. Existing cap is process-oriented, not an atomic reservation. |
| `runner/scheduling.py::_CaseRun.gpu_pipeline` | Driver owns GPU pool; process executor invokes `_submit_transport` and `_pool_worker`. Futures indexed by input order; unbounded prefetch refills before scoring; bounded stop uses depth one, checks after each completed score. |
| `montecarlo/_worker_bootstrap.py::_worker_init`, `runner/__init__.py::_apply_worker_settings`, `scheduling._single_thread_blas` | Process initializer changes environment, process priority, inherited core and potentially global spectrum bindings. Do not call from threads. |
| `runner/case_driver.py::_transport_case`, `case_spectrum_inputs` | Transport produces segments, counts, geometry, grids and diagnostics; automatic grid resolution can occur before return. A CPU transport selection alone is not proof that the entire worker call is device-free. |
| `runner/scheduling.py::_pipeline_spectrum`, `runner/recovery.py::_spectrum_with_recovery`, `runner/oom.py` | One driver scores in input order, learns chunk caps, retries device OOM and owns pool maintenance. Auto CPU fallback switches module-global bindings; explicitly forced GPU refuses instead. |
| `_CaseRun.deliver`, `collect_timing`, `activity`, `skip_failed` | Driver-side callbacks, progress and timing only; preserve input-index slots, skip-on-true compute error, callback abort, and `keep_results` semantics where supported. |

Keep this loop's ordered scoring, chunk learning, timing and delivery helpers.
Extract a small internal feeding interface (`submit`, take next indexed
completion, close/drain), or a dedicated thread-feed helper using the same
helpers; do not monkeypatch `ProcessPoolExecutor` as the disposable probe did.
The existing process arm must retain its behavior and be tested unchanged.
Do not add a generic second case executor or duplicate recovery/scoring logic.

## Experimental CUDA admission and opt-in

The keyword-only `gpu_transport_executor` on `pyrite.montecarlo.run_cases`,
`runtime_plan`, `LocalExecutor` and the checkpointed `run_sweep` API takes
`"auto"` (the default since
[#1705](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1705)),
`"process"` or `"thread"`. The option is available through Python only.

- `"auto"` selects the admitted two- or four-worker thread route.
  Admission checks include a GPU
  engine, `keep_results=False` and a coordinator callback that releases the
  delivered arrays. An admission or budget refusal selects the process-fed
  pipeline silently, without a warning; a failure during thread-run setup
  still aborts. `on_runtime` and `runtime_plan` then
  report `requested_executor="auto"`, `executor="process"` and the
  `fallback_reason`. `run_sweep` resolves `"auto"` on the pending cases after
  resume. It never forwards the option to an external executor, so external
  executors always run their own route.
- `"thread"` requires `engine="gpu"` (`run_sweep` requests it). It refuses
  outside the envelope and never downgrades. External executors must
  explicitly declare `supports_thread_gpu_transport=True` to receive it.
  For local execution, set `max_workers=6` explicitly to use the qualified
  six-producer route. The six-worker configuration requires one visible
  RTX 5080, FP32 arrays and at least 12 usable logical CPUs. It uses depth
  eight for open sweeps and depth one for sweeps with a stop predicate.
  Admission requires headroom for the scorer and the slots the batch can
  fill. A refusal can be retried with `max_workers=4` or
  `gpu_transport_executor="process"`.
- `"process"` keeps the process-fed pipeline and never consults the thread
  admission.

Both routes produce bitwise-identical payloads and spectra on the qualified
fixture (#1667 job 17407, #1688). The executor stays outside scientific
identity, so no model marker changes. The memory gates below mean `"auto"`
rarely selects thread outside qlmc-style allocations.

The payload-byte gate is evaluated on the completed worker payload, after
the process route is no longer available. Under `"auto"` an admitted run
whose payload falls outside the qualified interval aborts exactly like an
explicit `"thread"` request, with a note to rerun with `"process"`. This keeps
the gate's memory-safety role. Scoring out-of-interval payloads would rely on
reservation-ledger claims that are not a qualified memory bound, and no
pre-transport byte predictor has been measured.

- Select CUDA explicitly with `PYRITE_MC_BACKEND=cuda`. The runtime requires
  one visible GPU, a standard GIL-enabled Python build and the exclusive
  runner lease. Two- and four-worker runs require at least one extra CPU
  for the coordinator. All widths require one native thread per worker
  and a thread-safe Numba threading layer.
- The qualified fixture uses reproducible math, an explicit CPU
  `per-electron` transport pin, a point beam and a homogeneous carbon slab
  with fixed basal reflections, energy grids and joined scoring. The
  capability check admits 20,000 or 40,000 fixed histories per case. The
  completed worker payload must be between 77,489,575 and 157,197,275
  logical bytes inclusive before photon completion.
- Set `MALLOC_MMAP_THRESHOLD_=16777216` before starting the glibc Python
  process and provide a visible cgroup v2 memory limit of at least 24 GiB.
  The host reservation ledger additionally checks current headroom and
  charges 1,536 MiB per transport slot and 2,048 MiB for the scorer.
- The runtime refuses unsupported case features, including marked
  realizations, adaptive sampling, automatic grids, channeling, layered
  targets, trajectory capture and directional observations. A refusal
  raises an actionable error and aborts the requested route.
- `on_runtime` receives the actual executor, `requested_executor`, workers,
  depth, budgets and ledger after drain, or the refusal reason on failure.
  These diagnostics stay outside scientific identity.

## Task context, CPU pinning and one GPU owner

Before imports/initialization, launch the process with stable environment,
explicit CPU affinity within the Slurm cpuset, BLAS/OpenMP/NumExpr counts
of one, and `NUMBA_THREADING_LAYER=threadsafe` (`tbb` or `omp` verified by
an actual parallel launch). Set `NUMBA_NUM_THREADS` to one for the initial
qualification and verify the active layer after initialization. Numba's
`workqueue` is refused even with a one-thread mask: simultaneous launches
are not safe. Validate the effective native thread counts; never modify
process-global BLAS settings from a worker. Allocate at least workers + 1
usable CPUs to leave room for scoring/coordinator work; obey cgroup quota
and affinity. No `nice()` or process-wide CPU affinity changes from threads.
Individual thread masks are set and checked at worker entry; restore prior
Numba mask on exit. If one shared launch environment cannot be established,
refuse rather than silently oversubscribe or change the caller environment.

Resolve and freeze run settings and immutable case inputs before dispatch.
A new `copy_context()` for every submission carries transport tuning,
precision and recovery settings. Context copies are shallow: explicitly
replace progress/fallback collectors and other mutable sinks, or refuse
unsupported active scopes. Use the existing `core_pin_override("per-electron")`
and pass the explicit transport core to the transport entry point; assert the
resolved core and host-array result. Do not use `_worker_init`, `_SETTINGS`
or `_WORKER_INHERITED_CORE` as thread-local state. Keep the existing
`with_case_math_mode` decorator; `_math_mode.py` uses a locked process-wide
stack, not a ContextVar, so require one homogeneous reproducible mode across
transport, scoring and outer caller scope. Acquire the run lease and enter
that math scope once for the run, unwind on the driver after join. Test mixed
modes/refusal and context reset after failure. No mutation of environment or
config store during a run. Pre-resolve and initialize catalog/table and
kernel entries on the coordinator where safe; verify any remaining lazy
first-use initialization with simultaneous starts.

No worker may create a device array/context/stream, launch GPU kernels, use
GPU-backed grid resolution, change pool limits or release the device pool.
The coordinator owns the selected device, `_ensure_pool_limit`, spectrum
staging and all GPU recovery. In addition to testing fixed-grid transport's
actual call graph, install a worker-role guard at backend entry points and
at recovery: `transport_with_recovery` currently calls `BACKEND.release_memory`
on classified GPU errors even when `resident=False`; route an unexpected GPU
error to a fatal topology violation without worker device cleanup. The
coordinator cleans up after workers join. Verify grid setup, fallback
collectors, lazy imports and data adapters on a GPU-enabled interpreter, not
only with NumPy. Existing `stream_overlap` uses a scoring thread, which this
initial envelope must not enter. Require explicit GPU recovery mode so the
retry path never invokes `_cpu_spectrum_backend` while workers are live.
Cache eviction and pool trimming are driver-only; any eviction touching
worker-read host state needs a shared synchronization contract or refusal.

### Experimental scoring lanes (#2013)

`PYRITE_MC_SCORER_LANES` above 1 runs one history-GPU case with several
scoring lanes. Each lane has a persistent thread, a non-blocking CuPy stream
and its own scorer reservation. The coordinator still owns admission,
delivery, release, pool limits and recovery. A lane registers through
`scoring_lane_scope` only from a context copied from the lease owner. It may
then do device work for that lease. A CPU transport worker never may. The
lease refuses to end while a lane is live. Each lane charges its staging to
its own scorer token, then fences its stream and finishes those claims
before handing the output back. A failed fence is fatal: the coordinator
drains the whole device before any release. Ready ranges score in readiness
order, and `_BlockRun` folds and checkpoints only the contiguous prefix, so
spectra match one lane bitwise. Live slots are `workers + lanes + 1`,
because a slot keeps its reservation through scoring. On King, depth 5 kept
three of four producers idle while two lanes scored. Under the GIL two lanes
were 2.1× slower (#2009), so lanes need `py314t` and
`PYRITE_EXPERIMENTAL_FREE_THREADING=1`. Free-threaded King results are in
#2013.

Lanes score concurrently, so any state their scorers share must be safe
under concurrent first use. The known shared resource is xraydb: version
4.6.2 runs every query on one unlocked SQLAlchemy session. Two cold lanes
made `chantler_energies` raise, and the line tabulation grid used to swallow
that, giving a CXR spectrum ~0.1 % off with no error (King job 22650). All
xraydb access now goes through `materials._xraydb.xraydb_locked`, and the
grid skips only elements with no Chantler table. Each lane keeps its own
`CaseConstants` (#2012) for the case, created and closed on the lane thread
by `_lane_opener`. No lane shares the coordinator's scope or another lane's.
Each lane therefore holds its own copy of the staged inputs on the device.

CuPy keeps separate allocation arenas per stream. The next exclusive
feed reuses the drained stream for each lane index on the same device in
the same process. Lane threads, claims and case constants end with their
feed. An unresolved drain poisons the runner and prevents reuse.

For host-fed blocks, the scorer packs segment columns into one aligned
pinned buffer up to 64 MiB. It charges the full allocation before copying
and retains the buffer until its usual scoring fence succeeds. Larger or
mixed-residency inputs use the existing per-column path. Host checks on
the packed columns can prove that all rows pass the population and energy
cuts or that every flight has a single row. A cutoff still recomputes the
terminal flight length and midpoint. Replacing a checked column invalidates
the corresponding shortcut.

## Payload and admission protocol

Each index owns one task token and one reservation from admission to final
release. Workers may share immutable catalog/table buffers and code only.
Case arrays/metadata must be immutable during the run; copy mutable inputs
once on the driver with budgeted storage, or reject them. Worker scratch,
random streams, growing rows, geometry/grid metadata and result dictionaries
are task-owned. No mutable array alias across cases, input/output or shared
cache; intra-payload views may be transferred together with their backing
allocation. Do not depend on future serialization to provide isolation.
Transfer ownership exactly once after the worker finishes; after publishing
its future result the worker must not read/write it or keep a reference.
Only the coordinator reads or mutates the payload during scoring. Drop it
only after GPU copies/kernels that read host memory complete (explicit event
or synchronization, including exceptional paths). Output arrays must be
independent of other cases, input/shared cache, and scratch that will be
reused. A returned/output array may be transferred without copying only if
it has exclusive ownership and its storage charge follows it. Coordinator
retains output through callback, then drops its references; callback-owned
retention is caller responsibility, explicitly excluded from the bounded
initial envelope. Avoid future/traceback retention by clearing drained
futures, payloads and exception locals; preserve exception type/message and
appropriate diagnostic chain without pinning array-bearing frames.

### Shared host-memory ledger

`runner/pool.py` currently estimates slots and `transport/host_memory.py`
checks instantaneous headroom (`MemAvailable`, visible cgroup ancestors,
optional process RSS ceiling, reserve). `AdaptiveHostAdmission.check` also
states its projection is not a reservation. Reuse these constraints but
introduce a single locked ledger in the host-memory owner, with a run lease
and per-task tokens shared between coordinator and worker. Integrate the
fixed-N per-electron allocation seams (`GrowingHostRows.reserve`, compact
and assembly copies, native batch scratch, transport output/metadata and
scoring staging); no reservation bypass via `np.empty`, native output,
allocator recovery or copies. Inventory actual allocations before enabling.
Budget in bytes throughout. Do not derive a cap from PSS alone.

Use conservative peak envelopes, including live old+new capacity during
resize, compaction/download/joins, worker temporary buffers and native
scratch, payloads held by futures, staging/pinned host copies, output, and
coordinator overhead. Shared tables/warmed runtime are a separate fixed
charge or already resident before the run budget is established. At
initialization calculate an effective incremental run budget `B` from the
minimum of configured host fraction/reserve and current cgroup/system/RSS
headroom via existing policy; account for resident baseline once. Subtract a
separate bounded scorer/coordinator allowance `S` before admitting transport.
Initially choose explicit conservative bounds from allocation inventory and
measured high-water RSS/cgroup data with margin; refuse unknown bounds. Keep
existing process-oriented worker cap as an additional ceiling until a
thread-specific estimator has been validated. No lower default worker
memory setting from the probe alone.

Maintain `reserved = S + sum(task_peak_tokens)`; under one lock require
`reserved + new <= B`. Each task's token includes its outstanding future
allocation and live bytes, not a second charge at handoff. At actual growth,
claim from its token before allocation and track live capacity (including
both allocations during reallocation); check fresh external headroom for
additional bytes, subtracting other outstanding commitments that are not
already resident. If reliable live/resident distinction is unavailable,
subtract all other tokens conservatively; do not add RSS/PSS estimates back
to available headroom. Keep the fixed budget invariant even if external
headroom fluctuates; never expand `B` from a later free-memory sample. A
fresh sample can reduce admission. Growth beyond a token fails before
allocation with `HostMemoryResourceError`; no blocking worker growth while
an earlier indexed future is needed by the scorer. Allocator failures map
to typed errors without retrying the same allocation. Memory not physically
returned by native allocators stays visible to fresh headroom checks. This
is an application admission bound, not an OS-enforced guarantee against
unrelated memory use, lazy page commitment or uninstrumented allocation.
Use enforced cgroup limits in qualification.

Submit only after atomic token acquisition. Size prefetch with both the
worker cap and total tokens, including the currently scoring payload. Let
`D` be the max number of admitted transport/payload tokens, not merely the
number of futures in the dict; require `active + queued + ready + scoring
<= D`, `running <= workers`. Choose `D` no larger than the existing
prefetch cap plus one (the current loop refills before scoring), with the
extra slot actually reserved. For a bounded stop run use `D=1` exactly.
If the next token does not fit but earlier work can release one, score/drain
in order and try on the coordinator; never wait while holding the ledger
lock. If no token fits when empty, fail as a resource refusal, not a busy
loop. Refill only after rechecking stop/admission. If admission shrinks
mid-run, do not start new work until it fits; terminal refusal must join
already started work and release all tokens. Match both arms' effective
window in comparisons; separately report any bound-induced loss of overlap.

Lifecycle (conceptual, not new production code):

```text
reserved -> submitted -> running -> ready -> scoring -> delivered -> released
                       \-> failed -------------------------------> released
             \-> cancelled ---------------------------------------> released
```

Reservation owner is the coordinator; worker allocations borrow against the
token. Worker completion does not release the token because the future still
owns a payload. Submit failure releases immediately; confirmed cancellation
releases once; running failure releases only after observation and cleanup;
scoring/callback failures release after synchronization and reference drop.
Use an idempotent, observable terminal release keyed by token ID and assert
zero live tokens (including scorer allowance) on every return/raise. Never
hold the lock across Future.result, GPU operations, callback or join.

### Native allocation inventory

This source inventory covers the private ROCm qualification route, from
`_thread_pipeline.run_thread_pipeline_qualification` through the exact CPU
per-electron core and joined GPU scoring. Here `N` is the entire case's
history count and `m` is the current batch size. Byte counts describe
array data and exclude allocator
metadata, page rounding and pages retained after a free.

| Owner and allocation site | Lifetime and current accounting | Required production evidence |
| --- | --- | --- |
| `transport/batching.py`, `host_pass.py`, `host_memory.py`, and `_host_array_claims.py` | CPU row scratch scales with batch width and row capacity. Replay snapshots, status vectors, compaction masks/copies, growing output columns, time-offset gather and representative energy use explicit claims. Old and new storage can overlap during replacement. Published row storage keeps its claim through future ownership and scoring drain. | Keep the owning-allocation tests. Force capacity replay and a step-budget retry with overlapping workers, then check low-budget refusal, ordered retirement and zero live claims on success and failure. |
| `transport/cores.py::make_cpu_transport_core`, called by `batching._drive_per_electron_batches` | Native scratch is allocated per launch, including every capacity replay. Per-electron vectors are sized to the launch's `m` histories, not the population **N**. Six base vectors total `44m` B, shell depth/counter add `16m` B, and radiative depth/counter add `16m` B. Two float64 rate vectors add `16 * rad_Z.shape[1]` B, the cutoff bound `8 * n_layers` B, and the exact elastic rate vector `8 * mott_has_table.shape[1]` B. This is the explicit source subtotal before compiler optimization. The private route preclaims this source-counted subtotal before each launch, overlapping live replay and row storage. | Attribute the measured native bound to the actual specialization and its helpers, including allocator metadata and retention. Refuse before launch when the claim fails. Exercise `m < N` and repeated launches, and distinguish native allocation lifetime from allocator retention. |
| `runner/case_tables.py`, `xsgen/store.py`, `transport/layer_tables.py`, `scattering.pack_elsepa_tables`, and `stopping.py` | The coordinator resolves source arrays, seals prepared SBETHE log arrays, and packs ELSEPA before sampling the resident baseline. Cold preparation can overlap decompression, PDF/CDF construction and snapshot copies. Workers preclaim the padded SBETHE count and log arrays as one group before allocating them. Packed radiative arrays also have explicit claims. | Bound remaining per-pass conversion and packing by verified table dimensions. Include cold coordinator preparation in the run budget. |
| `runner/_case_geometry.py`, `case_driver.case_spectrum_inputs`, `host_pass._sample_entry`, and `_energy_grid_encoding.py` | Large point-entry vectors and stream keys have claim paths. Fixed grid decoding can still allocate twice per case (geometry and payload preparation). Encoded ranges allocate with `arange`, while exact arrays can alias case inputs. The finite-footprint mask uses NumPy temporaries. | Bound decoded grid lengths before materializing them. Prepare immutable axes on the coordinator or charge copies and temporary masks on the task. Verify the result grid ownership rule, since the joined scorer returns the payload axes. |
| `runner/_thread_runtime.py`, `transport/core_specializations.py`, Numba/LLVM and native allocators | Runtime preflight initializes the threading layer. The scientific dispatcher still specializes on first use. JIT build or disk-cache load, worker stacks/TLS, native pools and allocator arenas can contribute bytes outside the task claims. A disk-cache hit can still load native code and allocate process state. | Warm the exact admitted signatures before the baseline, including readonly table argument types. Verify no new worker-side compile/load after admission. Measure remaining native/thread overhead in a fresh interpreter and assign a bounded run allowance with margin. |
| `transport/hard_radiative.py`, `_scorer_host_claims.py`, and `spectrum/cxr/_kernels.py::_RowStager` | The scorer claims hard-photon sparse vectors at full logical size, row masks/indices, population and chunk workspace, and explicit table/row staging, including the pinned upload ring. A claim persists through synchronization and reference drop. Implicit CuPy transfer storage and allocator/driver overhead can outlive that logical claim. | Attribute live and cached pinned bytes, pageable upload/download buffers and driver memory. Test allocation and event-record failures while other workers hold tokens. Confirm successful drain permits reuse and failed drain preserves quarantine. |
| `case_driver._spectrum_case_impl` and CXR, characteristic and BremsLib scoring owners | Joined scoring uses host grid/table construction, downloads, normalization and `np.interp`, phase-cache arrays, output metadata and result arrays. These coexist with the currently scoring payload and queued/ready cases. General spectrum host allocations are outside explicit staging claims. | Charge by verified maxima for grid length, reflection count, bounded row/photon chunks and live output phases. Include scorer cold starts and cached pool growth. Prove bounded callbacks and separate any caller-owned retention. |

The native gate requires attribution on the actual route, using fresh
cold-cache and matched warmed runs. Record admitted dimensions, launch/replay
counts, allocation high-water by owner, pinned pool usage and job cgroup
`memory.current`, `memory.peak` and `memory.events`. Use allocation traces
for short-lived native peaks and OS measurements for retained pages. Reconcile
overlap against the simultaneous reserved task and scorer envelopes. Any
unexplained growth or allocation outside an approved bound keeps production
admission closed. The smoke's closed ledger only verifies its recorded claims.

### Process memory, retention and worker file access

The matched matrices (jobs 17157 and 17109) show that ledger claims do not
bound process memory. Over the resident baseline, sampled peak PSS grew by up
to 1.2 times the peak claimed bytes in 40,000-history batches, and by several
times in a first small batch. The largest unclaimed growth was 0.83 GiB on
ROCm and 0.70 GiB on CUDA, inside the 2 GiB experimental scorer allowance.
That is an observation on two fixtures, not a bound.

Jobs 17201 (ROCm) and 17202 (CUDA), pinned to `23df61492c28`, repeated
40,000-history, 32-case batches in one interpreter and read glibc
`malloc_info` between batches.

| Observation | RTX 5080 | Radeon 8060S |
| --- | --- | --- |
| Live heap over 12 batches | flat from batch 2 (436 or 442 MiB) | grows about 2.6 MiB per batch |
| Resident after a batch, 4 workers | 2.4–3.2 GiB | 2.1 rising to 3.7 GiB |
| `malloc_trim` after the last batch | 1.0–1.1 GiB | 2.4–2.8 GiB remain |
| `malloc_trim` between batches | holds 1.04–1.09 GiB | does not hold; 2.8–3.0 GiB after trim |
| `MALLOC_ARENA_MAX=2` | no improvement | worse: 5.7 GiB by batch 7 |
| Warm-process coordinator | flat 1.61 GiB | 1.52 rising to a 2.08 GiB plateau (job 17211) |

Retained pages are glibc allocator retention on both devices. A fixed
`MALLOC_MMAP_THRESHOLD_` of 1 MiB holds ROCm resident memory at 1.03–1.09 GiB
(job 17211), including the part `malloc_trim` had left. The small ROCm live
growth also appears in the process-fed coordinator, so it is not specific to
threads; its owner is not identified.

Job 17215 swept the threshold on ROCm in one allocation, eight batches per
arm with 32 cases of 40,000 histories. Wall time is the median of seven batches
relative to the unset default at the same worker count.

| Threshold | Wall, 4 / 2 workers | Resident after a batch, 4 / 2 workers |
| --- | --- | --- |
| unset | 10.56 s / 11.87 s | 2.6–4.5 / 1.9–2.5 GiB |
| 1 MiB | +15.6% / +16.5% | 1.04–1.09 / 1.02–1.05 GiB |
| 4 MiB | +10.5% / +10.8% | 1.23–1.26 / 1.12–1.18 GiB |
| 16 MiB | +6.9% / +4.2% | 1.81–2.05 / 1.59–1.79 GiB |
| 64 MiB | +1.2% / −0.4% | 2.6–3.9 / 2.5–2.6 GiB |

The original sweep used the default allocator for the process reference.
The #1645 qualification uses `MALLOC_MMAP_THRESHOLD_=16777216` from process
start for both arms. This setting is a candidate for long-lived coordinators
based on the measured resident reduction at the 16 MiB threshold. A matched
comparison under that threshold is required for a release decision. Retention matters for a long-lived
coordinator. In the ROCm `MALLOC_ARENA_MAX=2` arm, once a batch started at
4.9 GiB resident, admission could no longer fill the matched depth. The next
run's baseline includes retained pages, so the ledger stays conservative and
throughput is what degrades.

The same jobs ran a Python audit hook on the transport worker threads, with
ordinary table caches evicted after sealing. In both warm batches on each
device, workers compiled no signatures, imported nothing, and opened only
`/proc` and cgroup headroom files. The cold batch additionally opened Numba
cache entries and Python sources and imported
`runner.emission_adapters`. The hook sees Python-level opens, not file access
inside native libraries.

## Stop, errors and shutdown

The coordinator alone calls `should_stop`, timing/activity, `on_case_error`
and result callback. An optional worker progress sink is private per task;
if added later it publishes bounded data events only, never user callbacks.
A worker-start gate linearizes a queued task's transition to running with
the coordinator's latched stop/abort state. A stop predicate becomes binding
when the coordinator observes it (not an unknowable external instant). Do
not call the predicate on workers. Check before first submit, each refill,
and after delivery/skip; bounded depth one preserves the current no-speculation
contract. Never clear a latched true stop. Graceful stop cancels queued work,
scoring/delivering all started cases in input order with ordinary error rules;
never-started indices remain `None`. A running native call is not forcibly
interrupted. On abort cancel queued work, join started calls, discard their
undelivered payloads without invoking result callbacks, and preserve the
primary exception. Already published checkpoints/results remain untouched.
A start after the latch is a test failure, not acceptable merely because the
probe saw fewer late starts than processes.

| Event | Required response |
| --- | --- |
| Stop true before entry / refill | No new starts after latch, cancel queued, drain started on graceful stop; return input-ordered slots. |
| Transport or score raises ordinary case exception | On coordinator consult `on_case_error` once; true skips only that case, false/missing aborts; no success callback on skipped case. Release token; preserve exception. |
| Broken executor, admission invariant/device-owner violation, callback/hook/predicate error, `BaseException` | Fatal irrespective of skip hook; latch abort, cancel, join and clean up; no further publication. If a worker signals a fatal fault, latch the start gate immediately, then propagate on coordinator. |
| Device OOM | Only driver uses existing forced-GPU chunk retry and pool recovery. Exhaustion follows compute-failure policy; never switches global backend to CPU. Synchronize before releasing storage. |
| Submit raises / shutdown raises | No orphan token; always attempt cancellation, join and release. Secondary cleanup errors attach to primary failure, not replace it; if no primary, propagate cleanup error. |

Use `try/finally` around executor creation, initial submission, scoring,
callbacks and final reporting, not merely the context manager's implicit
shutdown. On abort use `cancel_futures=True` where supported plus explicit
future cancellation and observation, then `shutdown(wait=True)`. Join
before releasing backend lease, math scope or shared-cache state. No worker
may synchronously wait for the coordinator or another transport future.
Keep both the `keep_results=False` result slots and checkpoint behavior of
`_CaseRun.deliver`; do not introduce a new persistence path.

## Shared-state register disposition

Numbers correspond to the [#1423 audit](concurrent-case-audit.md). All
resolutions below are proposed gates, not claims that the current code has
passed them. Named owners are source modules, not assigned individuals.

| Row | Owner | Required resolution / verification before opt-in |
| --- | --- | --- |
| 1 GIL | `transport/core_adapters.py` | Reuse #1458 audited `nogil` entry points; confirm actual per-electron core and concurrent launch, RNG parity and CPU scaling. |
| 2 core pin | `montecarlo/realization.py`, `runner/adaptive.py` | Fresh task context + explicit CPU pin; test conflicting inherited pin and failure reset. Refuse marked/adaptive cases. |
| 3 worker env | `_worker_bootstrap.py`, `runner/scheduling.py` | Never invoke process bootstrap or `_single_thread_blas` for threads; preflight native limits and frozen environment, test unchanged globals and priority. |
| 4 environment | `_util/env.py`, runner admission | One frozen run environment; refuse varying per-case settings requiring environment changes, prohibit mutation until drain; test preflight mismatches. |
| 5 LRU memos | `materials/atomic.py`, `materials/photon_cross_sections.py` | Keep existing locks; rerun memo eviction stress with real threaded pipeline. |
| 6 plain caches | `runner/lattice_share.py`, `transport/stopping.py` | Verify deterministic duplicate fills, immutable values and safe eviction; unaudited mutation/clearing forbidden during active readers. |
| 7 locked caches | `transport/shell_transport.py`, `transport/radiative_moment_transport.py`, `materials/catalog.py` | Concurrent cold/hot fill and eviction tests for each reachable cache; prove complete publication and immutable reads. |
| 8 lazy singletons | `runner/lattice_share.py`, spectrum/kernel owners | Warm safe host initialization or lock idempotent first use; device lazy initialization only by scorer; simultaneous import/first-call test. |
| 9 cached tables | `materials/photon_cross_sections.py` and reachable table owners | Confirm read-only values, duplicate builds safe and memory charged; mutation/eviction stress. |
| 10 contexts | `runner/transport_options.py`, `runner/recovery.py`, `_physics_fallback.py`, `_math_mode.py`, coverage/prefetch owners | Fresh context per submission, isolated mutable sinks, homogeneous process math; forced GPU/no global switch; test overlapping distinct sentinels and exception cleanup. |
| 11 parallel Numba | worker/feed admission, transport kernels | Ordinary GIL, verified thread-safe native layer and one thread mask; two simultaneous real parallel launches in subprocess, workqueue refusal. |
| 12 RNG | per-electron transport adapters, case lowering | Same seeds/realization/range, no reseeding by worker; shuffled completion parity. Refuse cone split, channeling, layered and adaptive paths. |
| 13 resource policy | `runner/chunking.py`, `runner/oom.py`, `runner/recovery.py`, realization | Lease and worker guard; all pool mutation/recovery on driver, reject CPU backend rebinding and marked cases. Inject errors and assert caller thread/device. |
| 14 host admission | `transport/host_memory.py`, `runner/host_admission.py`, `runner/pool.py` | Atomic byte ledger and allocation claims; contention, shrink, oversize, resize, every exit-path accounting. Adaptive admission out of scope. |
| 15 sizing | `runner/pool.py`, `host_cpus.py` | Conservative measured peak envelope plus scorer headroom; existing process cap as ceiling; enforce cpuset/quota; test token and worker limits. |
| 16 device contexts | `runner/scheduling.py`, `stream_overlap.py`, backend owner | One scoring owner, forbid nested overlap and all worker device access; instrument allocation, launch, pool and recovery thread IDs. |
| 17 callbacks/stop | `_CaseRun`, `execution/protocol.py` | Linearized start gate, ordered graceful drain, abort cancel/discard, coordinator-only hooks; barrier-controlled tests. |
| 18 ownership | `runner/case_driver.py`, `_CaseRun.deliver`, checkpoint coordinator | Transfer owned payload, immutable shared inputs, synchronized release, independent output; alias checks and mutation isolation; callback persistence unchanged. |
| 19 concurrent tests | `tests/montecarlo/runner/`, `tests/materials/`, execution tests | Real concurrent threads with deterministic barriers and subprocess timeout, not synchronous fake only; remote device qualification below. |

### Shared-cache audit of the qualification route

The exclusive runner lease rejects competing guarded runner entries.
Direct callers and administrative mutation of process globals or table files
require caller exclusivity. A cache reached by both workers and coordinator
needs its own ownership proof even with the lease.

| Cache or initialization owner | Branch behavior | Gate and verification |
| --- | --- | --- |
| `shell_transport.cached_shell_inelastic_tables`, `radiative_moment_transport.pack_transport_moments`, `_thread_table_pins.ThreadTablePins` (#1423 rows 7 and 9) | Coordinator prepares one signature, then seals pins. Shell pins freeze an independent snapshot; moment pins retain the read-only packed array. Workers compute keys and use the sealed view before ordinary LRU lookup. Unknown keys raise an invariant error before a cold build, disk-cache access or eviction. | Keep `test_thread_table_pins.py` tests for miss/refusal, read-only values and eviction survival. With real workers, force ordinary LRU eviction after sealing and verify identical payloads with zero worker misses/builds. Key construction and radiative exact re-packing still belong in the allocation inventory. |
| `runner/case_tables.py` and `xsgen/{store,elsepa/catalog,sbethe/catalog}.py` (rows 6, 7 and 9) | Preflight resolves verified SBETHE and ELSEPA records once and stores read-only snapshots. Workers look up the sealed inputs and the coordinator-packed layer tables before consulting any loader. | Verify paired parity after replacing a source file or clearing the ordinary cache. Record resolver and cache access during real overlapping transport. |
| `xsgen/bremslib/tables.py::_prepared` and `_prepared_cache.py` (rows 7 and 9) | The coordinator snapshots each prepared BremsLib table, including arrays returned by the in-memory builder fallback. Worker transport and coordinator completion/scoring use that snapshot. Photon completion also verifies the payload table identity. | Exercise cold and warm paths, forced process-cache eviction and persistent-cache failure. |
| `transport/stopping.py::_CROSSOVER_CACHE` and `materials/catalog.py` (rows 6–8) | The coordinator calculates the stopping crossover values when packing the immutable layer inputs. The default catalog has an initialization lock. Refresh can clear the reciprocal-basis cache and rebind catalog views. Its one non-test caller, `materials.save_material`, is a guarded runner entry: the run lease refuses it before any write. | Keep the refusal test. Environment-selected catalog changes are caught by the run's environment check; direct calls to the private refresh helper and edits to catalog files stay outside the contract. No SRD64 Mott or energy LUT build for this exact ELSEPA shell/radiative path. |
| `materials/atomic.py`, `materials/photon_cross_sections.py`, `materials/crystal.py`, `runner/lattice_share.py`, and `spectrum/characteristic.py` (rows 5–9) | Fixed-grid worker transport bypasses policy/reflection selection. Joined scoring owns the Henke/attenuation memos, reciprocal basis, lattice-share preparation, and packaged characteristic tables. Per-case CXR and phase caches are owned by the coordinator's score call. | Keep existing memo locks and eviction coverage. Assert scorer-only use for reachable scoring cache operations while workers are active. Attribute cold fill and resident bytes to scorer/run budget. Reject automatic grid/reflection paths that would change this ownership. |
| `transport/core_specializations.py`, Numba dispatcher, and `runner/_lazy_device_imports.py` (rows 1, 8 and 11) | CPU specialization objects exist before submission, but first scientific call can compile/load. CuPy lazy `cupyx` loading is forced on a helper before payload creation. Prior ROCm and CUDA diagnostic smokes linked first-score imports to retained transport frames. | Assert no worker compilation after warm-up and test simultaneous real launches of the admitted signature. Keep the lazy-import and pinned-transfer retirement regressions, and verify from a cold ROCm process. Use the standard runtime guard to refuse unqualified layers. |

Run the source-table and dispatch tests with overlapping real transport
workers and the actual scoring path. Compare per-seed scientific digests
against the matched process route while recording table identity, disk reads,
cache builds/evictions and their calling thread. Inject an unknown signature
and an initialization failure. Both must abort before workers can
publish a payload, with the normal lease and reservation cleanup.

## Implementation slices and test plan

Review this document before production integration. Each slice has an
independent deliverable and a negative test. The branch has private
prototypes of the ledger, worker isolation and bounded feed. The inventory
and cache audit identify what those prototypes still need to enforce.

1. **Host admission and ownership:** add ledger and explicit allocation
   claims under `transport/host_memory.py`, integrate the supported fixed-N
   transport/scoring allocation inventory. Deterministic two-thread test:
   both see the same initial headroom but only one token fits; test resize,
   shared tables, low cgroup headroom, allocation failure, cancellation,
   token transfer, idempotent cleanup and headroom shrink. Keep ordinary
   process policy unchanged. No executor required to test these primitives.
2. **CPU-only task and device isolation:** implement phase-specific guard,
   per-submission context wrapper, frozen settings, verified native runtime,
   supported feature predicate and run lease. Test worker starts under
   GPU-enabled interpreter, prohibited device calls, mixed math/realization,
   simultaneous cold cache initialization and eviction, two real Numba
   parallel calls and context reset. Test refusal before checkpoint effects.
3. **Bounded feed integration:** add opt-in selection/runtime reporting at
   `run_cases` and local execution layer, reuse ordered scoring helpers and
   ledger. Test unchanged default/auto/CPU/serial topology; cap and refill
   with out-of-order workers; stop-before-submit and stop-after-first;
   injected transport, scorer, callback, timing, activity, predicate, submit,
   broken pool and BaseException failures; skip true/false; cleanup and no
   starts after latch. Test allocation failure at each transition. Use real
   threads plus barriers/events with finite timeouts; verify every hook on
   driver thread and exact completion/slot order. On a forced-GPU retry
   inject failure and assert no CPU backend switch. Compare payload and
   spectrum with the process baseline and check no cross-case mutable
   storage (including nested arrays/views); mutate one delivered output and
   verify the other outputs and shared inputs unaffected. Exercise callbacks
   writing normal checkpoints and compare loaded records and identities.
4. **Remote qualification and release review:** add a maintained comparison
   driver using the real option, not the #1595 monkeypatch for the thread
   arm. Record evidence, update scope/thresholds only through review, and
   decide whether to expose the opt-in. No default change in any slice.

Suggested focused tests live alongside `tests/montecarlo/runner/` scheduling,
OOM and stream-overlap tests, `tests/materials/test_memo_thread_safety.py`,
`tests/scan/test_adaptive_api.py` (existing context and ownership regressions)
and execution protocol tests. Name new modules according to existing test
inventory. Run via `pixi run --locked test PATH`, static gates via
`pixi run --locked verify-quick`, and docs via `pixi run --locked pyrite-dev docs`.
Keep native concurrency tests in a timeout-controlled subprocess so a deadlock
or Numba abort is a failed test, not a hung CI worker. Slow/large tests are
explicitly marked and run remotely. Test both supported ordinary-GIL Python
runtime environments before admitting either. A local NumPy or fake device
smoke is a structural test only, not GPU parity evidence.

## Remote qualification protocol and go/no-go

Use `pyrite remote` on the qualified AMD target, not heavy local GPU runs.
Preflight synced commit, explicit catalog and table verification, correct
vendor/environment, enforced cgroup RAM, no other GPU consumers, sufficient
bound CPUs, Numba layer and thread limits. Preserve actual remote commands,
Slurm job IDs, source/fixture hashes, backend/device/driver and Python/Numba/
BLAS versions, GIL state, affinity/quota, math/core/seed, table identities,
worker count/depth, resource policy and cap, raw JSONL and hashes. The pinned
remote deployment does not necessarily ship `scripts/`; stage the exact
committed probe/qualification driver and its fixture explicitly, log hashes,
and execute it in the deployed environment. Do not compare a modified or
unqualified runtime with historical measurements as if paired.

Use `checks/streamed_scoring_memory.py::_case` with `point_spot=True` and
`fixed_reflections=True` for both arms. Use seeds `0..count-1`, 30 keV, 1 µm,
and identical physics, table data and fixed grids. Repeat the #1595 matrix of
40,000 histories, 8 and 32 cases, and 2 and 4 workers on this fixture. Add the
same case and worker counts at 1,024 histories to assess a much smaller
payload in the admitted family. Measure each
configuration against fresh production process, warmed reused process and
thread-fed arms. Warm both reusable arms and prove all workers initialized;
measure real fresh process startup separately. The warm process arm may use
a test-only pool injection but must not change the scheduler's admission,
scoring or case semantics. Record actual arm type; do not label the disposable
probe's `threads` arm as production validation.

For historical fixture verification only, the existing probe takes these
arguments inside the remote deployment (substitute the remote environment's
actual Pixi invocation and use the preflight above):

```bash
export PYRITE_MC_BACKEND=rocm PYRITE_MC_TRANSPORT_CORE=per-electron
export PYRITE_MATH=reproducible NUMBA_THREADING_LAYER=threadsafe
export NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pixi run --locked -e amd python scripts/thread_fed_pipeline_probe.py threads 40000 32 2 4
pixi run --locked -e amd python scripts/thread_fed_pipeline_probe.py procs-warm 40000 32 2 4
pixi run --locked -e amd python scripts/thread_fed_pipeline_probe.py procs-cold 40000 32 2 4
pixi run --locked -e amd python scripts/thread_fed_pipeline_probe.py trials 1024 8 2
```

The maintained comparison driver is `checks/thread_pipeline_integration.py`.
Run it after the pinned deployment preflight with the same explicit backend,
math, core and native-thread settings above, using the job's AMD environment.
A representative matched configuration uses eight cases and two workers:

```bash
common=(--histories 1024 --cases 8 --workers 2 --depth 4 --samples 4 --match-depth)
pixi run --as-is -e amd python checks/thread_pipeline_integration.py process "${common[@]}" --json process.json
pixi run --as-is -e amd python checks/thread_pipeline_integration.py process-warm "${common[@]}" --json warm.json --reference process.json
pixi run --as-is -e amd python checks/thread_pipeline_integration.py thread "${common[@]}" --task-mib 1536 --scorer-mib 2048 --json thread.json --reference process.json
```

The matched process arm adjusts only prefetch. Its scoring payload occupies
one slot in addition to queued transports when the runner refills before scoring.
Both arms report the observed maximum live slots. Omit `--match-depth` on the
process arm to measure its production admission and prefetch. Run
`--evict-tables` on the thread arm in a separate parity trial to clear the
ordinary shell, radiative, BremsLib and crossover caches after sealing.
Run the thread arm with `--trial stop`, `--trial score-failure` or
`--trial low-budget` as separate correctness trials. These check depth-one
stop after one callback, cleanup after failure in the joined GPU scorer,
and refusal when a worker has a one-byte reservation. Pair a
retry trial with the same seeds and fixed grids using
`PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS` and `PYRITE_MC_ELECTRON_BATCH_MAX` to
exercise step-budget retries and subcase launches. Verify repeated native
scratch claims and zero residual claims.
The sample records include bitwise digests, logical payload bytes,
transport and scoring overlap counts, process-tree RSS/PSS/USS, and
per-phase claim counts and peaks on the thread arm. For the enforced-bound
trial, allocate 24 GiB and pass `--max-cgroup-mib 24576` to every arm. The
driver records the tightest visible cgroup limit, kernel memory peak and event
counts. It checks those events for both successful batches and failure trials.
The cap governs aggregate cgroup memory, including the allocator and joined
scorer output. PSS and reservation peaks describe different quantities. The time from worker return to the coordinator payload hook includes
waiting for earlier cases. The task and scorer MiB options are experimental
test inputs. Published qualification still requires the allocation attribution
and failure cases specified above.

Use two passes with reversed arm order (rotate the middle arm between
configurations), at least four batches per arm/pass; discard and report the
first batch separately, giving six steady-state samples. Keep identical
worker counts, effective depths, scoring chunk policy, CPU affinity,
GIL/native layer and cap for matched comparisons. Also compare natural
resource-admitted production defaults as a separate operational arm. Use
identical instrumentation and digest overhead, and report any throttling.
If timings vary materially or thresholds straddle pass/fail, add paired
passes; do not pick best-of-N. Run stop/failure/ownership/admission trials
separately with barrier-controlled injection; record start/latch/finish
and release events, including failures and maximum ledger occupancy.

For each sample report wall time, startup, transport totals, worker-end to
driver-receipt handoff (pickle/unpickle and wire bytes where applicable),
wait, GPU spectrum time, memory sampling interval (at most 50 ms where
practical), peak aggregate tree PSS/USS/RSS, cgroup memory peak/events,
GPU memory, ledger high-water and cancellation drain. PSS sampling can miss
short peaks, so use allocation and enforced cgroup evidence for admission.
Report raw per-batch values, medians/ranges and paired relative differences;
never sum overlapping phases to reconstruct wall time.

**Mandatory correctness gates:** match payload and all scientific output
arrays/metadata by input seed (dtype, shape and bytes, realized counts,
physics provenance, excluding only explicitly enumerated timing/private
operational keys) across process/thread on the same backend/device and
math/realization. Check every seed in every qualification batch, not just the
first; measure digest cost symmetrically or in separate identical replay
passes. Check callback order, output ownership, checkpoint compatibility,
no fallback, no worker GPU calls, no context contamination, zero residual
tokens on every exit, no memory-limit/OOM events and no late starts after
the stop latch. All supported option/refusal tests must pass. Any mismatch,
crash, unexplained OOM, unaccounted allocation, device access or ownership
violation is a no-go regardless of performance. No loosening numerical
criteria to pass; no cross-device bitwise claim.

**Proposed performance gates (review before running):** on the large workload
require at least 10% median wall reduction or 15% median peak PSS reduction
vs warmed processes in at least three of four configurations; the other
metric must not regress by more than 5% in any large configuration. On the
smaller workload require no more than 5% median wall or PSS regression in
each configuration. Check both reversed passes independently for direction
of improvement; repeat if run noise exceeds the decision margin. A smaller
workload failing the performance gate is a reason to narrow the opt-in to a
validated payload/workload envelope and repeat qualification, not to invent
a history-count threshold after seeing one noisy sample. Report fresh-pool
comparison separately (startup savings alone do not qualify the steady-state
claim). Require bounded drain and memory enforcement tests independently of
throughput. Thresholds are proposed engineering decision criteria, not
measured results or claims of universal superiority.

## Review checklist

- [ ] Accept or revise the narrow scope, option name and refusal/lease model.
- [ ] Approve the allocation inventory and ledger ownership before feed work.
- [ ] Approve every applicable register resolution and named test owner.
- [ ] Approve the matched qualification matrix and decision thresholds.
- [ ] After implementation, review actual remote evidence and decide go/no-go.

Current recommendation (2026-12-03, after #1645): **CUDA conditional go for
20,000 and 40,000 histories per case (as measured) on the qualified HOPG
fixture; ROCm no-go
until requalified; no-go at 4,096 histories and below; the route stays private
and the process-fed path remains the production default**. See the decision
under "Production-gate qualification (#1645)". The earlier 2026-12-02
recommendation (conditional go for large payloads on both devices) is superseded:
repeat measurements did not clear the four-worker ROCm gate. Since #1705 the
CUDA envelope is the default through `gpu_transport_executor="auto"` (see
"Experimental CUDA admission and opt-in"); the process-fed pipeline remains
the default everywhere else and the reference.

- Go: continue to staged implementation on CUDA only, within the envelope in
  the decision above.
- No-go: 4,096 histories and below. 10,000 histories is borderline and stays
  outside the envelope.

The four gates below were tracked in
[#1645](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1645)
and are resolved as stated in each item and in the decision above.

- Gate, memory: ledger claims do not bound process memory. The bound is an
  enforced 24 GiB host cgroup limit; the largest thread-arm kernel peaks were
  5.064 GiB (ROCm) and 4.908 GiB (CUDA).
- Gate, retention: long-lived coordinators set
  `MALLOC_MMAP_THRESHOLD_=16777216` at process start. Both arms were
  requalified under it.
- Gate, dispatch warm-up: the private route calibrates one task of at most
  64 histories with a 64 MiB transport reservation in the same interpreter
  before sampling resident RSS. Admitted CPU transport refuses a dispatcher
  miss before Numba can compile or load an overload. The calibration runs
  with the same table pins, per-electron core and initial step-budget settings.
- Gate, envelope predicate: the qualification driver records the sum of
  logical NumPy row-column bytes per case. This excludes metadata and the two
  hard-photon completion fields. The private runner can enforce a byte
  interval against the completed worker payload before entering photon
  completion or spectrum scoring. Transport allocation before handoff is
  subject to the task reservation and the cgroup cap. The byte interval and
  fixture scope are qualified together.
