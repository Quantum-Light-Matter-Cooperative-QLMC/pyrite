# Opt-in thread-fed GPU scoring pipeline (proposal)

Status: **proposed, not implemented or approved**. Design for
[#1602](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1602),
reviewed against source `934b1a1f5cbd34ffa262172b8bfb562798e0c18f`.
This is a reviewable implementation contract, not a change to the default,
public API, numerical realization, physics or checkpoint schema.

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

## Proposed admission and opt-in

Proposed local runner option `gpu_transport_executor="process" | "thread"`
(default `process`), keyword-only, forwarded consistently by the local
execution/runtime-plan path. Name and API promotion require review. First
implementation can keep the option experimental/internal and API-only; no
CLI/profile/config/env aliases in the first slice. Do not add a numerical
case field or bind a new transport realization merely because threads were
selected. Report the actual executor, workers, depth, budget and refusal
reason in runtime diagnostics, not scientific identity. If later exposed
publicly, follow the API checklist and update the declared surface; external
executors must reject the nondefault option unless explicitly supported.
Validate before checkpoint/cache mutation using the existing execution
validation hook where available, and validate again on lowered cases before
submission. No silent ignoring of an explicit thread request.

Initial qualification envelope (deliberately narrow, allowlist rather than
best-effort dispatch):

- Explicit `engine="gpu"`, available qualified ROCm device, one driver and one
  active pipeline per process, ordinary GIL-enabled Python. CUDA, other GPU
  vendors, free-threaded Python and multi-GPU (#1411) are refused until
  independently qualified. No concurrent independent simulations or external
  GPU consumers in the interpreter; caller must provide exclusive ownership.
  An internal run lease must reject competing runner entry points that could
  mutate backend/resource state; uncoordinated direct kernel/API calls are
  outside the contract, not made thread-safe by the lease.
- Fixed-N homogeneous single-slab, CPU per-electron transport only, with
  explicit effective CPU per-electron pin, fixed grids, ordinary joined
  scoring, reproducible math, and the exact transport/emission features of
  `scripts/thread_fed_pipeline_probe.py::build_cases`. Start with the
  maintained HOPG case from `checks/streamed_scoring_memory.py::_case` and
  smaller history counts of that same family. At implementation, turn its
  lowered fields into a positive capability predicate; audit every accepted
  feature and reject unknown/unvalidated transport or scoring features.
  Do not hard-code a material name as a substitute for capability validation.
- Reject adaptive precision (including streamed/replay), automatic grids or
  reflection selection, channeling, cone split, layered/grooved targets,
  additional beam/particle models beyond the fixture, trajectory capture,
  transport-only, history sharding, directional observations, optional
  unaudited scoring modes, spill/restart, backend fallback and mixed cores.
  These are scope restrictions, not assertions of bugs in their process paths.
- Unmarked cases only initially. `realization.py::realization_context` enters
  `scoring_scope` even on `_transport_case`; an explicit CPU-scoring record
  enters `_cpu_spectrum_backend`, which rebinds `xp`, `REAL`, `BACKEND` and
  `_RESOURCE_POLICY.gpu` process-wide. Reject all marked cases until an
  independently reviewed phase-specific realization split proves compatibility.
  Never delete a marker or change a case's identity to make it admissible.
- Resolve the ordinary process arm's inherited transport pin and compare each
  effective core before accepting. Do not replace its automatic lockstep
  selection with per-electron implicitly. Refuse explicit CUDA or lockstep,
  incompatible math, an unavailable device, conflicting environment,
  insufficient memory/CPU count, or `max_workers=0`/effective workers below
  two. Empty input may return the existing empty result without opening a
  pool. For the initial streaming-memory contract require `keep_results=False`
  and a coordinator callback; the callback must not retain arrays without an
  external budget. Refuse capture and directions even when all entries happen
  to be empty unless the option is absent.
- An explicit thread request gets a typed option/configuration or resource
  error, not automatic process/serial/CPU fallback. For a subsequent attempt
  the caller may choose `process` explicitly. Never replay completed or
  partially published results on another executor automatically.

A future enlargement of the scope needs its own capability checks, tests
and qualification data. In particular CUDA and default `fast` workloads are
not covered by the initial reproducible ROCm proposal.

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

## Implementation slices and test plan

Review this document before opening implementation PRs. Each slice has an
independent deliverable and a negative test; do not enable the option until
all slices land. Suggested follow-up issue boundaries (not yet filed):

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

Reference workload: use `scripts/thread_fed_pipeline_probe.py::build_cases`,
which builds `_case("hopg", ne, 30.0, 1.0e4, seed)` from
`checks/streamed_scoring_memory.py`; seeds `0..count-1`, 30 keV and 1 µm,
identical physics/table data and fixed grids. Reproduce #1595 40,000 histories,
8 and 32 cases, 2 and 4 workers. Add 1,024 histories, 8 and 32 cases, 2 and 4
workers to assess a much smaller payload (same admitted family). Measure each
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

The future qualification harness must take equivalent explicit workload,
worker/depth, sample and arm arguments and call the real thread option.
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

Current recommendation: **go for the isolated implementation slices after
review; no-go for production opt-in until qualification; no default switch**.
The existing process path remains usable throughout. The independent ledger,
worker isolation and feed integration boundaries are justified by distinct
risk/ownership and can be tracked separately after design approval; no new
issue or implementation is implied to be complete here.
