# Analyze performance profiles

Use performance profiles to diagnose slow runs and compare changes to PyRITE's
execution settings. Optimize **uncached, compute-weighted throughput**
(`done_cost / elapsed_seconds`), not CPU or GPU utilization alone. Keep the
scientific workload fixed when comparing execution configurations.

For an editable introduction to history counts, convergence and runtime, use
[Sampling, convergence and performance](../notebooks/designing/07-sampling-convergence-performance.ipynb).
This recipe diagnoses an existing run using its execution telemetry.

## Interpret progress and phase summaries

Use the live dashboard in `pyrite run` or `pyrite remote job attach JOBID`.
Read the job state first, then the active material under **Case progress**.
Completed materials retain their case counts and cache split. Materials
without a progress record appear separately.

| Display | How to read it |
| --- | --- |
| Compute | Estimated fraction of work completed, weighted by case cost within each material. A slow case can move this further than a cheap case. |
| Cases | Completed cases include cache hits. A `~` before a total means some materials have yet to report their grid size. |
| Time | Active compute time across material slots. The job ETA uses completed intervals when available. The time in the current step can keep increasing while the counts stay fixed. |
| Histories | Progress within a pass of the active case. Adaptive stopping shows the configured ceiling. A transport ETA covers fixed-total batches only. Scoring can continue afterwards. |

Case progress appears at the default detail level. **v** cycles through
the default, `-v` (allocation and adaptive checks) and `-vv` (runtime plan,
resource samples and recent diagnostics when available). **b** and **n**
move back and forward when the report spans multiple pages. From the first
page, **b** jumps to the last. **f** freezes the display for copying. Press
it again to resume updates. The work continues while the display is frozen.

For a local sweep, use `-vv` to see recent messages about crystal orientation,
cache reuse and checkpoint saves. After the last update, the terminal keeps
the checkpoint paths and any cases dropped by the penetration watchdog.
Piping stdout preserves the ordinary line-by-line sweep log.

**Ctrl+C** interrupts a foreground local run. In the SSH attachment it
detaches and leaves the job running. In an attachment, **p** requests a
partial checkpoint pull and **x** requests cancellation. Wait for the
confirmation prompt, then press **y** within six seconds. Any other key
disarms the request. Use `pyrite remote job status JOBID -vv` for a full
snapshot without interactive paging.

In a remote report, **Nodes** shows the running allocation. A pending job
can show a **Reason** instead. **Compute usage · SSH host** samples the host
serving the SSH connection. It can show activity from other jobs, including
GPU activity during a CPU run. The allocated nodes may be elsewhere.

### Check a distributed run

With a [Dask execution profile](running-on-a-cluster.md#preview-then-run),
read the coordinator's **Execution** and activity lines together. For example,
`Dask · 7/36 work units · attempt 2` means the coordinator has verified
seven complete units and is on its second attempt. A unit can cover several
cases. Retries cover pending units.

Case counts advance as each result is verified. The ETA uses the time
between deliveries that add cases. If one Dask task returns two cases
together, a fresh run still needs another delivery to estimate its rate.

The experimental Python
[`ShardedDaskExecutor`](../reference/cluster-execution.md#mixed-cuda-and-rocm-history-shards)
also reports task completions and the latest stage through its activity
callback. Multiple tasks can finish before a single case is available.

**Coordinator usage** describes the machine running the driver. For worker
memory, task placement and the task stream, use the
[Dask dashboard](https://docs.dask.org/en/stable/dashboard.html) if enabled
at your site. PyRITE does not poll each worker for within-case histories.

### Read the final summary

Non-interactive runs report activity periodically on stderr, including elapsed
time while a phase is waiting on an opaque operation. Scoring reports work
at host boundaries that have returned completed results. Use `--no-progress`
to suppress the dashboard, periodic messages and the phase summary. JSON
output also suppresses them.

The end-of-run summary reports elapsed time from material-run initialization
through checkpoint publication and the available host timings and work counts
for new cases. Transport and scoring times sum elapsed time across cases, so they
can exceed overall wall time when workers or phases overlap. Scoring setup and
reduction are shown separately where the runner measures them. Streamed
transport and scoring share one elapsed time because they alternate within a
case. The grid spill summary counts affected cases and reports the largest
recorded spill. Checkpoint I/O counts write operations, including consolidation.
For Slurm arrays, reported task time includes setup, computation and
publication for each reported attempt. Replay reports its first and warm
scoring passes separately and times shard reads and reduction.

Use a performance profile for sampled memory and transport feed wait. Process
peak RSS comes from the process high-water mark observed at case completion.
GPU allocator-pool reservation describes the process allocator. It may miss
peaks between samples and excludes unrelated device allocations. Driver feed
wait measures the host waiting for transport, which can overlap device work.
Use a CUDA trace to measure copy duration and GPU idle intervals. Compare
repeated warm runs with and without diagnostics to quantify their sampling and
tracing cost.

## Collect and analyze a run

`PROFILE` must be an existing catalog profile (`pyrite profile list`), not an
arbitrary label. For example, to profile one material on a remote worker:

```bash
pyrite-dev perf mos2_heavy -m mos2 --remote --workers 6 -i 1 --detach
# After the job finishes:
pyrite remote performance pull mos2_heavy
pyrite-dev performance analyze mos2_heavy --sample-period 1
```

`pyrite-dev perf` runs without shared-cache reads or writes, so production
checkpoints are unaffected. Remote profiling supports one live job per named
profile; finish the previous job before submitting another. Repeat each
configuration at least three times. Use `--performance-dir PATH` with the
analysis command if the logs are outside the default performance directory.

`pyrite remote performance pull PROFILE` searches the base checkout and every
revision-pinned deployment (`pyrite remote sync --pin`, `--deployment SHA12`)
over one SSH listing. Base-checkout artifacts land in
`pyrite-output/performance/PROFILE/<job>/` as before; deployment artifacts land
in `pyrite-output/performance/PROFILE/<sha12>/<job>/`, so a job or file name
repeated across revisions is never overwritten. Each `pulled ...` line names its
source revision, and `--revision SHA` (12 or more hex digits, or `base`)
restricts the pull to one source. The automatic pull after an attached run
fetches only the source that run used.

`pyrite remote performance list` and `rm` cover the same sources and print
deployment directories as `PROFILE/<sha12>/<job>`. `rm` checks each job's state
in the checkout that owns it and still previews unless `--yes` is given.

The analyzer reads the source revision from that layout: `sessions.csv` has a
`revision` column, and `summary.md` warns when successful sessions come from
more than one. A flat `<job>/` log identical to a `<sha12>/<job>/` log is
counted once.

The analyzer writes to `pyrite-output/performance/<profile>/analysis/`:

| File | Purpose |
| --- | --- |
| `sessions.csv` | One row per session: throughput, wall time, timings, and resource peaks. |
| `intervals.csv` | Rates calculated from adjacent valid telemetry samples. |
| `sweep-census.csv` | Dispatch and missing-coverage counts by launch path and effective route. |
| `summary.md` | Session comparison and interpretation template. |
| `timelines/*.png` | Time-aligned phase, utilization, memory, and progress plots. |

Keep the source `.ndjson` logs unchanged. A `paused` or `failed` session is not a
completed benchmark; inspect its status before comparing it with successful
runs. Missing GPU counters are **unknown**, not zero.

## Count depth-one GPU feeder dispatches

For a small comparison, collect a local profile and an explicitly chunked
remote profile. Use a fresh checkpoint directory for the local comparison.

```bash
pyrite-dev perf standard -m hopg --quick --workers 0 --checkpoint-dir /tmp/pyrite-local-census
pyrite-dev perf standard -m hopg --quick --workers 2 --remote --chunk-minutes 5 --detach
# After the remote job finishes
pyrite remote performance pull standard
pyrite-dev performance analyze standard
```

Each profiled material invocation, including each remote slice that reaches
the scan, has its own NDJSON session. The final sample carries a
`sweep_dispatch` record when the sweep reports its outcome. It records the
requested feeder selection, effective execution mode, feeder, worker count,
prefetch limit, pending and dispatched case counts, and evidence that
transport started. It also records a sweep stop predicate, which comes from
the sweep deadline or wall-time budget. Per-case adaptive history stopping
does not set that field. The legacy runtime plan can still describe a route
before it runs. Use the `sweep_*` columns in `sessions.csv` for actual dispatch
coverage, and inspect the fallback or refusal reason there when needed.
Per-case scoring recovery can occur inside the recorded scheduler route.

Use the `all` totals in `sweep-census.csv` and the rows grouped by launch
path, mode, and feeder. For example, if one chunked process-fed sweep ran with
a predicate at depth one, one local CPU sweep ran, and one earlier session
has no dispatch record, the total is 1 depth-one bounded feeder dispatch out
of 2 eligible dispatches, with 1 of 3 sessions missing coverage.

- `eligible_dispatches` counts sessions with observed transport, a known
  route and predicate, and at least one submitted or in-process case.
- `gpu_feeder_dispatches` is the subset that used CPU transport workers to
  feed GPU scoring. `bounded_feeder_dispatches` counts that subset with a
  sweep stop predicate, and `depth_one_bounded_feeder_dispatches` requires
  a prefetch limit of one.
- `no_transport_sessions` counts observed empty, cached, stopped-before-start,
  or refused dispatches with zero submitted cases. A selected route can
  appear on a stopped record.
- Report missing coverage as `unknown_sessions / observed_sessions`.
  A legacy session, an interrupted session without retained dispatch
  telemetry, or a submission with unconfirmed transport start stays unknown.
  The analyzer counts a sampling session once even if several samples carry
  the dispatch record.

These fractions describe the selected profile logs. Unprofiled runs and
allocations that never reached the performance logger are outside that
population.

## Make comparisons reproducible

Use the same profile, material, beam, grids, electron counts, seeds, software
commit, host/GPU allocation, and warm-up treatment. Check that
`parameter_sha256` matches. Record the actual worker and chunk settings; a
resource policy may admit fewer workers or smaller chunks than requested.
Change **one execution setting at a time**, then compare median and spread
across repetitions.

Distinguish complete-session rates from steady-state rates: transport startup,
JIT compilation, memory allocation, and pipeline fill can dominate short
runs. For GPU pipelines, allow at least one batch of completed work per
worker before evaluating steady state when the run is long enough.

The principal measurements are:

| Measurement | Interpretation |
| --- | --- |
| `done_cost / elapsed_seconds` | Primary compute-weighted throughput; higher is better for comparable workloads. |
| `completed_new_cases / elapsed_seconds` | Case throughput; meaningful only if case costs are comparable. |
| `transport_seconds_total`, `spectrum_seconds_total` | Which calculation phase dominates. |
| `driver_wait_seconds_total`, `gpu_feed_wait_fraction` | Time the spectrum driver waits for prefetched transport work. |
| `checkpoint_seconds_total` | Time spent writing results. |
| Worker RSS, available RAM, swap | Whether more CPU workers are safe. |
| VRAM, allocator pool peaks, `gpu_oom_retry_count` | GPU memory headroom and retry pressure. |

For pipeline runs, an additional check is
`(transport_seconds_total / timed_case_count) / effective_workers` versus
`spectrum_seconds_total / timed_case_count`: if transport supply is slower,
the GPU can run out of work. The feed-wait counter does **not** capture host
launch, transfer, or synchronization delays *inside* spectrum processing.

## Diagnose the bottleneck

| Observed evidence | Likely limitation | Controlled test |
| --- | --- | --- |
| `gpu_feed_wait_fraction` near or above 0.25, repeated `transport_wait` | CPU transport cannot feed the GPU | Increase workers if RAM and swap permit. |
| Worker cap reached, measured RSS well below the admission budget | Conservative worker admission | Test adjacent worker counts or a measured per-worker memory estimate. |
| Spectrum dominates; GPU stays busy | GPU spectrum compute | Tune line/bremsstrahlung chunks or inspect kernels. |
| Spectrum dominates; GPU appears idle but feed-wait is low | Launch, synchronization, transfer, or short GPU bursts | Capture an Nsight timeline before changing algorithms. |
| Checkpoint time, disk writes, and iowait rise together | Storage | Compare storage or output settings. |
| RAM runs low, swap grows, or GPU OOM retries appear | Memory pressure | Reduce workers/chunks or concurrency. |
| Both CPU and GPU appear idle while unfinished work remains | Scheduling or control flow | Inspect phases, in-flight cases, and job logs. |

These are hypotheses, not diagnoses from utilization alone. Sampled GPU
utilization can miss brief kernels, and `gpu_feed_wait_fraction` describes
only transport-to-spectrum waiting. Inspect a timeline before interpreting a
low-utilization interval as a stall.

A useful tuning order is **workers → spectrum chunks → material
concurrency**. Start with one material process per GPU. For each candidate,
require repeatable throughput improvement without swap, OOM retries, or
unbounded memory growth. More concurrent processes also duplicate GPU
contexts and allocator pools; they are not automatically faster.

## Profile a suspicious phase

Use Nsight Systems when telemetry suggests launch gaps or GPU-side
bottlenecks. Collect one uncached, single-material, single-process remote run
with a monolithic allocation:

```bash
pyrite-dev perf mos2_heavy -m mos2 --remote --nsys --detach
# After completion:
pyrite remote performance pull mos2_heavy
```

Pulled artifacts include `<material>.nsys-rep`, `<material>.sqlite`, and
`<material>.nsys-stats.txt`. Inspect CUDA kernels and the `pyrite.transport.*`
and `pyrite.spectrum_case:*` NVTX ranges. A host-side launch range is not the
same as GPU kernel execution time. Nsight adds overhead, so do **not** use its
wall time for throughput comparisons.

For Python-level CPU attribution, run a separate serial pass:

```bash
pyrite-dev perf mos2_heavy -m mos2 --remote --cpu-only --detach
pyrite remote performance pull mos2_heavy
```

This produces `<material>.cpu.prof` and `<material>.cpu.txt`. The `--cpu`
option also exists to run the primary profiling pass followed by a CPU pass.
Both options require remote execution; `--cpu-only` cannot be combined with
`--nsys` or GPU chunk pins.

To see where a run spends wall time across the coordinator and every pool
worker, sample the whole uncached run with py-spy:

```bash
pyrite-dev perf mos2_heavy -m mos2 --remote --py-spy --detach
# After completion:
pyrite remote performance pull mos2_heavy
```

This produces `<material>.py-spy.json`; open it in
[speedscope](https://www.speedscope.app/). Without `--remote` (light profiles
only) it is written next to the local performance log. `--py-spy` excludes
`--nsys` and `--cpu-only`. Sampling runs at 10 Hz without pausing the target,
so phases shorter than a few seconds are poorly resolved, and the uncached
capture includes work a cached production run would skip.

Python 3.15's built-in sampler (`python -m profiling.sampling`, "Tachyon") is
not a substitute. Its `--subprocesses` option starts a separate `attach`
profiler for each child; that profiler is not the child's ancestor, so
`kernel.yama.ptrace_scope=1` on the workstation and lab nodes refuses it and
pool workers are silently missing from the output. Tachyon only covers a
serial `--workers 0` run, and Python 3.15 is not yet a supported PyRITE
interpreter. Neither sampler shows CUDA/ROCm device time; use Nsight for that.

### Time GPU scoring phases on a frozen workload

BremsLib continuum scoring carries opt-in `brems.*` NVTX ranges
(`pyrite._gpu_phases`, #1623). They are off by default and cost one shared
no-op object per range. `PYRITE_GPU_PHASES=1` turns them on for a process;
the `--nsys` routes above already set `PYRITE_MC_NSYS=1`, which does the same.

| Range | Brackets |
| --- | --- |
| `brems.table_prep` | Staging each element's BremsLib table for one scoring call. |
| `brems.fused_score` | One fused FP64 scoring call (all elements and row tiles); `auto` on CUDA and ROCm evaluates shallow escape depths in FP32. |
| `brems.element_prep` | Per-element photon-node scale. |
| `brems.row_tile` | One row tile: segment state, kernel and partial reduction. |
| `brems.row_tile.angular_gather` | Incident/angle brackets and DDCS row gather of the tile (kernel `gather_share_pair` on the shell-pair route). |
| `brems.fused_kernel` | Launch of `fp64_spectrum`, `fp64_band` or `fp64_share_pair`; in `auto`, `spectrum` or `band` replace the first two. |
| `brems.p0.depth_admission` | GPU FP32 escape admission of one row tile. |
| `brems.partial_reduce` | Ordered reduction of split partial sums (`ordered_partials`). |
| `brems.ordered_accumulate` | Fixed-order per-primary accumulation of band rows. |
| `brems.angular_gather_kernel` | Experimental fused angular gather (`pyrite_bremslib_angular_gather`). |

`ordered_bincount.device_sum` and `ordered_bincount.host_sum` mark the shared
ordered reducer. A comparison harness prefixes every range with its arm via
`phase_arm("ref")` or `phase_arm("cand", "p0_depth_inv")`, giving names such as
`cand.p0_depth_inv/brems.fused_kernel`; `RANGE_NAME` is the grammar. For device time
without Nsight, wrap a warmed score in `phase_timing()`, run the harness's
usual end-of-score synchronization, then call `recorder.resolve()`: each range
reports GPU ms from an event pair on the launching stream and CPU submission
ms separately. Ranges are inclusive and nested, so compare one phase across
arms and never add phases together; `PhaseRecorder.summary` gives per-phase
totals and the only non-overlapping total, `top_level`.

For a kernel capture, `capture_window(score, reps=N, kernels=("band",))`
(the CUDA default kernel; use `"fp64_band"` on ROCm or with
`PYRITE_BREM_FP64_FUSED=fp64`) runs warmups first, then brackets exactly `N` synchronized calls with
`cudaProfilerStart`/`cudaProfilerStop` on CUDA or ROCTx markers on ROCm. It
raises unless the scorer reached the named launch inside the window. On CUDA, pair it with
`nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop`.
`checks/gpu_phases_1623.py` drives all three on the frozen W control.
Instrumented timings diagnose phases; production speedups still come from
uninstrumented paired runs.

## Find the allocations behind a CPU test peak

From a Linux x86-64 checkout, choose **one test node**. This small coherent
grid example uses synthetic inputs and needs no table downloads.

<!-- verify: skip (Pixi task and Memray CLI, exercised by the native allocation smoke test) -->
```bash
mkdir -p scratch
pixi run --locked -e memray memray-test --memray-output scratch/grid.bin \
  tests/energy-grid/test_coherent_windowed_line_grid.py::test_default_coherent_step_resolves_a_straight_track_half_maximum
pixi run --locked -e memray memray flamegraph -o scratch/grid.html scratch/grid.bin
pixi run --locked -e memray memray stats scratch/grid.bin
```

Open `scratch/grid.html` to inspect the Python and native stacks that held
memory at the allocation peak. Generate the report on the **capture host**
while its libraries are still available for symbol resolution. Use fresh
output names on each run. A test skipped before its call produces no trace.

`memray-test` disables xdist, selects the CPU backend and limits the common
BLAS and OpenMP pools to one thread. Recording starts after fixture setup
and ends before teardown. It covers allocations in the test process only.
Already resident arrays, other workers and GPU device memory sit outside
this measurement. Compare process RSS separately. Measure throughput without
the profiler and keep inputs, thread limits and JIT cache state fixed.

For the [multi-GiB windowed-grid case](../repo-design/compute/slow-test-audit.md#other-memory-candidates),
use a pinned remote CPU allocation with a memory limit and the reference
tables installed. Select the same file with
`::test_windowed_auto_matches_a_fine_explicit_grid_on_identical_trajectories`.
Naming the node enables that slow test. Prime the JIT cache with the same
node before capturing a warm run.

## Locate Python work, native calls and copies

Use Scalene when a CPU phase is slow and you need to distinguish Python
work from calls into compiled code. This Linux x86-64 example evaluates
200 synthetic lines on a 3 eV grid. It needs no material tables.

<!-- verify: skip (optional Scalene task and viewer, exercised in the scalene environment) -->
```bash
mkdir -p scratch
pixi run --locked -e scalene scalene-test --scalene-output scratch/bins.json \
  'tests/montecarlo/spectrum/test_sinc_bin_integration.py::test_far_envelope_yield_error_stays_inside_its_bound[16.0-3.0]'
pixi run --locked -e scalene scalene view --cli --reduced scratch/bins.json
```

Use a fresh filename and one complete test node, including its parameters.
The task disables xdist, selects the CPU backend and limits BLAS, OpenMP and
Numba to one thread. It samples the test call between fixture setup and
teardown. A failed, skipped or too-short test leaves no report. If there
are no samples, choose a test that spends longer in PyRITE.

Read the Python, native and system columns together. Native time at a line
such as a NumPy call can include work done inside that library. The copy
column estimates traffic attributed to a source line over the sampled
interval. A zero can mean that no copy was sampled. The task disables
stack collection because the pinned Scalene 2.4 Linux build missed known
array copies with stacks enabled.

Use [Memray](#find-the-allocations-behind-a-cpu-test-peak) for allocations
live at the peak, process RSS for resident memory and a device trace for
GPU timing. Reports include local paths and source lines. Review them
before sharing.

Allow extra memory for profiling. In [four paired runs of the remote
grid case](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2203),
median peak process RSS rose from 443 MiB to 3.09 GiB with Scalene.
Check the overhead on your workload before scaling up. Prime the same
test first and compare repeated runs with identical inputs and thread
limits. Use plain run times for performance claims.

## Understand memory recovery

When a profile slows down after an OOM or changes its effective chunks,
inspect `gpu_oom_retry_count`, `recovery_events`, `recovery_path`,
`backend_fallback_reason` and the resolved runtime plan. A resource
admission rejection is not necessarily an allocator OOM. The
[memory and scheduling contract](../computation/memory-and-scheduling.md#interpreting-recovery-in-performance-logs)
explains when retries, host-resident replay or CPU scoring may occur and how
these routes affect reproducibility.

## Capture a warmed GPU kernel window

Whole-run `--nsys` traces include imports, table loading, transport and
compilation. To attribute device time to one kernel, run a frozen benchmark
that brackets its warmed repetitions with `cudaProfilerStart/Stop` under
`pyrite-dev performance capture`. It runs the workload once per requested
tool, keeps the native reports and writes a normalized `report.json`
(schema `pyrite.gpu-capture.v1`):

```bash
pyrite-dev performance doctor --probe          # tools, versions, counter permission
pyrite-dev performance capture brems_w1mev_band --ncu --kernel '^band$' \
    --launch-count 10 --telemetry --env PYRITE_GPU_PHASES=1 --env PYRITE_FP64=1 -R \
    -- checks/gpu_phases_1623.py capture band tungsten 1000 1e7 brems_w1mev_band.capture.json
# After the job finishes:
pyrite remote performance pull brems_w1mev_band
pyrite-dev performance report pyrite-output/performance/brems_w1mev_band/<job>/brems_w1mev_band.gpu-report.json
pyrite-dev performance compare BASE_REPORT CANDIDATE_REPORT
```

The workload follows `--` as `-m MODULE ARGS` or `SCRIPT.py ARGS`.
`python -m pyrite.perf.gpu_capture.probe` is a built-in smoke workload. The
default `--capture-range cudaProfilerApi` records only the profiler window;
`nvtx` starts at `--nvtx-capture RANGE`, and `none` records the whole
process. The normalized Nsight report sums copy count, bytes and duration by
direction. Its `device_activity_windows` records the span from the first to last
traced kernel, copy or memset on each device. It counts overlapping operations
once and reports gaps within that span. The gaps describe the captured
workload, which may share the device with other processes.
`--kernel REGEX` filters ncu launches and is a requirement: the
command exits 1 unless a matching kernel ran inside the capture in each pass.
`--launch-skip`/`--launch-count` bound ncu replay. `--env KEY=VALUE` passes
an instrumentation switch to the workload.

A local capture writes to `pyrite-output/performance/NAME/gpu-capture/<time>/`:
`nsys/capture.nsys-rep` with its SQLite export and `kernels.csv`/`nvtx.csv`
(per-range host time and GPU-busy time of kernels launched inside it),
`ncu/capture.ncu-rep` with its raw CSV, `manifest.json` (every command, tool
version, environment override and exit status) and `report.json`. A remote
capture bundles the same directory as `NAME.gpu-capture.tar.gz` with
`SHA256SUMS`, next to `NAME.gpu-report.json`.

Each pass runs the Python workload from `workload/<pass>/` inside the capture
directory. Relative output paths land there, so `nsys` and `ncu` can write the
same filename and both copies are included in the remote bundle and its
checksums. Start the capture from the usual directory for your script or
module. Use absolute paths for input files you would otherwise open relative
to that directory.

ncu metrics are queried for the device first (`ncu --query-metrics`). A
metric the device lacks, a refused counter permission (`ERR_NVGPUCTRPERM`) or
a value the run did not produce is `null` with a reason in the report, never
0. `--line-info` compiles every NVRTC kernel of the workload with
`--generate-line-info` into a capture-local CuPy cache, so production kernel
cache entries never carry it; `--sass` adds cubin, SASS and line-annotated
SASS dumps. A workload can add facts by writing JSON with `phases`,
`dispatch` or `qualification` keys to `$PYRITE_GPU_CAPTURE_RECORD`.

Nsight replay and tracing perturb clocks and caches: use capture times to
attribute cost, and uninstrumented paired runs for speedups.

### Capture on ROCm

On an AMD worker, `pyrite-dev performance doctor --vendor amd --probe`
checks ROCm tools, the HIP runtime, ROCTx availability and counter access on
one small dispatch. The SDK ROCTx library supplies real ranges even if the legacy
CuPy `roctx` or `roctracer` shim is present. Marker availability and
counter permissions are separate capabilities. The counter pass needs the
profiler to access the selected dispatches on the allocated GPU.

```bash
pyrite-dev performance capture brems_amd --vendor amd --rocprof-compute \
    --kernel '^fp64_band$' --launch-count 7 --metric SQ_WAVES \
    --env PYRITE_FP64=1 --remote=QLMC_AMD_TARGET \
    -- checks/gpu_phases_1623.py capture band tungsten 1000 1e7 brems_amd.capture.json
```

Use your configured AMD target in place of `QLMC_AMD_TARGET`. The report
verifies kernel dispatches inside the warmed `capture.window` ROCTx range.
The bundle retains the full native HIP API, dispatch and marker traces.
`--rocprof-compute` replays the selected warm iterations in a separate pass
and verifies the kernel and dispatch IDs against the timeline. This requires a
deterministic single-process workload and ROCm Compute Profiler's counter CSV
output (plain or gzip-compressed). The counter driver disables the profiler's
standalone roofline benchmark. The bundle retains the metric catalog and raw counter
output. Missing counter values carry reasons under
`amd.rocprof-compute.*`. Use `--telemetry` to sample through AMD SMI on a
single visible GPU. All timings from these passes are instrumented.

## Record the conclusion

In `summary.md`, record the profile and commit, fixed scientific inputs,
resource allocation, repetitions, median/spread of throughput, phase timing,
peak memory, suspected bottleneck, and the **single next experiment**. Keep
the raw logs so a claimed improvement can be reproduced. Do not infer a
cross-engine speed ranking without separately validating numerical agreement.
