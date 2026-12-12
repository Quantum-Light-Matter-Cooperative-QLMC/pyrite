# History shards

Experimental (#1387, #1395). Transport shards run on CPU; the join scores on CPU, or
on one GPU with `ShardPolicy(scoring="gpu")`. With `ShardPolicy(reduction="shard-sum")`
every shard also scores its own spectra (see [Shard-summed scoring](#shard-summed-scoring)).
History shards split one fixed-count case's electron histories into ranges
that run on separate workers. Only the joined reduction reproduces a single
run over `[0, N)` bit for bit on the same backend.

## Local GPU execution

The experimental [HistoryGPUExecutor](../../reference/python-api/execution.md#experimental-history-sharded-execution)
uses CPU threads for per-electron transport. It admits one scalar case at a
time, checks a sweep deadline before starting the next case, and publishes
only after the admitted case finishes. The ordinary multi-case GPU feeder
and its automatic selection are unchanged.

Expose exactly one GPU and reserve a CPU for the coordinator in addition
to the transport workers (two by default). Set the following before Python
starts, choosing `rocm` for AMD or `cuda` for NVIDIA.

```bash
export PYRITE_MC_BACKEND=cuda PYRITE_MATH=reproducible
export NUMBA_THREADING_LAYER=threadsafe NUMBA_NUM_THREADS=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Use fixed counts, the production transport models supported by the thread
table pins, and the default or per-electron environment core. Leave
`KernelTuning.transport_core` at `"auto"` for `simulate`. Joined mode uses
the full population for grid and reflection choices. Both block modes
require fixed energy bins and reflections or CXR off. Turning CXR off
keeps bremsstrahlung and atomic fluorescence. The lightest scoring cases
are useful for measuring how much wall time still goes to transport.

The coordinator holds at most `workers + 1` consecutive ranges in flight,
subject to the host reservation budget. Each producer owns a complete
electron block. The coordinator stages its rows on the GPU once for the
spectral components and drains all device streams before returning the
slot. Ordered mode waits for the next range. With `eager=True` any ready
range in that window can score immediately. Only its partial spectrum and
accounting wait for earlier ranges. Both modes sum in electron order and
share the same shard-sum identity at the same block size.

Both block modes reuse CPU threads across cases in one executor call.
The pool opens on first admission, idles between cases and joins before
the call returns. Each case has its own pinned tables, memory ledger and
scorer. Callbacks run under the exclusive device lease, so avoid starting
another run or changing the backend environment from a callback.
Transport overlaps scoring. GPU work for successive blocks is serialized
to protect the source buffers until the last device reader finishes.

Use separate sweep checkpoints for joined runs and for each block size.
To resume inside an interrupted block-mode case, set
`PYRITE_STREAM_CHECKPOINT_DIR` to a trusted local directory. Only the
contiguous prefix of drained and reduced blocks is saved. A restart
recomputes later ranges, including any that scored ahead of a gap.
Leave block restart disabled for timing. The `ranges` route of
`checks/gpu_feeding_probe.sbatch` measures CXR-off and CXR-on cases
separately at 1,024 and 40,000 histories, with separate latency and
deadline trials against resident GPU transport and scoring.

## How it works

- **Shard.** `runner/history_shards.py::transport_history_shard(case, start,
  stop)` transports electrons `[start, stop)` through the electron-block
  driver (`runner/block_transport.py`). An `ElectronShard` passed as
  `block_electrons` runs only that range, in blocks of its own size, and hands
  the block consumer its unfinalized join: global electron indices, the
  range's additive counts, and no population-wide fields.
- **Publish.** `execution/shards.py::HistoryShardStore` writes the raw rows to
  shared disk under a key derived from the case content key, the range and the
  transport core. Publication is first-writer-wins (exclusive hard link plus a
  digest receipt), like the case inbox in
  [distributed artifacts](../../reference/distributed-artifacts.md).
- **Join.** `run_case_from_shards(case, shards)` passes a `ShardJoin` as
  `block_electrons`: the shards concatenate in electron order, counts add, the
  two population-wide host steps run once, and the case continues as the
  fixed-count run (line grid, spectra, outputs).
- **Schedule.** `execution/dask_shards.py::ShardedDaskExecutor` is a
  `DaskExecutor` with a `ShardPolicy(shard_electrons=...)`. Each case becomes
  one task per unpublished shard plus a join task submitted after all its
  shards finish. The configured `max_in_flight` bounds outstanding shard and
  join futures together. Identical cases share one shard set and join, while
  each requested case receives its own callback. The join publishes the case
  artifact, then deletes consumed shards unless `keep_shards=True`.

## Local lockstep execution

[HostResources](../../guides/host-resources.md) uses a separate in-process
path for lockstep. One coordinator prepares a pass, including the common
energy range, sampled beam, tables and per-electron stream keys. The CPU
pool runs the compiled kernel on independent 256-electron blocks. Each
worker gets private mutable entry state, a generator and fixed row buffers.
The coordinator appends compact row prefixes in block order, then finishes
bunch timing and hard-photon vectors once. A failed block cancels pending
work and joins the pool before the error escapes.

The raw history-shard helpers also accept lockstep ranges aligned to those
blocks, including a short tail at the end of the population. Within a
block, rows remain in step-major order. A larger shard groups several whole
blocks. See [Random streams](../../computation/random-streams.md) for the
seed convention. Dask's `ShardPolicy` still uses per-electron transport.

## Exactness

For per-electron transport, three properties make the join equal the single run.

1. Every random input is addressed by `(seed, electron, draw)`
   (`stream_keys(..., start=)` and the per-electron counter streams), so a
   shard draws exactly its slice of the full run. No new stream or seeding
   scheme exists.
2. The per-electron core emits rows electron-major, so shards concatenated in
   order reproduce the single call's row order; every shard uses the
   population's table energy range.
3. The two population-wide steps are redone once at the join: bunch timing
   (the centroid is a property of the realized population; each raw offset is
   counter-addressed) and hard-photon direction completion (one sequential
   generator over the joined rows). Shards skip their own completion.

`tests/montecarlo/runner/test_history_shards.py` pins segment rows and
spectra against `run_case` for 1, 3 and 4 shards with N = 13, through a pickle
round trip and in reverse run order. `tests/execution/test_dask_history_shards.py`
repeats the comparison through real Dask process workers and checks resume.
Cache hit/miss telemetry can differ between processes; it is excluded from
the comparison, while numerical diagnostics and spectra remain exact.

## Numerical identity and stored work

Before keys or resume are evaluated, the executor binds an immutable
`transport_realization` record to each case:

```json
{"schema": "pyrite.transport-realization.v1", "core": "per-electron"}
```

This admitted realization uses CPU per-electron transport and CPU spectrum
scoring, including when a GPU is available in the coordinating process.

`ShardPolicy(scoring="gpu")` binds the device-scored variant instead:

```json
{"schema": "pyrite.transport-realization.v1", "core": "per-electron", "scoring": "gpu"}
```

- **Transport** is unchanged: CPU per-electron shards. They run on any worker,
  including a CPU-only one.
- **Spectrum stages** use the Dask resource `GPU=1`. With the joined
  reduction, one GPU worker scores the whole spectrum. With shard-sum,
  GPU workers run plan, score and merge tasks on the configured device
  backend. Start these workers with `--resources GPU=1` and the site's device
  isolation. A distributed GPU profile selects one accelerator backend
  for the run.
- **No silent CPU fallback.** A GPU out-of-memory error raises instead of
  rescoring on CPU. A CPU-only process refuses the spectrum phase of a
  device-scored case before it starts.
- **Exactness.** A device-scored result equals the unsharded marked run with
  device scoring, bit for bit on the same device. It is a different
  realization from the CPU-scored one, and its distinct key keeps the two from
  sharing artifacts.

The CPU record stays implicit (two keys, the original pickle state), so every
CPU-marked key and stored artifact is unchanged.
Conflicting explicit transport-core requests or environment pins fail early.
An ordinary serial run of the same marked case reproduces the same numerical
realization. Shard size, block size, worker count and scheduler placement do
not participate in its final identity.

The marker is part of the canonical case, so existing independent validators
use `case_content_key` directly. Simulation results retain the prepared case
and its canonical digest. A case without the marker retains its historical
mapping, key and default execution behavior; it cannot reuse a marked artifact
or resume into a marked checkpoint. Dataset identity adds the marker only for
this opt-in mode. Checkpoint manifests also record it when no dataset identity
was supplied, and reject mismatched live records, metadata-only completion,
and checkpoint-to-CAS seeding before adoption. The marker survives component,
low-retention and recompute paths.

Shard plans use `pyrite.dask.shards.v2` and validate their realization against
their staged cases. Old experimental plans and unmarked prototype outputs are
not adopted automatically. Existing files are preserved. An unmarked prototype
final cannot be distinguished from an ordinary final by its key alone; keep
known mixed prototype stores separate from ordinary production stores rather
than assuming their provenance can be recovered.

## Shard-summed scoring

Opt-in (#1395): `ShardPolicy(reduction="shard-sum")`. A joined case scores its
whole population in one process, which is almost all of its wall time: in
every case measured for #1387, transport was under 3 % of it. Once the
population-wide choices are frozen, the line, characteristic and continuum
estimators add over electrons, so each shard scores its own rows.
`runner/shard_scoring.py` owns the three steps; the executor runs each as a
Dask task.

For opt-in FP64 CUDA/ROCm execution, see
[mixed CUDA and ROCm history shards](../../reference/cluster-execution.md#mixed-cuda-and-rocm-history-shards).
The `mixed-gpu` realization fixes the vendor assignment by shard index
and has a distinct artifact identity.

| Stage | Task | Reads | Publishes |
|---|---|---|---|
| transport | one per shard | case | raw rows (as above) |
| plan | one per case, after every shard | rows of every shard for a `line_grid_policy` axis (streamed `BlockGridEvidence`); only the shards reaching the selection prefix for an automatic reflection selection | `ShardScoringPlan`: axis, grid record, selected set, digest |
| score | one per shard, after the plan | the shard's rows and the plan | `BlockSpectrumScorer.partial()`: totals, audit sums, diffraction depth weights, fallback rows, coverage records, counts |
| merge | one per case, after every score | the plan and every spectrum payload | the case artifact |

The plan lives under `shard_plan_key(case)`, each spectrum under
`shard_spectrum_key(case, start, stop, plan digest)`. The digest covers the
axis and the selected set, not the grid record, whose speed-cache telemetry
differs between processes. A rerun skips every published stage; the merge
removes rows, spectra and plan unless `keep_shards=True`.

**Default bandwidth extension (#1243, #1395).** If the merged audit refuses
the default measured bandwidth, the merge publishes a successor plan keyed
by the preceding plan's digest. The plan extends the axis from the merged
audit and repeats automatic reflection selection on the retained histories.
Each shard scores on the extended axis. The successor's digest keeps these
spectra separate from those for the original axis. On resume, Dask uses
the latest published plan and dispatches its missing spectra. Successful
completion cleans up plans and spectra from both rounds unless
`keep_shards=True`. An explicit measured bandwidth still raises its refusal.

**Exactness.** Each shard commits one block, and the merge absorbs the
partials in shard order exactly as a block scorer commits blocks. The result
therefore equals live streamed scoring (`run_case_streamed`) with
`block_electrons = shard_electrons`, bit for bit, and is bitwise repeatable for
a fixed shard size whatever order the shards were scored in. Against the joined
reduction (`run_case` or the #1387 join) it carries the streamed contract, only
FP64 summation order changes:

- continuum and characteristic spectra are sums of non-negative per-segment
  terms, so a reordering moves each bin by at most `2 γ(n−1)` of the bin (`n`
  the terms in it, `γ(k) = k u / (1 − k u)`); the merge of `K` shard sums adds
  `(K − 1) u`. Measured on the regression case (hopg 30 keV, N = 13, K = 2–5):
  at most 8 `u` per bin;
- line spectra pass through the windowed far-tail reduction (#1191), whose
  rounding is a fraction of the peak, not of the bin: measured at most
  2e-14 of the peak;
- the tests hold both to the streamed tolerance, `rtol = 1e-11` plus
  `atol = 1e-14` of the peak;
- `line_quadrature="bin-mean"` lines on the uniform runs of their axis take
  the Fourier reduction ([`cxr-line-fourier-reduction`](../../validation/ledger-core-coherent-physics.md#cxr-line-fourier-reduction)).
  It chooses its period, broad split and mode cap per flushed line batch, and
  a shard flushes other batches than the join. The difference is then the
  reduction's own approximation, not summation order. Each flush is within
  that claim's bounds of the exact bin means (host: measured at most 5e-6 of
  the peak), so the two results differ by at most the sum of both errors.
  The tests hold this to `1e-5` of the peak. With the dense evaluator
  (`bin_reduction_override`) the streamed tolerance holds again. Measured:
  - hopg 30 keV regression case: 1e-10 of the peak;
  - #1320 thick-target case (Hoffman2 2859297 vs 2859298, N = 8, K = 1):
    5.4e-8 of the peak, and 29 % of bins outside the streamed tolerance,
    mostly below 100 keV. 99.99995 % of that axis is in Fourier runs. The
    integrated spectrum moves by 1.4e-12, relative.

**Per-case scoring inputs (#2012).** Each shard builds its own scorer, so
without help every shard stages the same immutable inputs again. In-process
shard loops (`run_case_shard_scored`) and the streamed scoring pass therefore
open `pyrite._device_constants.case_constants_scope` for the case. The scope
keeps BremsLib staged tables, the case's resolved BremsLib table set, the
node-window tail kernel spectra and the scorers' table cache (coupling
tables, prepared line data; keyed by plan digest). Only the opening thread
uses it, and it is released when the case loop exits, normally or not.
Experimental scoring lanes (#2013) each keep a private scope for the case,
adopted per block (`adopt_case_constants`). The
values are identical to freshly built ones, so spectra are unchanged bit for
bit. A Dask score task scores one shard and gains nothing from the scope.

The two population-wide transport steps the join redoes are skipped, as
streaming skips them (no shard-summed estimator reads bunch timing or completed
hard-photon directions).

**Identity.** The executor binds
`{"schema": ..., "core": "per-electron", "scoring": "cpu", "reduction": "shard-sum", "shard_electrons": K}`.
The shard size fixes the summation order, so it is part of the identity:
a shard-sum result never shares a key with a joined one or with another shard
size. `run_case` of a marked case runs the same plan, score and merge in
process (bit for bit the Dask result); joined spectrum scoring
(`_spectrum_with_recovery`, the #1387 join) refuses it.

**Supported cases** are those live streaming supports (`streaming_refusal(live=True)`)
with a fixed count and no line roulette (its per-electron line state spans the
population); others are refused before staging.

**Distributed selection.** An automatic selection scores its shell pilots in
order and stops at the first converged shell, so it cannot be precomputed per
shard. Each pilot's yield is a sum over the held prefix shards, so the plan
task scatters those shards to the workers once and, for every pilot, submits
one `_selection_part` subtask per shard (`distributed.worker_client`,
`runner/part_map.py`). CPU plans distribute the lattice-share continuum
yields over the same held shards. The results are summed in shard order,
preserving the in-process plan bit for bit. A device-scored plan keeps
selection in its own process and holds one GPU resource throughout.

**Open (#1395).** The grid pass of a `line_grid_policy` axis still reads every
shard in the plan task.

## What crosses the network

Joined reduction: raw rows, not per-shard spectra. Spectra of disjoint electron blocks add, but
only to floating-point summation order (see
[streamed scoring](streamed-scoring.md)), and several spectrum-phase steps read
the whole population: automatic line grids, reflection selection, coherent
sums. Shipping rows keeps the join exact; the cost is shard size and a serial
spectrum phase at the join.

Only references and indices cross the Dask scheduler. Shards are pickles,
because the transport metadata (tuples, NumPy scalars, aliased arrays) must
round-trip exactly; the join reads one only after its digest matches the
receipt. The trust boundary is the cluster's own, which already exchanges
pickled tasks.

## Resume and retries

Dask `retries` apply per task, so a failed shard reruns alone. A rerun over the
same artifact root delivers published case artifacts without work and never
resubmits a published shard; an interrupted run loses at most the shards in
flight.
If another coordinator finishes the same case and removes its shards during
a read or publication, the worker reuses the completed case artifact.

## Limits

- The distributed `ShardPolicy` requires `transport_core="per-electron"`.
  The executor refuses GPU transport, adaptive electron counts,
  secondary cascades, channeling, transition radiation, photon transport,
  GDF beams, and observation directions.
- The equality is with the per-electron run, not the CPU default (lockstep),
  which is a different realization of the same distribution.
- With the joined reduction the spectrum phase is serial at the join, so the
  speedup is bounded by the transport share of the case wall time. For
  line-dominated cases (the #1320 thick-target case: transport about 3 s,
  spectrum phase hours on CPU and minutes on one GPU), `scoring="gpu"`
  shortens the join, and `reduction="shard-sum"` scores the shards in parallel.
- The join holds every row, as the unsharded run does.

