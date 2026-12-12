# Use more CPU cores or cap memory for one run (experimental)

By default, a CPU-only `pyrite.simulate` call uses about one core for electron
transport. Some spectral-scoring kernels use several threads. With
`HostResources` you can spread transport across CPU workers, cap the scoring
threads and bound host memory for one run.

## Use several CPU cores

Use a fixed history count and pass `resources=HostResources(cpu_workers=...)`.
On a CPU backend, `auto` normally selects lockstep. To request it explicitly,
set `execution=KernelTuning(transport_core="lockstep")` on `Numerics`.

<!-- verify: skip (illustrative; runs a full simulation) -->
```python
from pyrite import simulate
from pyrite.config import FixedSampling, Numerics
from pyrite.execution import HostResources

numerics = Numerics(
    sampling=FixedSampling(cxr_histories=2**17, brem_histories=512),
    seed=101,
)
result = simulate(
    beam,
    target,
    detector,
    numerics=numerics,
    resources=HostResources(cpu_workers=8),
)
print(result.provenance["host_execution"])
```

**Lockstep** uses one random stream per fixed block of 256 electrons. The
coordinator prepares the entire incident beam and shared physics tables once.
Threads transport whole blocks, and the coordinator collects them in order,
reports progress, completes the population-wide calculations and scores once.
A run with at most 256 electrons uses one core for transport. For 2,048
electrons, at most eight blocks can run at once. You can use ordinary CPython.

Changing the worker count preserves the serial result for the same inputs
and transport core. The new block streams change fixed-seed lockstep results
above 256 electrons relative to earlier releases. Check
[the stream convention](../computation/random-streams.md) before comparing
a new spectrum with an older one.

**Per-electron** transport is still available with
`KernelTuning(transport_core="per-electron")`. It can split at any electron
boundary and uses about four history shards per worker. The coordinator
prepares read-only tables for threads. Cases outside that preparation path,
such as mixed elastic transport, use worker processes. This core and lockstep
sample the same physics with different random streams.

Check `result.provenance["host_execution"]` for the route, worker count and
shard size. The route is `"thread"`, `"process"` or `"serial"`. A process
fallback records its `thread_refusal` reason. Errors during transport propagate
without restarting on another core. More workers help most when trajectories
are expensive relative to scoring.

## Cap scoring threads

`HostResources(threads=4)` caps Numba's parallel kernels, BLAS/OpenMP pools
and the BremsLib accumulator for the duration of the call, then restores the
previous settings. Numba's own default is every CPU. Transport workers always
run one thread each. `threads` works with `cpu_workers=1`, so you can use it
on any run, including the lockstep core.

## Bound host memory

```python
from pyrite.execution import HostResources

resources = HostResources(cpu_workers=6, memory_limit="16GiB", worker_memory="1.5GiB")
```

Sizes are integer bytes, strings such as `"16GiB"`, or Pint quantities.

- `memory_limit` covers the entire run. Threads share one limit with the
  coordinator, including tables and retained rows. For worker processes,
  the coordinator gets `memory_limit - cpu_workers * worker_memory` during
  transport and the full limit during scoring.
- `worker_memory` caps each transport worker (default 1536 MB,
  `PYRITE_MC_PIPELINE_WORKER_MEM_MB`).
- If the limit, or the machine's available memory, cannot hold the requested
  workers, the count is reduced and a `RuntimeWarning` says why.
- A `memory_limit` at or below what this process already uses raises
  `ValueError` before any transport.

### Lockstep memory

At the initial 20,000-step budget, a 256-electron block with all standard
midpoint, shell and radiative columns reserves about 659 MiB for material
rows. Grooves also require vacuum rows. Allow room for the emitted rows and
for retries that double the step budget on long trajectories. Increase
`worker_memory` if a block exceeds this limit. A smaller total memory budget
can reduce concurrency. If one block cannot fit, the run raises a host
memory error with required and available sizes. Block boundaries stay fixed.

### How per-electron shards fit `worker_memory`

Shard size follows `worker_memory`, not only the history count. The first
shard is a small probe (64 electrons, or one default shard if smaller), run
alone on one worker. Threads reserve scratch space based on the probe's
peak allocation claims and the measured cost of earlier runs. The coordinator
adds an allowance for rows based on the observed bytes per electron.
If another reservation cannot fit, it waits for an active shard to finish.
For processes the baseline is the worker's resident memory before shard rows.
Every later shard is cut so that about three times its rows, plus its baseline, fit
`worker_memory`, keeping a tenth of the free budget in reserve (at most
2 GiB). The factor of
three covers growing row buffers and the copy made when a shard returns. Each
finished shard updates the estimate, and later shards only get smaller. With
no rows to retain, shards keep the default size of about four per worker.

Shards stay contiguous, so smaller shards join to the same result bit for bit.
`Result.provenance["host_execution"]` records the resolved `shard_electrons`
(the smallest fitted size), `probe_electrons` and the shard count. Thread
runs also record `probe_claimed_bytes`, `peak_reserved_bytes` and
`peak_claimed_bytes` for the shared allocation ledger.

If the probe cannot run within `worker_memory`, the run raises `ValueError`
naming `worker_memory` before any other shard starts. The same error is raised
later if a finished shard's measured baseline leaves no room for even one
electron's rows. Raise `worker_memory`; more or
fewer workers do not help. The estimate assumes the probe is typical: a much
denser later stretch of the population can still exceed the budget, and then
the worker raises `HostMemoryResourceError` with nothing truncated.

This process still joins every shard's rows before scoring, so its memory
grows with the total history count. `worker_memory` bounds the workers only;
size `memory_limit` for the join.

These are admission limits: PyRITE checks them before large host allocations
and when sizing workers, so a run that will not fit fails early instead of
swapping. They are not operating-system limits. For a hard cap, run inside a
cgroup, which PyRITE also reads:

<!-- verify: skip (host-specific cgroup launcher, not a pyrite command) -->
```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 pixi run marimo edit notebook.py
```

## What it supports

`cpu_workers > 1` runs in-process through `pyrite.simulate` with a scalar
`Detector` and a fixed history count. These raise `ValueError` before any
transport:

- a request resolving to CUDA transport (select a CPU core on GPU hosts);
- adaptive sampling, secondary cascades, GDF beams, detector-cone splitting,
  channeling, transition radiation and photon transport (the
  [history-shard](../repo-design/compute/history-shards.md) limits);
- streamed scoring (`stream_block_electrons`, `stream_memory_mib`);
- a `PlanarDetector`;
- any `resources=` together with `executor=`: an executor sizes its own
  workers.

`HostResources` never enters case identity or checkpoint keys. The requested
and resolved settings are recorded in `Result.provenance["host_execution"]`.
For several cases at once, use `run_sweep` (its pool sizes itself); for a
cluster, use the [Dask or SLURM executors](running-on-a-cluster.md).
