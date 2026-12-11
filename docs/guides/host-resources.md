# Use more CPU cores or cap memory for one run (experimental)

A single `pyrite.simulate` call transports its electrons in one process. On a
CPU-only machine that process uses about one core during transport; only some
spectral-scoring kernels run on several threads. `HostResources` lets you
spread one run's transport across worker processes, cap the scoring threads,
and bound host memory, all from the Python API.

## Use several CPU cores

Pass `resources=HostResources(cpu_workers=...)` and select the per-electron
transport core:

<!-- verify: skip (illustrative; runs a full simulation) -->
```python
from pyrite import simulate
from pyrite.config import FixedSampling, KernelTuning, Numerics
from pyrite.execution import HostResources

numerics = Numerics(
    sampling=FixedSampling(cxr_histories=2**17, brem_histories=512),
    seed=101,
    execution=KernelTuning(transport_core="per-electron"),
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

The run's histories are split into contiguous electron ranges ("history
shards"), about four per worker. Each range is transported in its own worker
process on the CPU backend, then this process joins the ranges in electron
order and scores the spectra. A `progress=` callback still receives transport
events, one per finished shard.

**Why the per-electron core is required.** The automatic CPU core (lockstep)
draws random numbers across electrons together, so it cannot be split.
Per-electron draws each electron's random numbers from its own counter, so any
split joins to the same numbers. The sharded run therefore equals a
single-process per-electron run bit for bit on the CPU backend. Per-electron
and lockstep are different Monte Carlo realizations of the same physics: their
spectra agree statistically, not bitwise. PyRITE never switches core for you.
On a GPU host the joined spectra are scored on the CPU.

Choose `cpu_workers` at most one less than your physical cores; this process
needs a core to collect shards. More workers than cores, or fewer histories
than a few hundred per worker, slows the run down.

## Score shards in parallel

For a fixed-count, incoherent scalar spectrum, set `shard_electrons` to a
positive number of electron histories per shard.

```python
resources = HostResources(cpu_workers=4, shard_electrons=8192)
```

Use the same explicit per-electron core as above. With an explicit line grid
and fixed reflections, each worker transports and scores a range in one task.
The progress callback counts a fused range when scoring finishes. With an
automatic grid or reflection selection, workers first save rows in
the system temporary directory. The parent freezes the grid and selections
before scoring starts, reusing the rows if the bandwidth expands.

Each scoring worker and the parent use one native thread in this mode. Size
`worker_memory` for a complete shard and its spectrum workspace. To reduce a
shard's memory footprint, choose a smaller `shard_electrons` explicitly.
Temporary disk usage for an automatic plan scales with the transported rows.

The result records the existing `shard-sum` realization and shard size in its
case identity. The worker count is a scheduling choice. For bitwise comparison,
use streamed scoring with the same block size and one native thread. See the
[shard-sum numerical contract](../repo-design/compute/history-shards.md#shard-summed-scoring)
for the tolerance against joined spectra, including Fourier bin means. Coherent
spectra use joined scoring with `shard_electrons` omitted.

## Cap scoring threads

`HostResources(threads=4)` caps Numba's parallel kernels, BLAS/OpenMP pools
and the BremsLib accumulator for the duration of the call, then restores the
previous settings. Numba's own default is every CPU. Joined transport workers
run one thread each. `threads` works with `cpu_workers=1`, so you can use it
on any run, including the lockstep core.

## Bound host memory

```python
from pyrite.execution import HostResources

resources = HostResources(cpu_workers=6, memory_limit="16GiB", worker_memory="1.5GiB")
```

Sizes are integer bytes, strings such as `"16GiB"`, or Pint quantities.

- `memory_limit` is the total host memory the run may admit. While workers
  run, this process is held to `memory_limit - cpu_workers * worker_memory`;
  after a joined run finishes transport, it gets all of it for scoring.
- `worker_memory` is the budget per worker (default 1536 MiB,
  `PYRITE_MC_PIPELINE_WORKER_MEM_MB`).
- If the limit, or the machine's available memory, cannot hold the requested
  workers, the count is reduced and a `RuntimeWarning` says why.
- A `memory_limit` at or below what this process already uses raises
  `ValueError` before any transport.

### How joined transport shards fit `worker_memory`

Shard size follows `worker_memory`, not only the history count. The first
shard is a small probe (64 electrons, or one default shard if smaller), run
alone on one worker. It measures how much memory the worker holds before any
shard rows, and how many bytes of rows each electron retains. Every later
shard is cut so that about three times its rows, plus that baseline, fit
`worker_memory`, keeping a tenth of the free budget in reserve (at most
2 GiB). The factor of
three covers growing row buffers and the copy made when a shard returns. Each
finished shard updates the estimate, and later shards only get smaller. With
no rows to retain, shards keep the default size of about four per worker.

Shards stay contiguous, so smaller shards join to the same result bit for bit.
`Result.provenance["host_execution"]` records the resolved `shard_electrons`
(the smallest fitted size), `probe_electrons` and the shard count.

If the probe cannot run within `worker_memory`, the run raises `ValueError`
naming `worker_memory` before any other shard starts. The same error is raised
later if a finished shard's measured baseline leaves no room for even one
electron's rows. Raise `worker_memory`; more or
fewer workers do not help. The estimate assumes the probe is typical: a much
denser later stretch of the population can still exceed the budget, and then
the worker raises `HostMemoryResourceError` with nothing truncated.

With joined scoring, this process holds every shard's rows, so its memory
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

- a transport core other than `"per-electron"`;
- adaptive sampling, secondary cascades, GDF beams, detector-cone splitting,
  channeling, transition radiation and photon transport (the
  [history-shard](../repo-design/compute/history-shards.md) limits);
- streamed scoring (`stream_block_electrons`, `stream_memory_mib`);
- a `PlanarDetector`;
- any `resources=` together with `executor=`: an executor sizes its own
  workers.

The requested and resolved host settings are recorded in `Result.provenance["host_execution"]`.
For several cases at once, use `run_sweep` (its pool sizes itself); for a
cluster, use the [Dask or SLURM executors](running-on-a-cluster.md).
