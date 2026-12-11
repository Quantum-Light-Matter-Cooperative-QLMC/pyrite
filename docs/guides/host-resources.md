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

- `memory_limit` is the total host memory the run may admit. While workers
  run, this process is held to `memory_limit - cpu_workers * worker_memory`;
  afterwards, during scoring, it gets all of it.
- `worker_memory` is the budget per transport worker (default 1536 MiB,
  `PYRITE_MC_PIPELINE_WORKER_MEM_MB`).
- If the limit, or the machine's available memory, cannot hold the requested
  workers, the count is reduced and a `RuntimeWarning` says why.
- A `memory_limit` at or below what this process already uses raises
  `ValueError` before any transport.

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

`HostResources` never enters case identity or checkpoint keys. The requested
and resolved settings are recorded in `Result.provenance["host_execution"]`.
For several cases at once, use `run_sweep` (its pool sizes itself); for a
cluster, use the [Dask or SLURM executors](running-on-a-cluster.md).
