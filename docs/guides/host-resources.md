# Use more CPU cores or cap memory for one run (experimental)

By default, a CPU-only `pyrite.simulate` call uses about one core for electron
transport. Some spectral-scoring kernels use several threads. With
`HostResources` you can spread transport across CPU workers, cap the scoring
threads and bound host memory for one run.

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
shards"), about four per worker. The coordinator prepares read-only physics
tables, then CPU threads transport the shards. If the case needs a transport
route that cannot share those tables, PyRITE selects worker processes before
transport starts. The coordinator joins the ranges in electron order and
scores the spectra. A `progress=` callback receives one transport event per
finished shard.

The default ELSEPA, shell and coupled BremsLib models support threaded
transport for finite spots, Twiss beams, energy spread and finite bunches.
The line and bremsstrahlung populations can have different sizes and electron
cutoffs. Compounds and stacks work when every layer has a catalog material.
Grooved targets and mixed elastic transport use processes.

Check `result.provenance["host_execution"]["route"]` for `"thread"`,
`"process"` or `"serial"`. When a case cannot use threads, the same record
includes a `thread_refusal` reason. Errors during transport propagate without
restarting the case on another route.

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

### How shards fit `worker_memory`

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
