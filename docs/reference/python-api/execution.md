# Execution and scheduling

Execution profiles and executor interfaces are independent of physical scene identity. Optional scheduler backends have their own runtime dependencies; see [cluster execution](../cluster-execution.md).

`pyrite.execution.Executor`, `ExecutionProfile`, `LocalExecutor`,
`ResourceRequest` and `RetryPolicy` are provisional execution interfaces, outside
the governed supported API inventory in `src/api-surface.toml`. See the
[cluster execution reference](../cluster-execution.md#run-and-inspect-a-profile) for profile fields and
[cluster execution](../cluster-execution.md) for executor usage and limitations.
API support and scientific validation remain separate contracts.

## Governed sweep execution and cache preparation

`run_sweep` is the governed entry point for running and persisting a sweep.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.execution.run_sweep
   pyrite.execution.warm_cache
```

The [native SLURM Python interface](../cluster-execution.md#native-slurm-python-api)
and [retry/cancellation contracts](../cluster-execution.md#retry-cancellation-and-resumption)
cover experimental array orchestration. Worker persistence belongs to
[`pyrite.storage`](storage.md).

`warm_cache()` optionally prepares compiled kernels before a simulation. It uses
the configured backend and cache directories, reports failures per case, and
does not promise coverage of every later specialization.

```python
from pyrite.execution import warm_cache

report = warm_cache("minimal")
for case in report["cases"]:
    print(case["case"], case["status"])
```

## Experimental in-process host resources

`HostResources` sets CPU transport workers, a native thread cap and host-memory
admission limits for one `pyrite.simulate(..., resources=...)` call. It never
enters case identity. See [Use more CPU cores or cap memory for one run](../../guides/host-resources.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.execution.HostResources
```

## Experimental history-sharded execution

Use `HistoryGPUExecutor` for one case at a time with a single GPU. The
default joins CPU transport ranges and scores once. A block size enables
overlap. Eager mode also lets the GPU score ready ranges out of order.
All three modes support `Physics(cxr_source="none")` for characteristic
and continuum spectra alone.

```python
from pyrite.execution.history_gpu import HistoryGPUExecutor

joined = HistoryGPUExecutor()
ordered = HistoryGPUExecutor(block_electrons=5000)
eager = HistoryGPUExecutor(block_electrons=5000, eager=True)
```

Pass one of these to `simulate(..., executor=eager)` or
`run_sweep(..., executor=eager, max_workers=4)`. Pick a block size that
leaves several blocks per case. For example, 5,000 gives eight blocks at
40,000 histories. See [local GPU execution](../../repo-design/compute/history-shards.md#local-gpu-execution)
for the required launch environment, supported cases and restart behavior.

Use `ShardPolicy` and `ShardedDaskExecutor` to split a case into history shards.
`DaskConfig` selects an existing scheduler, a local cluster or workers
provisioned through SLURM. See the [cluster execution reference](../cluster-execution.md)
for configuration and mixed-GPU limitations.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.execution.DaskConfig
   pyrite.execution.dask_shards.ShardedDaskExecutor
   pyrite.execution.history_gpu.HistoryGPUExecutor
   pyrite.execution.shards.ShardPolicy
```
