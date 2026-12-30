# Run and tune simulations

For a larger run, first decide where to execute it and how much memory
you can use. Check the [backend requirements](../computation/execution-and-acceleration.md)
before selecting a device.

```{toctree}
:maxdepth: 1

running-on-a-cluster
Set CPU and memory limits (experimental) <host-resources>
```

## Diagnose a slow or oversized run

Profile a fixed scene before tuning its execution. If the trajectories
do not fit in memory, consider scoring them in blocks. For an accuracy
question, [check sampling convergence](../notebooks/designing/07-sampling-convergence-performance.ipynb)
separately from throughput.

```{toctree}
:maxdepth: 1

performance-profile-analysis
streamed-scoring
batch-chunk-tuning
```
