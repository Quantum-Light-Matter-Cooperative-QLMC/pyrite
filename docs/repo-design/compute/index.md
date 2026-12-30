# Compute implementation and performance

Understand transport and scoring kernels, resource behavior and measured costs.
For execution tasks, use [profiling](../../guides/performance-profile-analysis.md)
or [CUDA tuning](../../guides/batch-chunk-tuning.md); exact runtime settings live
in [configuration reference](../../reference/configuration/index.md).

```{toctree}
:maxdepth: 1
:caption: Kernels and physics integration

transport-jit-kernel-walkthrough
gpu-transport-rawkernel
jit-spectrum-kernel-walkthrough
coherent-streaming-rawkernel
straggled-transport-integration
physics-preparation-adapters
emission-batch-adapters
streamed-scoring
history-shards
extending-physics
photon-aperture
math-mode
```

```{toctree}
:maxdepth: 1
:caption: Performance and resource measurements

startup-latency
slow-test-audit
concurrent-case-audit
independent-gpu-pipelines
thread-fed-gpu-pipeline
heterogeneous-execution
phase-retention
transport-precision-experiment
bremslib-precision-profile
physics-adapter-overhead
cxr-launch-benchmarks
continuum-grid-benchmarks
density-matrix-benchmarks
reflection-selection-benchmarks
cpu-sine-vectorization
cpu-fast-math
gpu-algorithms
```

The {source}`checks/cpu_algorithms/STANDARD.md` audit covers CPU work saved in
adaptive transport, band scoring, crystal tables, photon flights and planar
channeling. The [fast CPU scoring guide](cpu-fast-math.md#final-cpu-spectra)
covers the additional approximations enabled by `math="fast"`. See
{source}`checks/cpu_algorithms/FAST.md` for paired timings and weak-bin errors.

The [GPU audit](gpu-algorithms.md) explains work skipped in both math
modes and how CuPy scores dense final spectra under `math="fast"`.
See {source}`checks/gpu_algorithms/README.md` for paired CUDA and ROCm runs.

Earlier optimization rounds and paired phase-retention measurements remain in
[Design and measurement history](../history.md).
