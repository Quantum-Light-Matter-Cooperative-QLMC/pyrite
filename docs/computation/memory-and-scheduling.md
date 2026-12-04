# Memory, chunking, and scheduling

PyRITE limits memory use by splitting spectrum reductions into chunks, transport into electron batches, and sweeps into independently scheduled cases. Backend and transport-core selection are covered in [execution and acceleration](execution-and-acceleration.md).

These partitions preserve the physical calculation. Floating-point sums can change when terms are grouped differently, especially for coherent fields; see [precision and tolerances](precision-and-tolerances.md).

## Resource policies

A named resource policy sets device budgets, CPU-fallback limits, and retry rules. It resolves from `PYRITE_MC_RESOURCE_POLICY`, and `auto` — the default — picks by device size: `conservative` below 8 GiB of device memory, `balanced` at or above it, and `balanced` when there is no device at all.

```{list-table} Resolved limits per resource policy.
:name: tbl-memory-policies
:header-rows: 1

* - Policy
  - Device fraction
  - Device reserve
  - Host fraction (fallback)
  - Host reserve (fallback)
  - OOM retries
  - Pool release cadence
* - `conservative`
  - 0.50
  - 2 GiB
  - 0.60
  - 4 GiB
  - 3
  - every 4 cases
* - `balanced`
  - 0.70
  - 1 GiB
  - 0.75
  - 2 GiB
  - 3
  - every 8 cases
* - `throughput`
  - 0.85
  - 0
  - 0.85
  - 1 GiB
  - 3
  - every 16 cases
```

The device budget is $\min(\text{fraction} \times \text{total},\ \text{total} - \text{reserve})$, floored at zero. The fraction limits the run's allocation; the reserve leaves memory for the CUDA context and other processes. On small devices, the reserve can be the tighter constraint.

The host columns govern CPU-fallback admission: whether the host has enough memory for a full-case worker when an accelerator path falls back to the CPU. Insufficient memory raises a resource error naming the shortfall. Ordinary worker-pool sizing uses the separate cap in {eq}`eq-memory-workers`.

A policy is distinct from a simulation sweep profile. It governs execution resources only and never appears in a case's physical parameters.

## Host transport step capacity

The default `max_steps` limit is 400,000 steps per electron. Lockstep and
grooved CPU transport preallocate `n_electrons * budget` segment rows, even
when actual trajectories are much shorter, so they start from a budget of
20,000 steps. If a trajectory exceeds it, PyRITE deterministically replays
the transport with a doubled budget, capped at `max_steps`. The other cores
grow their output from emitted rows and start at the limit. Set
`PYRITE_MC_TRANSPORT_INITIAL_MAX_STEPS` to a positive integer no greater than
400,000 to start the runner with a smaller budget. A budget below `max_steps`
is an allocation limit, **not** a physical stopping criterion or a truncation
of trajectories; it may trade memory savings for more work.

The disposable Sphinx/Marimo tutorial exports start at 128 steps to
reduce peak allocations on Read the Docs without changing the history counts.
Ordinary PyRITE simulations retain their existing default.

## Chunking the spectrum reductions

Dense line and continuum scorers reduce segments into photon energy bins. The
runner sizes their adaptive chunks by the estimated transient byte product:

```{math}
:label: eq-memory-chunk

\mathrm{chunk} \;\approx\; \frac{B}{k\, n_{\text{bins}}\, w},
```

Here $B$ is the transient budget in bytes, $k$ is the estimated number of live
arrays (three for CXR, eight for the continuum), and $w$ is the working real
type's item size in bytes. The adaptive request is clamped to $[1, 100\,000]$
before device admission.

On CPU the adaptive transient budget defaults to 4 MB (4,000,000 bytes) for
EEDL and Bethe–Heitler continuum and the coherent CXR pass. In a case that
scores both coherent and incoherent CXR, each pass sizes its own chunk. The
other scorers, photon staging, and the admission reserve use the shared
spectrum budget. On accelerators all three use the shared budget.
The run plan reports one line chunk per case, the coherent pass's when the case
scores one, and its `spectrum_budget_mib` is the shared budget.

An explicit per-case `spec_chunk` or `brem_chunk` takes precedence over the
corresponding `PYRITE_MC_CXR_CHUNK` or `PYRITE_MC_BREM_CHUNK` and then the
adaptive size. Set `PYRITE_MC_CXR_BUDGET_MB` to override both the shared budget
and the CPU transient budget. The chunk estimate uses the total grid width
before photon blocking.

[Issue #1425](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1425)
measured the 4 MB default against 1920 MB on fixed synthetic input (16,000
rows, 1,600 nodes, one CPU thread per process). At four processes, EEDL,
Bethe–Heitler and coherent CXR throughput increased by 15.0×, 14.0× and 5.26×
on one node, and by 6.23×, 5.95× and 2.37× on the other. A smaller chunk can
regroup FP64 sums. Across both nodes and the tested budget range, the relative
difference was at most $5.6\times10^{-15}$ for the continuum and
$1.11\times10^{-13}$ for coherent CXR over bins above $10^{-10}$ of the
reference peak. The EEDL and coherent CXR reduction generations advance.

### Chunking characteristic lines

Characteristic scoring has its own chunk, `KernelTuning.characteristic_chunk`, pinned by `PYRITE_MC_CHARACTERISTIC_CHUNK`, with the same precedence. It is independent of the brem chunk: tuning one never moves the other, and an allocation failure in the characteristic phase halves only the characteristic chunk (#1455).

None of its intermediates spans the line-energy grid. Each segment row of a chunk holds its interpolated shell cross sections and their flux weighting, two $(\text{chunk}, n_{\text{shell}})$ arrays, plus a few per-row vectors. Lines are scored in groups of at most $2^{22}$ (segment, line) elements, with about eight live arrays per group. On a device the automatic chunk therefore holds

```{math}
w\,\bigl[\mathrm{chunk}\,(2 n_{\text{shell}} + 16) + 8 \cdot 2^{22}\bigr] \le B
```

with $w = 8$ bytes, since the line arrays are binary64. $n_{\text{shell}}$ is the largest subshell count of any emitting element. The chunk is capped at $2^{20}$ segments and then admitted against the device budget. With the grid-sized formula above, a fine sinc-oversampled line grid made the characteristic chunk a few hundred segments, and launch overhead dominated GPU idle time on high-tilt cases. The CPU keeps that grid-sized default.

The line grouping (`_LINE_BATCH_ELEMENTS`) is an internal memory bound and not a tuning control. On CuPy (float32 and, since #1620, float64 builds) a fused route replaces the per-group launches with one kernel per chunk. Each thread interpolates its row's shells and loops over the lines, and a block tree reduction writes per-block partial sums. It allocates no (segment, line) arrays. It is the default for chunks of at least 65,536 rows; smaller chunks keep the grouped chain. The gate comes from qlmc job 15970 (RTX 5080, about 2M segments, warm wall time grouped to fused). At the automatic $2^{20}$-row chunk, tungsten with 95 lines went from 0.238 s to 0.055 s, silicon with 11 lines from 0.030 s to 0.0054 s, and a carbon slab with 2 lines from 0.0017 s to 0.0011 s; kernels per call fell from 33-610 to 10-12. At a 997-row chunk the fused kernel was slower for tungsten (0.35 s to 1.28 s). The likely cause, not profiled, is that each launch fills only a few blocks while every thread loops over all lines. `PYRITE_MC_CHARACTERISTIC_KERNEL=fused` forces the kernel at any chunk and `grouped` forces the chain (see [configuration resolution](../repo-design/configuration-resolution.md)). In that job the fused route agreed with the chain within $4.2\times10^{-16}$ relative and reran bitwise identically. FP64 builds took the grouped chain until #1620. On ROCm its FP64 ones-vector segment sum dominated: on a Radeon 8060S (qlmc job 17325, Au and W, 1 MeV, 1 mm, 2.2M segments) the chain took 6.03 s and 5.43 s, and the fused kernel 0.21 s and 0.20 s, agreeing within $3\times10^{-14}$ of the spectrum peak. All of these chunk choices change only the FP64 summation order of the line yields (#1313). Spectra agree to rounding but are not bitwise identical across chunk sizes.

### Blocking the bremsstrahlung photon grid

Segment chunking leaves one cost proportional to the full grid: each pass stages state that does not depend on the segments. For EEDL that is one unit-base panel row per photon node, about 327 binary64 panels per element, plus a REAL device copy on an accelerator. The BremsLib route stages the same rows as its fallback. A 1 keV–3 MeV grid at 10 eV spacing has 299,901 nodes, which is 0.8 GB per element.

The runner therefore scores a broad continuum grid in contiguous photon blocks. Each block's staging, together with one `mu(E)` per absorbing layer and the grid/output vectors, must fit the shared spectrum budget. The dense CPU transient default applies to segment chunking. Photon staging uses the shared default, or the value of `PYRITE_MC_CXR_BUDGET_MB` when supplied. Bethe–Heitler stages no panels. A grid that fits is scored in one block, so its result is unchanged.

Measured host costs (CPU fp64, #819) agree with that split:

| Cost | Measured | Assumed by |
|---|---|---|
| EEDL staging (C, 327 panels) | 2640 B/node | block width: 8 B/panel + 40 B/node |
| Bethe–Heitler staging | 16 B/node | block width: 40 B/node |
| Dense transient, EEDL and Bethe–Heitler | 81 B/(segment·node) | chunk admission: 8 × 8 B = 64 B |
| Dense transient, BremsLib and coupled | 88 B/(segment·node) | chunk admission: 64 B, plus the BremsLib $2^{21}$-cell cap |

On the float64 NumPy backend, BremsLib scoring with every composition element covered (no EEDL fallback rows, no lattice-coherent share) uses a fused Numba reducer instead of the dense path, so neither the BremsLib transient row nor its $2^{21}$-cell cap applies. Its working set is the per-segment angle-interpolated node state, about 0.3 kB per segment per element, staged in blocks of 65,536 segments, plus the photon grid. It sums in a fixed order, so the result does not depend on the chunk, the photon block or the thread count. On a synthetic MoS₂ 5 MeV shard (125,000 rows, 4,721 photon nodes, Raspberry Pi 5 class aarch64 host, one thread) the continuum fell from 197 s to 59 s, and four concurrent single-thread processes took 62 s each instead of 866 s (#1429). Photon blocking still applies, because the EEDL fallback panels are staged as before.

The eight-array chunk estimate is a sizing heuristic. The measured host transient above also includes additional live storage.

Every photon node is scored independently: attenuation, cross sections and dielectric suppression are pointwise in photon energy, and the EEDL cutoff normalization and escape paths depend on segments only. Blocking is therefore exact in the same sense as segment chunking: a per-node segment sum is a BLAS matrix-vector product whose summation order depends on the block width, so blocked and one-pass spectra agree to rounding (#819). The block width is not a user knob. It is reported as the run diagnostic `brem_photon_block` beside `effective_brem_chunk` and does not enter identity. Direct `mc_brem_spectrum` calls score in one pass unless they pass `photon_block`.

One exception applies to splitting the segment rows. The CUDA default of the fused FP64 BremsLib scorer admits FP32 escape evaluation from the deepest row of each row tile, so a different split can change a result within its $10^{-5}$ relative bound, not only by rounding (#1634). `PYRITE_BREM_FP64_FUSED=fp64` avoids this.

### Admission

Before allocation, admission computes how many segments fit from the bin count, item size, and device budget. It returns the smaller of that count and the requested chunk.

If the minimum chunk of 1000 does not fit, admission raises a resource error naming the budget and bin count.

## Out-of-memory handling

Device out-of-memory errors are handled at three levels.

* The CuPy pool is capped at the configured fraction of device memory so allocations beyond that limit raise a catchable error. CUDA transport runs under a higher ceiling, the card less memory used outside the pool and 0.5 GiB, because the resident adaptive join briefly holds the kept blocks and their concatenation; the spectrum phase lowers the cap to the configured fraction again. An explicit `PYRITE_MC_GPU_POOL_FRAC` or resource policy keeps transport at the configured fraction (#1315).
* The coherent-line phase retries with progressively halved chunks, up to the policy's retry count. Later cases in the same run reuse a successful smaller line chunk. The original case and its bremsstrahlung chunk remain unchanged for checkpoint and recompute compatibility. Errors in other phases propagate without changing the line chunk.
* If resident transport segments exceed device memory, transport is replayed with the same seed and the segments downloaded to the host. Counter-addressed streams make the replay exact.

The pool is released every 4, 8, or 16 cases, depending on policy, or when a reserved-pool watermark is crossed. The pool cap and retries handle allocation growth between releases.

### Interpreting recovery in performance logs

Retries reduce eligible chunks without resampling physical histories, as
explained above. Under automatic **engine and backend** selection, exhausted
spectrum retries or device admission rejection can fall back to CPU scoring
when host memory admission succeeds. Explicit accelerator selection cannot
silently switch to CPU. Resident CUDA transport failure has its own same-core
replay using host-resident segments.

For profiling, examine `gpu_oom_retry_count`, `recovery_events`, `recovery_path`,
`backend_fallback_reason` and **effective** rather than requested chunks to
interpret performance logs. A resource admission rejection and an allocator
OOM are different failures. Recovery preserves seeds and scientific settings,
although different reduction grouping and device arithmetic can change
floating-point roundoff. For the measurement workflow see
[analyze performance profiles](../guides/performance-profile-analysis.md#understand-memory-recovery).

## Execution engines

A sweep resolves to one of three topologies.

`serial` : One process, one case at a time. Chosen when there is a single case, when workers are explicitly disabled, when only one worker fits, or whenever the run transports on the device.

`cpu-pool` : A process pool of full-case workers, each running transport and spectrum for its own cases. The CPU topology.

`gpu-pipeline` : A pool of **transport-only** workers feeding a driver process that owns all device state and runs every spectrum kernel. Its premise is that CPU transport can be hidden behind GPU work, so it needs at least two workers to be worth choosing over `serial`.

### Worker processes and driver scripts

Worker pools never fork the driver. Workers that must stay off the device, the `gpu-pipeline` transport workers and `cpu-pool` workers behind a driver that selected an accelerator, are spawned with `PYRITE_MC_BACKEND=cpu` already set. A spawned worker re-imports the driver script before it runs a case, so a script that imports PyRITE at module top level still gets CPU-backend workers that hold no device memory. Keep the code that starts the sweep under `if __name__ == "__main__":`; the imports may stay at top level. A worker started by a pool built outside `run_cases` that has already selected an accelerator when its initializer runs emits a `RuntimeWarning` naming the backend.

### Why device transport forces serial

When transport runs on the device, it shares that device with the spectrum kernels. A CPU transport pool cannot overlap those stages. Keeping execution in the driver also avoids additional CUDA contexts and lets spectrum kernels read resident segments without transferring them between processes.

Device-transport routing applies across the run's cases. Sweeps hold electron count fixed across the grid, so mixed CPU/CUDA transport runs are uncommon.

## Host-memory admission

Both worker pools are bounded by host RAM, not just by core count. The cap is

```{math}
:label: eq-memory-workers

n_{\max} = \frac{\min\bigl(\text{MemAvailable},\ 0.9 \times \text{MemTotal}\bigr)}
                {\text{per-worker budget}} .
```

Inside a batch job or container, the job's cgroup v2 limit binds instead of
the node's RAM: MemTotal is capped at the tightest `memory.max` of the
process's cgroup and its ancestors, and MemAvailable at that limit minus
`memory.current` (less reclaimable `inactive_file` page cache). Only cgroup v2
is read; on a cgroup v1 host the node's figures still apply.

The pools use different per-worker budgets:

* Full-case CPU workers: 6144 MB for transport and spectrum calculations.
* GPU-pipeline transport workers: 1536 MB; the driver owns spectrum and device state.

The pipeline also **prefetches** two cases beyond its worker count, so a worker always has the next case queued. Each in-flight case is a host-resident segment payload the driver holds, so prefetch depth is charged against host RAM exactly like a worker rather than being treated as free.

### Live streaming with an automatic line grid

Live streamed scoring keeps segment memory proportional to the electron block,
but an automatic line grid still needs evidence from every electron. Its grid
pass keeps 16 bytes per line segment, plus three reals per production line under
the `resonance-population` bandwidth. The sinc reduction peaks at about three
times its samples, because it sorts them. At MeV this term dominates: about 122 kB per
electron for h-BN at 5 MeV, 1 mm. Above 2 GiB of evidence, held or projected
over the run, the grid pass spills it to the output cache and reduces it out
of core with the same arithmetic, so host memory stays bounded and disk use
grows instead (about twice the sinc evidence plus the lines); a disk that
cannot hold the projection is refused early in the first block, whose lines
are collected in slices. Full-fiber CXR keeps thousands of lines per segment
(about 130 kB per electron for 0.5 um HOPG at 300 keV), so it reaches that
limit at far fewer histories. Explicit
`energy_bins` or a cached grid avoid both. Measurements are in
[Live streamed scoring](../repo-design/compute/streamed-scoring.md#resolved-line-grids-memory-and-wall-time).

## Reading the runtime plan

Before a sweep starts, the resolved topology and budgets are available as a runtime plan — the engine, the effective worker count, the per-worker memory budget, the prefetch depth, the representative chunk sizes, the backend and its device, any fallback reason, and both the requested and resolved resource policy.

This is the artifact to inspect first when a run is slower or larger than expected, because it distinguishes the three failure modes that look alike from the outside:

* the **backend** fell back to NumPy — check `backend_fallback_reason`;
* the **engine** resolved to `serial` when a pool was expected — usually host RAM admission or an all-CUDA transport run;
* the **chunk** collapsed to its floor — a grid wide enough that the device budget barely admits the minimum.

## Validation

Tests cover chunk invariance of spectrum reductions, capacity-replay invariance of transport, memory admission, and pool-release cadence. Admission and cadence checks have no device dependency and run without a GPU.

The measurement records behind the defaults are in [compute-performance optimization](../repo-design/compute/compute-performance-optimization.md).
