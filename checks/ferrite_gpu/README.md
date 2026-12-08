# Ferrite GPU formation pilot

The CubeCL CUDA kernel ports the coherent CXR formation factor from
[Ferrite](../../native/ferrite/src/formation.rs) and fuses it with the phase
argument and optional window from
[PyRITE](../../src/pyrite/montecarlo/spectrum/cxr/_formation.py). The input
columns are FP64. Each GPU thread computes one piece–energy pair and writes
one interleaved complex128 value. The pilot uses the existing series switch
and the inclusive cutoff. The [formation derivation](../../docs/validation/radiation-physics/coherent-formation-absorption.md)
owns the model, assumptions, and transparent limit.

The CuPy arm calls the existing array-expression `formation_profile` from the
same checkout. A CUDA C++ control uses the same workgroup size, buffers,
arithmetic and single-launch boundary as the CubeCL port. Other coherent routes already fuse formation into a scoring or
reduction kernel. The comparison covers formation-grid materialization only.

## Reproduce

Build the standalone Rust program from the pinned checkout. The measured
build used Rust 1.95.0 and the CUDA 13.2 driver bindings.

```sh
CUDARC_CUDA_VERSION=13020 cargo +1.95.0 build --locked --release \
  --manifest-path checks/ferrite_gpu/Cargo.toml
```

Use `pyrite remote sync --pin` to stage the measured revision. Apply the
exports it prints. Set `CUDA_PATH` to the CUDA toolkit prefix containing
`include/cuda_runtime.h`. For the lab's locked `runtime-nvidia` environment,
this prefix is `$deployment/.pixi/envs/runtime-nvidia/targets/x86_64-linux`
after `pixi install --locked -e runtime-nvidia`. Submit from a writable
results directory with the deployment as the job's working directory.

```sh
sbatch --partition=gpu-cuda-dev --gres=gpu:t400:1 --cpus-per-task=2 \
  --mem=4G --time=00:04:00 --chdir="$deployment" \
  "$deployment/checks/ferrite_gpu/run-slurm.sh" "$binary"
```

The benchmark writes per-call samples and parity errors in two JSONL files
under the Slurm job ID. It runs five warmups and 25 samples per mode and
reverses the arm order in a fresh process. The seeded dense fixtures mix
transparent, uniformly damped and asymmetrically damped pieces. The 3 × 5
fixture exercises zero phase, both sides of the series switch, the next
representable value above the inclusive window edge, an opaque piece and a
partial workgroup. The component gate is `atol=rtol=1.8e-15`.

Resident samples start with device inputs and synchronize before stopping.
The two fused arms reuse a device result buffer. The array-expression arm
uses its warmed CuPy allocation pool. Host samples time input uploads, execution and retrieval of the full
complex result. Both arms start with the same packed host columns. Fixture
generation, staging files, process startup, and initial JIT compilation are
outside those timings.

## Results

Slurm job **21876** used deployment `13d619470cb7` on a 2 GiB NVIDIA T400
with driver 620.70.06 and two allocated CPUs on an AMD Ryzen 9 9950X3D.
The locked environment reported CuPy 14.2.0, NumPy 2.5.5, CPython 3.13.18
and CUDA runtime 13.4. The pilot used CubeCL 0.10.0 and the Rust release
binary from job **21875** at `3013781ddaf5`. The jobs used identical Rust
source, manifest and lockfile. The binary SHA-256 was
`544e60bfa68e67bdbb7b06d1ad8ea84052498bf517e72b8976deb509e54f104c`.

Times are synchronized wall milliseconds, median [min, max], across 50
samples from the two run orders. The small 3 × 5 fixture is a parity check
and is excluded from the performance table.

| Pieces × energies | Cutoff | Boundary | CuPy expressions | Fused CUDA control | CubeCL |
| --- | ---: | --- | ---: | ---: | ---: |
| 8 × 1024 | none | Resident | 0.248 [0.214, 0.262] | 0.073 [0.056, 0.089] | 0.077 [0.058, 0.091] |
| 8 × 1024 | none | Host | 0.281 [0.260, 0.314] | 0.125 [0.096, 0.143] | 0.102 [0.086, 0.123] |
| 8 × 1024 | 8 | Resident | 0.236 [0.225, 0.256] | 0.035 [0.030, 0.037] | 0.033 [0.031, 0.044] |
| 8 × 1024 | 8 | Host | 0.283 [0.261, 0.309] | 0.088 [0.077, 0.107] | 0.061 [0.051, 0.065] |
| 32 × 2048 | none | Resident | 0.934 [0.917, 0.951] | 0.372 [0.360, 0.392] | 0.521 [0.470, 0.530] |
| 32 × 2048 | none | Host | 1.120 [1.097, 1.143] | 0.558 [0.548, 0.581] | 0.528 [0.495, 0.533] |
| 32 × 2048 | 8 | Resident | 0.981 [0.964, 0.997] | 0.164 [0.157, 0.171] | 0.319 [0.276, 0.326] |
| 32 × 2048 | 8 | Host | 1.167 [1.149, 1.189] | 0.351 [0.340, 0.362] | 0.326 [0.289, 0.339] |
| 128 × 5000 | none | Resident | 7.475 [6.950, 8.014] | 2.378 [2.361, 2.389] | 2.826 [2.521, 3.146] |
| 128 × 5000 | none | Host | 8.218 [8.199, 8.248] | 3.643 [3.614, 3.714] | 3.638 [3.284, 3.968] |
| 128 × 5000 | 8 | Resident | 7.629 [7.608, 7.651] | 0.987 [0.985, 0.993] | 1.125 [1.076, 1.139] |
| 128 × 5000 | 8 | Host | 8.903 [8.885, 8.944] | 2.253 [2.235, 2.287] | 1.937 [1.909, 1.961] |

The largest workload uploads 86,144 bytes and returns 10,240,000 bytes. Its
unwindowed CubeCL speedup over CuPy expressions varied from 2.22× to 3.16×
resident and 2.08× to 2.45× host-to-host across run orders. The windowed
speedup was 6.77–6.78× resident and 4.60× host-to-host. The fused CUDA control
matched or improved on most of the resident savings. CubeCL took 14–19%
longer on the largest resident grid, tied the control on the unwindowed
host median, and took 14% less time on the windowed host case.

Both fused implementations passed the FP64 component gate in both run
orders. Maximum absolute error against NumPy was `3.89e-16` real and
`1.04e-16` imaginary. Job-level CPU peak RSS was about 1.23 GiB. One-second
GPU samples reached 252 MiB of device memory use and 75% utilization over
the combined run. These peaks combine setup and all arms.

The results support fusing dense formation-grid materialization on the T400.
For an integration decision, compare the fastest fused implementation
against the existing coherent scorer on a full case with the reduction and
device-buffer lifetime included. The benchmark scope is one GPU and one
FP64 scoring primitive.

## Complete FP64 coherent scorer replay

`score_case.py` transports 128 histories at 100 keV through a 10 μm HOPG
slab at 30° tilt and evaluates the (0, 0, 2) reflection at 119°
observation angle. The 0.00001 pC bunch contains about 62.4 physical
electrons, below the 128 sampled histories. It reuses the same transport rows for both scoring arms
on explicit 1,000–2,800 eV grids of 512 and 4,096 nodes. The CUDA control
receives the scorer's existing columns without packing a second input
matrix. The real scorer still builds the propagation phase, reduces both
polarizations, normalizes the spectrum, and returns it to the host.

The scorer run uses the same deployment and scheduler procedure above. On
a 2 GiB T400, set `PYRITE_MC_RESOURCE_POLICY=balanced` before submitting
to leave a nonzero scoring budget. Pass `score-case` in place of the Rust binary. Each grid and boundary
gets three warm pairs and nine timed pairs, alternating which arm starts.
The resident boundary uses staged tracks and the host boundary includes a
fresh track upload each time. Both include host spectrum readback. Each call
starts with a fresh case-local table cache. One separate instrumented pass
reports formation calls, cells, CUDA stream elapsed time around formation,
and device allocator pool growth. Pool growth measures reserved bytes after
that call relative to a released pool.

Jobs **21880** (RTX 5080) and **21881** (T400) ran at `c9d91d9ce208`
with CuPy 14.2.0, CUDA runtime 13.4, two allocated CPUs, and the balanced
resource policy. Both devices transported 11,023 segments from seed 1750
with matching table markers. Their segment digests differ between hosts
and are fixed within each paired replay. Both scored 478 pieces in the
dense formation call on each grid.

| GPU | Grid nodes | Boundary | CuPy expressions, ms | Fused CUDA, ms | Lower median latency | Pairs won |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| RTX 5080 | 512 | Resident | 12.655 [11.630, 15.985] | 12.363 [11.549, 13.610] | 2.3% | 6/9 |
| RTX 5080 | 512 | Host | 12.260 [12.124, 13.480] | 11.996 [11.616, 14.026] | 2.2% | 6/9 |
| RTX 5080 | 4096 | Resident | 13.263 [12.979, 15.936] | 12.801 [12.494, 14.429] | 3.5% | 7/9 |
| RTX 5080 | 4096 | Host | 13.567 [13.314, 14.612] | 13.126 [12.834, 14.927] | 3.3% | 7/9 |
| T400 | 512 | Resident | 17.368 [13.668, 31.625] | 15.611 [14.208, 29.382] | 10.1% | 7/9 |
| T400 | 512 | Host | 13.870 [13.851, 13.883] | 12.158 [12.139, 12.180] | 12.3% | 9/9 |
| T400 | 4096 | Resident | 77.135 [77.074, 77.198] | 63.870 [63.817, 64.235] | 17.2% | 9/9 |
| T400 | 4096 | Host | 77.354 [77.291, 77.485] | 64.102 [64.032, 64.135] | 17.1% | 9/9 |

Each time is median [min, max] across nine synchronized pairs. All final
spectra were finite and nonnegative. The worst absolute difference divided
by the reference peak was `5.33e-16`, below the `1e-9` gate. In the
separate allocator-reset diagnostic at 4,096 nodes with resident tracks,
the formation stream interval went from 2.87 to 0.33 ms on the RTX 5080
and from 19.87 to 6.68 ms on the T400. Both devices reserved about 30 MiB
more CuPy pool memory with the fused arm in that diagnostic. Job-level
peak RSS was 1.89 and 2.15 GiB, respectively. One-second GPU samples
reached 772 and 498 MiB and utilization reached 24% and 97%, respectively.
Each job-level sample combines both arms and setup.

The original T400 attempt (**21878**) stopped at the automatic resource
budget. Jobs **21877** and **21879** compared the default 1 pC case and
agreed on its signed output. At 128 histories that charge left
undersampled negative bins, so the table uses the lower-charge rerun.

Formation fusion yielded a repeatable scorer saving on the T400. On the
RTX 5080 it saved less than half a millisecond in each of these paired
medians. The full replay supports a targeted CUDA optimization for
dense FP64 scoring on slower GPUs. A broader backend decision needs a
representative full-case gain on its intended hardware. The replay uses
the fastest resident CUDA control from the primitive benchmark and
measures the coherent scoring phase on previously transported tracks.

## Coherent FP64 field fusion

The expanded `score-case` replay compares three arms on the same transported
HOPG tracks. `expressions` uses the eager scorer, `formation_only` applies
the existing CUDA formation control, and `fused_fields` uses four warps per
block. Each warp owns an energy and traverses all segments of one reflection
in groups of 32. It computes formation and propagation once per segment and
energy and accumulates both complex polarizations. The finalizer squares the
two full fields and applies the existing decoherence blend. The grouped
electron term still runs through the existing scorer.

Run `run-slurm.sh score-case` from the pinned deployment on the
`gpu-cuda` partition with `--gres=gpu:rtx5080:1` and
`PYRITE_MC_RESOURCE_POLICY=balanced`. The expanded run uses six warmups and
18 timed samples per arm in all six possible orders. It checks the two
complex fields on a partial tile with a nonzero medium phase, a strided
input and cancelling contributions from different segment batches. Every
timed workload also checks the final spectrum against the eager result.
A separate diagnostic records the flat-field interval and pool growth
after releasing cached blocks. Pool growth includes other scorer allocations.

### T400 smoke results

Job **21892** used `683c67a81666`, CUDA 13.4 and CuPy 14.2.0, with
two allocated CPUs and the balanced resource policy. The scorer used the
same 11,023 transported segments across all arms and evaluated 478 pieces.
Times are synchronized milliseconds, median [min, max] across 18 samples.

| Nodes | Boundary | Expressions | Formation only | Fused fields |
| ---: | --- | ---: | ---: | ---: |
| 512 | resident | 13.642 [13.615, 18.027] | 11.934 [11.887, 16.314] | 11.551 [11.523, 16.080] |
| 512 | host | 13.889 [13.864, 13.926] | 12.171 [12.126, 12.228] | 11.793 [11.761, 11.851] |
| 4096 | resident | 77.151 [77.074, 77.224] | 63.869 [63.808, 63.921] | 60.882 [60.829, 60.921] |
| 4096 | host | 77.543 [77.508, 77.637] | 64.300 [64.226, 64.334] | 61.329 [61.293, 61.358] |

At 4,096 resident nodes, field fusion reduced the median by 21.1%
against expressions and 4.7% against formation-only fusion. It won all
18 pairs against both arms in each of the four workloads. The maximum
peak-normalized error of field fusion was `4.44e-16`. The separate
resident flat-field stream diagnostic at 4,096 nodes took 28.94, 15.69,
and 12.64 ms. In the same diagnostic, pool growth was 307, 277, and
307 MiB. Peak process RSS was 1.34 GiB, and one-second GPU samples reached
400 MiB and 97% utilization across setup and all arms.

### RTX 5080 results

Job **21889** used `683c67a81666`, CuPy 14.2.0, CUDA runtime 13.4,
driver 610.47, two CPUs, and the balanced resource policy. It replayed
11,023 fixed transport segments and the flat reducer scored 478 pieces
per grid. Times are synchronized milliseconds, median [min, max] over
18 samples. Wins count paired comparisons against expressions and then
formation-only fusion.

| Nodes | Boundary | Expressions | Formation only | Fused fields | Fused wins |
| ---: | --- | ---: | ---: | ---: | --- |
| 512 | resident | 12.092 [11.672, 21.455] | 11.593 [11.176, 14.684] | 11.331 [11.018, 15.624] | 15 / 14 |
| 512 | host | 12.232 [12.004, 15.016] | 11.967 [11.627, 13.845] | 11.660 [11.439, 14.226] | 15 / 13 |
| 4096 | resident | 13.324 [12.989, 16.327] | 12.750 [12.528, 15.541] | 12.682 [12.351, 14.035] | 17 / 14 |
| 4096 | host | 13.538 [13.344, 16.369] | 13.108 [12.875, 15.708] | 12.864 [12.648, 14.461] | 17 / 15 |

At 4,096 resident nodes, field fusion saved 0.642 ms (4.8%) against
expressions and 0.068 ms (0.5%) against formation-only fusion. In the
separate allocator-reset run the flat-field intervals were 5.87, 2.95,
and 0.66 ms. Pool growth on that run was 307, 247, and 307 MiB. The fused
full spectrum passed the `1e-9` peak-normalized gate with a maximum
error of `4.44e-16`. Peak process RSS was 1.68 GiB and one-second GPU
samples reached 672 MiB and 29% utilization across the job.

Keep field fusion in the pilot. The additional resident saving over
formation-only fusion on the RTX 5080 was 0.068 ms on this replay,
and complete-scorer allocator reservation matched expressions. The T400
gain documents the benefit for this workload on a slower GPU.

## Direct Fourier phase recurrence

The Fourier probe reuses the production rectangle tiling. Each candidate
lane owns four adjacent integer modes. For each source it seeds the first
phase and computes the unit rotation, then advances by complex multiplication
within the group. It restarts at the next group. Weights, accumulation, and
atomic merges remain FP64. The probe tests both FP32 and FP64 phase seeds
and steps against the corresponding direct kernels.

Run `run-slurm.sh fourier-recurrence [CAPTURE.npz ...]` from a pinned
deployment on the same RTX 5080 partition. The default synthetic fixture
times 10 million sources with 13 and 125 modes per line. CUDA event timing
excludes allocation and output reset. It reports registers per thread and
coefficient errors relative to the sum of contribution magnitudes. A
separate large-mode cancellation check compares with a host long-double sum.

The full Fourier runs preserve the production FP32 rectangle planner across
all arms and report synchronized wall time including spectrum readback.
The synthetic weak-line fixture embeds a line with weight 0.0001 times the stronger line's
weight on its far wing and checks local shape and yield after subtracting
the strong-only replay. Optional captures from
`checks/population_support_fourier_1572.py` add production spectra with
the saved uniform axes. Each capture is identified by its SHA-256.

### T400 smoke results

Job **21894** used `78ab31f76499`, CUDA 13.4 and CuPy 14.2.0. It
used 10,000 synthetic sources to check both kernels before RTX 5080
qualification. Times are milliseconds, median [min, max] across 12 samples.

| Workload | Direct FP64 | Recurrence FP64 | Direct FP32 | Recurrence FP32 |
| --- | ---: | ---: | ---: | ---: |
| 13 modes, kernel | 3.464 [2.052, 8.522] | 8.845 [5.225, 21.842] | 2.283 [1.353, 5.458] | 6.146 [5.785, 15.089] |
| 125 modes, kernel | 4.383 [4.382, 4.383] | 5.211 [5.210, 5.212] | 1.809 [1.808, 1.811] | 3.630 [3.629, 3.631] |
| MoS2 65° capture, wall | 619.360 [618.096, 623.431] | 637.799 [635.562, 642.031] | 380.102 [379.066, 382.676] | 467.440 [465.413, 470.389] |

The MoS2 capture had 407,917 lines, 106,592 nodes and 232,764
direct tiles. Its SHA-256 was
`5b75fd01386ca902293813bbf5473350ab93c85bf4d587f2149a8458f9d1e019`.
The recurrence used 62 registers per thread in both precisions. The direct
kernels used 52 in FP64 and 48 in FP32. The largest local shape error on
the synthetic weak line was `2.20e-13` of its peak for FP64 recurrence
and `1.08e-8` for FP32 recurrence. For the almost cancelling coefficient,
the reference peak was `1.27e-7` and absolute errors were `7.28e-12` in
FP64 and `8.77e-8` in FP32 recurrence.

The T400 exhausted its 2 GiB device memory during production NUFFT
gather setup for the 82° capture. The completed smoke workloads showed
no recurrence speedup at their paired medians. The RTX 5080 run uses
ten million synthetic sources and both production captures.

### RTX 5080 results

Job **21893** used `78ab31f76499`, CuPy 14.2.0, CUDA runtime 13.4,
and driver 610.47. The synthetic direct launches used ten million sources
and 2,442 tiles each. Times are milliseconds, median [min, max] over
12 samples.

| Workload | Direct FP64 | Recurrence FP64 | Direct FP32 | Recurrence FP32 |
| --- | ---: | ---: | ---: | ---: |
| 13 modes, kernel | 22.137 [22.131, 22.199] | 61.180 [61.169, 61.191] | 9.490 [9.478, 9.684] | 32.814 [32.803, 32.826] |
| 125 modes, kernel | 87.912 [87.905, 87.926] | 61.518 [61.500, 61.544] | 34.399 [34.391, 34.409] | 32.995 [32.983, 33.011] |
| Synthetic weak line, wall | 2.643 [2.430, 2.921] | 2.729 [2.497, 5.870] | 2.751 [2.487, 3.249] | 2.809 [2.498, 3.205] |
| MoS₂ 65°, wall | 55.325 [54.894, 56.955] | 54.694 [53.717, 56.775] | 43.724 [43.386, 47.343] | 46.323 [45.663, 61.167] |
| MoS₂ 82°, wall | 80.325 [79.892, 85.281] | 79.949 [78.854, 107.386] | 65.127 [64.288, 66.891] | 68.620 [67.673, 80.036] |

The 65° capture used the same saved rows as the T400 run. The 82° capture
used 567,743 lines, 265,188 nodes, and 295,746 direct tiles. Its SHA-256
was `c8d8fad33ac815d091589b049da9344eddaf1106019a96bdb19c0cf1acde8f6d`.
The recurrence used 78 FP64 and 71 FP32 registers per thread, up from
46 and 45 in the direct kernels. Peak process RSS was 1.15 GiB. One-second
GPU samples reached 2,886 MiB and 100% utilization.

FP64 recurrence saved 30.0% on the 125-mode synthetic workload and
took 2.76× as long on 13 modes. Production FP32 recurrence saved 4.1%
on 125 modes but increased complete reduction wall time by 5.9% and 5.4%
on the 65° and 82° captures. The FP32 recurrence had a maximum direct
coefficient error of `2.24e-8` relative to the sum of source magnitudes.
On the synthetic weak line its local peak-normalized shape error was
`1.55e-8` and its local relative yield error was `1.49e-8`. The
largest relative integrated-yield error over the two production captures
was `2.98e-14`. The cancellation fixture repeated the T400 absolute
errors of `7.28e-12` in FP64 and `8.77e-8` in FP32 recurrence.

Retain direct evaluation for production FP32. The dense FP64 result
supports considering a recurrence only for a separately qualified
dense FP64 workload.

## Default NVIDIA CUDA FP64 coherent scoring

The batched FP64 coherent route on NVIDIA CUDA defaults to fused flat
fields. Set `PYRITE_CXR_FUSED_COHERENT_FP64=0` in the scoring process
to use the eager flat reducer. Use `PYRITE_MC_BACKEND=cuda` and
`PYRITE_FP64=1` to select the backend and precision explicitly.
Each reflection/orientation is reduced independently before the
existing decoherence blend.

The current `score-case` replay exercises the unset default and the explicit rollback.
It runs the original 128-history one-reflection replay and a 512-history
replay with (0, 0, 2) and (0, 0, 4) at 512 and 2,048 nodes. Both use
resident tracks and tracks staged from the host. The diagnostic requires
the expected number of reflection rows to reach each scored arm. A
separate complex-field check exercises strided and empty inputs, a ragged
energy tile, and cancellation across segment batches.

On a 2 GiB device, use `run-slurm.sh score-case --compact` to replay
the same 512 histories and two reflections at 128 and 256 energy nodes.

### Runtime qualification on RTX 5080

Job **21900** at `e7932e6b5120` completed both replays against the eager
and formation-only controls. The 128-history replay used 11,023 segments.
The 512-history replay used 40,583 segments and scored 32,135 pieces
across its two reflections. Times are milliseconds, median [min, max]
over 18 samples per arm and boundary.

| Reflections | Nodes | Boundary | Expressions | Formation only | Runtime fusion |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 512 | resident | 12.091 [11.760, 16.201] | 11.549 [11.274, 14.158] | 11.617 [11.093, 13.744] |
| 1 | 512 | host | 12.355 [12.121, 13.985] | 11.901 [11.654, 14.507] | 11.837 [11.397, 13.349] |
| 1 | 4096 | resident | 13.265 [12.979, 16.906] | 12.752 [12.532, 14.965] | 12.723 [12.484, 16.072] |
| 1 | 4096 | host | 13.601 [13.362, 16.050] | 13.118 [12.727, 15.541] | 12.975 [12.707, 15.150] |
| 2 | 512 | resident | 58.588 [57.508, 61.446] | 49.295 [47.844, 51.398] | 47.706 [46.460, 51.153] |
| 2 | 512 | host | 58.426 [57.811, 61.941] | 49.083 [48.745, 52.317] | 47.769 [47.149, 50.450] |
| 2 | 2048 | resident | 196.451 [195.557, 198.586] | 158.434 [157.944, 160.930] | 148.878 [148.184, 152.081] |
| 2 | 2048 | host | 197.610 [196.563, 200.784] | 160.459 [158.858, 163.253] | 150.468 [149.036, 152.680] |

At 2,048 resident nodes with two reflections, fusion saved 24.2% against
expressions and 6.0% against formation-only. The flat-field interval went
from 119.66 to 22.36 ms. Whole-scorer pool growth was about 9.84 GiB in
both the eager and fused arms. The maximum peak-normalized spectrum
difference across the RTX 5080 replays was `4.44e-16`.

T400 job **21901** at the same revision completed the one-reflection
replay. On the larger fixture the eager reference exhausted the device
memory at 512 nodes before the paired comparison could finish.

### Runtime qualification on T400

The one-reflection replay in job **21901** took 77.072 ms eager,
63.834 ms with formation-only fusion, and 60.824 ms with runtime fusion
at 4,096 resident nodes. Job **21904** at `829fffa1b5b5` passed
the two-reflection parity gate on the compact grids. It used 40,583
segments and scored 32,135 pieces. Times are milliseconds, median
[min, max] over 18 samples.

| Nodes | Boundary | Expressions | Formation only | Runtime fusion |
| ---: | --- | ---: | ---: | ---: |
| 128 | resident | 219.933 [219.474, 220.368] | 191.873 [191.504, 192.318] | 188.301 [187.947, 189.073] |
| 128 | host | 220.676 [220.202, 221.062] | 192.724 [192.183, 193.304] | 189.266 [188.935, 190.106] |
| 256 | resident | 422.705 [422.392, 423.403] | 367.045 [366.275, 367.624] | 355.606 [355.033, 356.313] |
| 256 | host | 423.846 [423.406, 424.489] | 368.190 [367.728, 368.512] | 356.328 [355.845, 356.840] |

At 256 resident nodes, fusion saved 15.9% against expressions and 3.1%
against formation-only. The maximum peak-normalized spectrum error in
the compact replay was `1.97e-16`.

### Default and rollback verification

On checkpoint `a787ae92b901`, jobs **21906** and **21907** passed
with fusion selected by the unset environment and the eager reference
selected explicitly with `PYRITE_CXR_FUSED_COHERENT_FP64=0`. The
largest peak-normalized difference was `4.44e-16`. Times are resident
complete-scorer medians in milliseconds over 18 paired samples.

| Device | Reflections | Nodes | Eager rollback | Formation only | Default fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5080 | 1 | 4,096 | 13.108 | 12.621 | 12.470 |
| RTX 5080 | 2 | 2,048 | 196.174 | 158.246 | 148.564 |
| T400 | 2 | 256 | 422.806 | 367.253 | 355.590 |

The initial RTX 5080 job **21905** exited with a bus error before it
wrote any samples. Retry **21907** used the same pinned revision and
ran after the T400 job completed.
