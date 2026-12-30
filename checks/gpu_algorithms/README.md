# GPU work and accuracy audit

The [production paths](../../docs/repo-design/compute/gpu-algorithms.md)
share a CuPy implementation on CUDA and ROCm. The default
`math="reproducible"` skips unused work. `KernelTuning(math="fast")`
also permits approximate scoring of final lines and eligible FP64
continua, independent of transport precision. Use `PYRITE_MATH=fast`
to select it for cases without an explicit setting. These measurements
cover the CuPy backends. The Intel SYCL adapter uses the shared output
buffer setup but keeps dense potential tables and does not run the
CuPy kernels. No Intel GPU was measured.

To explore each workload, open `scratch/gpu-audit.html` after running
the following commands. The viewer uses local records and needs no GPU.

```bash
mkdir -p scratch
pixi run --locked python -m checks.gpu_algorithms.explore > scratch/gpu-audit.html
```

## What changed on the HOPG quickstart

These are warm, synchronized case times for 30 keV electrons, seed 1
and a 2 µm HOPG sample at 45°. The resolved grid has 218,127 line nodes
and 2,772 continuum nodes. Each column is a separate paired measurement.
The first and last restore the earlier work on the same build so both
arms share the allocator and caches. The middle column isolates math
mode. Ratios divide the two medians within a column.

| GPU | Precision | Pairs | Earlier → default | Default → fast | Earlier → fast |
|---|---|---:|---:|---:|---:|
| RTX 5080 | Mixed | 24 | 0.630 → 0.502 s (1.25×) | 0.508 → 0.334 s (1.52×) | 0.633 → 0.335 s (1.89×) |
| RTX 5080 | FP64 | 8 | 11.525 → 11.300 s (1.02×) | 11.305 → 0.738 s (15.32×) | 11.524 → 0.744 s (15.48×) |
| Radeon 8060S | Mixed | 24 | 1.416 → 1.167 s (1.21×) | 1.171 → 0.419 s (2.80×) | 1.408 → 0.418 s (3.37×) |
| Radeon 8060S | FP64 | 8 | 48.796 → 48.401 s (1.01×) | 48.421 → 1.016 s (47.67×) | 48.789 → 1.002 s (48.68×) |

The trial was faster in all 192 pairs in this table. For example,
the eight Radeon FP64 earlier-to-fast pairs took 48.775–48.821 s
and 0.986–1.017 s respectively. Repeated calls at one seed measure
timing variability. The [eight-seed sweeps](#across-64-consecutive-mixed-precision-cases)
also vary the electron histories.

The [main profiles](EXPERIMENTS.md#where-the-time-went-on-main) explain
the gap between faster transport and faster complete runs. In FP64,
evaluating the final line sum accounted for about 93% of the RTX time
and 97% of the Radeon time. It still visits every requested energy in
reproducible mode. The 400-node preview uses the same sample of
electrons and makes the transport savings easier to see.

| Work on the RTX 5080, seed 1 | Earlier work | Current mixed | Current FP64 |
|---|---:|---:|---:|
| Primaries transported, including replays | 16,157 | 3,909 | 10,810 |
| Segment rows transported | 1,148,055 | 272,742 | 775,880 |
| Histories measured for line stopping | 14,336 | 3,909 | 4,545 |
| Histories measured for continuum stopping | 7,168 | 267 | 903 |
| Hard-photon completion passes | 5 | 1 | 1 |

These savings apply in both math modes. With fast math the final
mixed line scorer evaluated 14.67 billion samples instead of 105.92
billion. The FP64 scorer evaluated 11.23 billion instead of 106.08
billion and eliminated the dense line-shape matrix. All arms retained
1,821 line histories, 267 continuum histories and 127,018 segment rows.
With fast math, peak live CuPy memory fell from 576 to 286 MiB in
mixed precision on both cards. In FP64 it fell from 1,103 MiB on
the RTX and 1,107 MiB on the Radeon to 528 MiB on both.

In these four earlier-to-fast comparisons the line peak stayed at the
same photon energy. The integrated line yield changed by less than
0.15 parts per billion in mixed precision. In FP64 the change was
+18.3 parts per billion on the RTX and −3.05 on the Radeon. The
largest absolute bin error was 2.20 × 10⁻⁸ of peak. Relative errors
can be much larger in [weak bins](EXPERIMENTS.md#weak-line-bins).

### Across 64 consecutive mixed-precision cases

The [separate-revision runs](data/series.jsonl) compare untouched main
directly with each current mode on the same device. Each process cycles
through eight seeds, with two warmups per seed before the timed block.
Times include pool releases and refills. The table gives the mean time
for a block of 64 calls, measured twice per mode in opposite orders.

| GPU | Main | Current default | Current fast |
|---|---:|---:|---:|
| RTX 5080 | 57.63 s | 39.50 s (1.46×) | 24.61 s (2.34×) |
| Radeon 8060S | 107.99 s | 92.93 s (1.16×) | 30.74 s (3.51×) |

Each default call matched the scientific digest on main for its own
seed and device. Fast calls matched their corresponding independent
[seed comparisons](data/quickstart-seeds.jsonl) and the original
seed-1 [timing pairs](data/rotated.jsonl).

On the RTX the largest reservation at a case boundary fell from
2,110 MiB to 833 MiB by default and 835 MiB with fast math. The smaller
pool let the [automatic release policy](EXPERIMENTS.md#releasing-cached-device-memory)
keep cached blocks until call 64. Main released them every eight calls.
On the Radeon the largest reservation dropped from 2,067 MiB to
833 MiB by default. All three modes released memory every eight calls.
Peak reservation includes cached blocks. The live allocation above
counts only memory in use during the single seed-1 case.

## Where skipping work helped

Across 44 reproducible comparisons on each card, 51 of 88 speedups
exceeded 1.03×, 31 were within 3% of parity and six were below 0.97×.
The 3% band is a visual guide in the viewer. The cases have different
costs and occur at different frequencies in applications. All 88
scientific digests matched the corresponding runs on untouched main.

Each row compares the earlier work with the current reproducible path
over 24 pairs per device. Transport timings stop before final scoring.
The preview changes only the line grid. The photon, table and axial
measurements time those workloads separately.

| Reproducible workload | RTX 5080 | Radeon 8060S |
|---|---:|---:|
| Quickstart transport, mixed | 213.3 → 95.9 ms (2.23×) | 348.5 → 111.8 ms (3.12×) |
| Quickstart transport, FP64 | 354.4 → 145.8 ms (2.43×) | 586.3 → 193.4 ms (3.03×) |
| 400-node preview, mixed | 312.4 → 201.9 ms (1.55×) | 430.9 → 191.3 ms (2.25×) |
| 400-node preview, FP64 | 451.4 → 273.6 ms (1.65×) | 754.3 → 438.5 ms (1.72×) |
| Four repeated photon energies, mixed | 19.2 → 3.0 ms (6.46×) | 17.7 → 3.9 ms (4.53×) |
| Continuous photon energies, mixed | 24.2 → 24.3 ms (1.00×) | 20.6 → 20.6 ms (1.00×) |
| Wide graphite continuum, mixed | 81.7 → 67.9 ms (1.20×) | 88.5 → 81.5 ms (1.09×) |
| Wide silicon continuum, mixed | 102.7 → 88.7 ms (1.16×) | 90.9 → 88.0 ms (1.03×) |
| Wide MoS₂ continuum, mixed | 219.6 → 209.8 ms (1.05×) | 459.0 → 409.2 ms (1.12×) |
| Crystal tables, FP64 | 23.0 → 21.0 ms (1.10×) | 37.5 → 32.8 ms (1.14×) |
| Shallow axial transport, FP64 | 51.7 → 45.5 ms (1.14×) | 15.4 → 13.5 ms (1.14×) |
| Axial mixture, FP64 | 65.5 → 42.2 ms (1.55×) | 19.0 → 14.3 ms (1.33×) |
| Deep axial transport, FP64 | 319.3 → 316.9 ms (1.01×) | 149.1 → 148.1 ms (1.01×) |

For 65,536 photons drawn from four energies the flight code staged
four rows of cross sections and a map back to the rays. This reduced
the rate payload from 6 MiB to 0.50 MiB. The continuous-energy
control retained 65,536 rows. The crystal fixture used 512 GaAs
reflections and 32,768 tabulation points. In FP64, storing the two
static potential values once per reflection reduced the table storage
from 512 to 256 MiB.

The wide mixed-precision MoS₂ run looked up 1.72 billion continuum
brackets instead of 3.44 billion. Its two neighboring incident-energy
rows share a search but keep their individual endpoint fractions.
For the axial mixture, batching entry and threshold sampling reduced
random draw launches from 315 to 61 on RTX. Deeper runs spend
more of their time propagating the states.

All six slower reproducible medians were FP64 on the RTX. Coarse
graphite and silicon measured 0.92× and 0.90×. Wide graphite, wide
silicon, fine silicon and fine MoS₂ measured 0.91–0.97×. Over
[64 consecutive calls](EXPERIMENTS.md#consecutive-calls-on-short-cases)
all six block times were within 1.3% of the reference. Coarse silicon
with all optimizations and fast math measured 0.98× over the block.

On the [2 GiB T400](EXPERIMENTS.md#admission-on-a-2-gib-card), the
HOPG grid fit after budgeting the possible orders along its reciprocal
axis. On this streamed path, fast math improved the mixed quickstart
by 4.22× and FP64 by 22.76× over reproducible math on the same build.

## Fast math on other FP64 grids

All columns time full cases over 24 pairs. The first two comparisons
include all optimizations. The sampling columns keep the fast line
scorer in both arms and change only the final continuum evaluation.
See the [isolated scorer](EXPERIMENTS.md#timing-the-final-fp64-continuum-alone)
for time spent on the continuum itself.

| Full FP64 case | Earlier → fast, RTX | Earlier → fast, Radeon | Sampling, RTX | Sampling, Radeon |
|---|---:|---:|---:|---:|
| Dense HOPG | 483.1 → 98.1 ms (4.92×) | 1,861.5 → 112.7 ms (16.52×) | — | — |
| Wide graphite | 118.2 → 100.0 ms (1.18×) | 222.4 → 133.7 ms (1.66×) | 0.89× | 1.00× |
| Wide silicon | 140.4 → 107.2 ms (1.31×) | 335.4 → 129.5 ms (2.59×) | 1.12× | 1.07× |
| Wide MoS₂ | 410.7 → 329.4 ms (1.25×) | 1,203.8 → 562.8 ms (2.14×) | 1.05× | 1.07× |
| Fine silicon | 112.6 → 90.9 ms (1.24×) | 137.5 → 77.3 ms (1.78×) | 0.91× | 1.15× |
| Fine MoS₂ | 301.5 → 235.1 ms (1.28×) | 554.5 → 289.6 ms (1.92×) | 1.30× | 1.42× |

Wide graphite is a control. It checks the electron cutoffs and uses all
3,857 continuum nodes. Its gains in the combined comparison come from
other changes. The 0.89× sampling result on the RTX varied with the
[measurement order](EXPERIMENTS.md#consecutive-calls-on-short-cases).

## Reading the measurements

The comparison starts at the [CPU audit](../cpu_algorithms/README.md)
merge on main, `1c0bd98947ef`. The RTX 5080 and Radeon 8060S comparisons
use `948a95684fe1`, rebased onto `71d710626`. The intervening change on
main added named-filter checks and documentation. Earlier comparisons
use `80afaf719a25`, before the CUDA pool adjustment. The T400
measurements use `455fa71a6120`, before the last change to retained
adaptive scheduling. Its quickstart uses streaming. The earlier pilots
identify their own revisions and include rejected alternatives.

The workers used Python 3.13.18, NumPy 2.5.5 and CuPy 14.3.0, with
runtime identifiers 13050 on NVIDIA and 71460850 on AMD. Each job
used one GPU, the bundled catalog and one thread for each host library.

Each paired ratio divides the reference median by the trial median for the same
workload, seed, device and precision. Use the [raw pairs](data/rotated.jsonl)
or the offline viewer to inspect ranges, individual samples, work counts,
device memory and errors for each workload.

- [Independent controls](data/main.jsonl) run on untouched main.
  The separate three-sample timings are context for the paired results.
- [Grid scans](data/grid-scan.jsonl) include resolving the line energies
  on every call. Compilation and other caches stay warm.
- The [five-pair runs](data/paired.jsonl), [25-pair repeats](data/replication.jsonl)
  and [100-pair controls](data/timing-noise.jsonl) used the earlier pool
  schedule and a fixed alternating order. Their periodic timing spikes
  led to the [allocation experiments](EXPERIMENTS.md#releasing-cached-device-memory).
  The viewer keeps these samples separately.
- [Continuum pairs](data/continuum.jsonl) separate sampling the continuum
  from changes to line scoring. They also test two additional seeds and
  the smaller T400.
- [Seed checks](data/sensitivity.jsonl) and the [mixed quickstart
  comparisons](data/quickstart-seeds.jsonl) test routing and numerical
  sensitivity. [Explicit-window repeats](data/repeatability.jsonl)
  quantify the existing atomic scatter separately.
- [T400 pairs](data/t400.jsonl) cover a 2 GiB GPU. The
  [table budget measurements](data/axis-admission.jsonl) show how an
  axis restriction can let this card run a previously refused case.
- [Profiles and scheduling experiments](EXPERIMENTS.md) explain the
  selected optimizations, including launch changes we rejected.

With the grid cache disabled on `80afaf719a25`, the five-pair
earlier-to-fast ratios were 2.07× in mixed precision and 15.20× in
FP64 on the RTX. On the Radeon they were 3.31× and 47.74× respectively.
Each call includes choosing the line energies afresh.

Transport counts include work discarded at a decision point and replay
to recover the realized population. They can exceed the final history
count. Standalone photon and table workloads measure just those paths.
The early, late, tight and compound fixtures can reach their population
limits. The dense grid can reach its configured energy ceiling. These
probes measure performance and agreement at fixed settings. They do
not certify convergence.

All spectral errors are fractions on the requested grid before detector
broadening. `l1` divides the sum of absolute errors by the reference
absolute sum. `over_peak` divides the largest absolute error by the
reference maximum. `active` and `strong` report maximum relative bin
errors where the reference exceeds 10⁻⁶ and 10⁻³ of that peak.
`integral_bias` is the relative change in trapezoidal yield. The audit
requires all three global errors within 10⁻⁶, both bin errors within 10⁻⁴,
nonnegative intensities and an unchanged peak node. These empirical
limits do not bound the relative error near a zero. Use reproducible
math for weak features and cancellations.

The table gives the largest measured errors across the main timing
pairs, extra seeds, grid scans, continuum comparisons and T400 runs.
Each column takes its own maximum. The total adds characteristic lines
and the resampled continuum to the crystal radiation. All measured
spectra retained their peak node and had no negative bins.

| Spectrum | Relative L1 | Max error / peak | Active | Strong | Absolute relative yield change |
|---|---:|---:|---:|---:|---:|
| Crystal radiation | 2.39 × 10⁻⁸ | 3.88 × 10⁻⁸ | 8.84 × 10⁻⁶ | 7.43 × 10⁻⁷ | 2.37 × 10⁻⁸ |
| Continuum on its own grid | 2.54 × 10⁻⁸ | 1.50 × 10⁻⁷ | 8.08 × 10⁻⁶ | 3.56 × 10⁻⁶ | 1.99 × 10⁻⁸ |
| Continuum on the line grid | 1.74 × 10⁻⁸ | 1.16 × 10⁻⁷ | 1.36 × 10⁻⁶ | 1.36 × 10⁻⁶ | 1.70 × 10⁻⁸ |
| Total on the line grid | 1.56 × 10⁻⁹ | 1.44 × 10⁻⁸ | 1.36 × 10⁻⁶ | 4.16 × 10⁻⁸ | 1.14 × 10⁻⁹ |

## Reproduce

Use the [remote worker setup](../../docs/repo-design/compute/index.md) and a
pinned clean deployment. Run these commands in an allocated GPU job with
the bundled catalog, a provisioned locked environment and one host thread.
For ROCm use the repository's [environment helper](../rocm/env.sh) to
select the matching HIP build before the first CuPy import. The transport
core is named `cuda` for both CuPy backends.

```bash
# On an allocated worker, set PYRITE_MC_BACKEND=cuda or rocm, and
# PYRITE_PIXI_ENV to the matching provisioned environment.
export PYRITE_MC_TRANSPORT_CORE=cuda PYRITE_MATH=reproducible
export PYRITE_CATALOG="$PWD/src/pyrite/data/catalog"
# Start with an empty directory specific to the revision and GPU.
# Use the same directory for all repetitions on this deployment.
export PYRITE_CACHE_DIR="$PWD/cache/by-partition/${SLURM_JOB_PARTITION:?}"
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
function gpu_compare() {
    pixi run --as-is -e "$PYRITE_PIXI_ENV" python -m checks.gpu_algorithms.compare "$@"
}
gpu_compare combined quickstart --pairs 24 --rotate
gpu_compare standard quickstart --pairs 24 --rotate
gpu_compare fast quickstart --pairs 24 --rotate
gpu_compare standard --phase transport quickstart --pairs 24 --rotate
gpu_compare combined dense preview --pairs 24 --rotate
gpu_compare fast boundary dense hopg mos2 selection silicon --pairs 24 --rotate
gpu_compare standard band continuous dense early fine hopg late lines mos2 preview selection silicon tables tight wide-hopg wide-mos2 wide-silicon --pairs 24 --rotate
gpu_compare standard --phase transport compound early --pairs 24 --rotate
gpu_compare standard --phase streamed hopg --pairs 24 --rotate
for track in standard combined; do
    gpu_compare "$track" quickstart --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
done
export PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64 PYRITE_BREM_FP64_FUSED=auto
gpu_compare standard --phase transport quickstart --pairs 24 --rotate
for track in standard fast combined; do
    gpu_compare "$track" quickstart --pairs 8 --rotate
done
gpu_compare fast explicit --pairs 24 --rotate
gpu_compare standard smooth-silicon wide-silicon --pairs 24 --rotate
gpu_compare combined smooth-silicon wide-silicon --pairs 24 --rotate
gpu_compare continuum smooth-silicon wide-silicon wide-hopg --pairs 24 --rotate
gpu_compare combined dense preview --pairs 24 --rotate
gpu_compare fast dense --pairs 24 --rotate
gpu_compare standard axial-deep dense preview --pairs 24 --rotate
gpu_compare combined hopg mos2 silicon --pairs 24 --rotate
gpu_compare fast boundary hopg mos2 selection silicon --pairs 24 --rotate
gpu_compare standard axial axial-mixture band continuous hopg lines mos2 selection silicon tables --pairs 24 --rotate
gpu_compare standard --phase transport compound early --pairs 24 --rotate
gpu_compare combined smooth-mos2 wide-hopg wide-mos2 --pairs 24 --rotate
gpu_compare fast smooth-mos2 smooth-silicon wide-hopg wide-mos2 wide-silicon --pairs 24 --rotate
gpu_compare standard smooth-mos2 wide-hopg wide-mos2 --pairs 24 --rotate
gpu_compare continuum smooth-mos2 wide-mos2 --pairs 24 --rotate
```

### Earlier controls and sensitivity

For the original comparisons, use the same environment and
`gpu_compare` function on `80afaf719a25`. Leave the pool settings at
their defaults. The final comparison checks all of these scientific
digests again for the original seed.

```bash
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
gpu_compare standard lines continuous tables band
gpu_compare standard preview early late tight quickstart
gpu_compare standard hopg silicon mos2 dense selection fine
gpu_compare standard wide-hopg wide-silicon wide-mos2
gpu_compare standard --phase transport early quickstart compound
gpu_compare standard --phase streamed hopg
gpu_compare fast hopg silicon mos2 dense quickstart selection boundary
gpu_compare combined quickstart preview dense
gpu_compare repeatability explicit
gpu_compare standard --phase transport early --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
gpu_compare fast dense --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
export PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
gpu_compare standard axial axial-mixture axial-deep
gpu_compare standard lines continuous tables
gpu_compare standard band preview dense hopg silicon mos2 selection quickstart
gpu_compare standard --phase transport early quickstart compound
gpu_compare fast hopg silicon mos2 dense quickstart explicit selection boundary
gpu_compare combined quickstart preview dense hopg silicon mos2
gpu_compare fast hopg silicon mos2 dense --pairs 1 --seed-offsets 101 283 367 481 709 947 1297
export PYRITE_BREM_FP64_FUSED=auto
for track in standard fast combined continuum; do
    gpu_compare "$track" wide-hopg wide-silicon wide-mos2 smooth-silicon smooth-mos2
done
gpu_compare continuum wide-hopg wide-silicon wide-mos2 smooth-silicon smooth-mos2 --pairs 1 --seed-offsets 101 283
gpu_compare continuum wide-hopg wide-silicon wide-mos2 smooth-silicon smooth-mos2 --pairs 25
gpu_compare standard axial axial-mixture axial-deep --pairs 25
gpu_compare standard --phase transport quickstart --pairs 25
gpu_compare fast boundary explicit --pairs 25
for track in combined fast standard; do
    gpu_compare "$track" hopg silicon mos2 --pairs 25
done
if [ "$PYRITE_MC_BACKEND" = cuda ]; then
    # RTX 5080 only. Check the spread on short FP64 comparisons.
    gpu_compare fast explicit --pairs 100
    gpu_compare standard smooth-silicon wide-silicon --pairs 100
    gpu_compare combined smooth-silicon wide-silicon --pairs 100
    gpu_compare continuum smooth-silicon wide-silicon wide-hopg --pairs 100
fi
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
gpu_compare fast hopg selection --pairs 25
gpu_compare standard --phase transport quickstart --pairs 25
for track in combined fast standard; do
    gpu_compare "$track" dense quickstart --pairs 25
done
```

The driver emits one JSON object per `GPU_AUDIT` line. Each arm gets two
warmups. The first may populate the energy-grid cache. The second and
every measured call must agree within each arm. Pairs alternate
execution order, with five pairs by default. With `--rotate`, each group
of four pairs reverses its starting arm. Over eight pairs both arms get
each slot in the original eight-case release cycle. The two arms share
the same allocator policy. Each call includes host setup, GPU work and a final
synchronization. Output copies and hashing happen afterwards. A separate
call counts work and tracks CuPy pool allocations after releasing free
blocks. The pool excludes library workspaces and CPU memory. Process RSS
is the cumulative high-water mark for the worker. In that separate call
the driver also hashes every per-history contribution folded into each
stopping decision. Both arms must agree at every point, including on
retries that discard speculative work.

- `standard` restores earlier work on the **same build**. For adaptive
  transport the baseline keeps full launches, replays partial histories
  and completes photon directions per block. Scoring restores edge
  totals, unused output and tail buffers, dense potential tables, leading
  zero band weights and separate continuum searches for each incident
  row. Photon transport stages rates per ray. Axial propagation restores
  per-electron draws, mixture indices read on the host and fresh boolean
  gathers at each depth. The trial runs production code.
  Both scientific digests must match. The transport phase
  includes every segment column and the adaptive stopping record. Private
  timings and the adaptive wall clock are excluded. Escaping photons
  retain their infinite flight distance in the digest.
- `fast` compares the same case with `math="reproducible"` and `math="fast"`.
  Only the final line spectrum and, when sampled, the native and resampled
  continuum may change. Check the peak location, sign, integrated yield,
  relative L1 and errors in individual bins before detector broadening.
  The command fails on an unrequested backend, recovery, unstable result,
  changed continuum support or exceeded error limit.
- `continuum` holds line scoring in fast mode and disables continuum
  sampling in the reference. The four silicon and MoS₂ fixtures must
  score fewer cells. The wide graphite control must retain its full grid.
- `combined` pairs the earlier work in reproducible mode with the current
  fast path. It checks the same error limits as `fast`. Use these samples
  for total speedups. Multiplying the other ratios mixes separate runs.
- `repeatability explicit` measures the pre-existing FP32 explicit-window
  scatter separately. Its FP64 atomic additions can land in different
  orders. Each sample must use the scatter and bypass the fast scorer.
  Only `spec` may change, within $10^{-12}$ of peak and in relative L1
  against the first measured reference. These `GPU_REPEAT` records include
  the raw hashes and errors. They contribute no timing or parity claims.

Runs with `--seed-offsets` repeat the numerical and routing checks on
seven further seeds for line and transport comparisons and two for
the continuum. Single pairs on these seeds are excluded from speedups.

The [shared CPU fixtures](../cpu_algorithms/compare.py) pin materials,
seeds and grids. [Additional fixtures](workloads.py) cover an early freeze,
a late line stop, tight joint precision, coarse preview, narrow continuum
band, repeated versus continuous photon energies and static table storage.
The three wide cases use 4,096 histories and 3,857 continuum nodes
from 1 keV to the beam energy. Their separate work probe counts
positive nodes up to the kinetic energy in every covered row. The
FP32 baseline must search exactly twice as many brackets as the trial.
The two fine continuum grids have 16,385 nodes and 1,024 histories.

### Include energy-grid resolution

To reproduce the [CPU audit's coordinate-cache setting](../cpu_algorithms/README.md#measurement-notes),
run the same driver under the following wrapper. Keep both the read and
the write disabled. Each call measures the resonance population and
chooses the axis afresh. An ordinary case can reuse an earlier resolution.

```bash
function resolve_grid() {
    pixi run --as-is -e "$PYRITE_PIXI_ENV" python - "$@" <<'PY'
from unittest.mock import patch
from checks.gpu_algorithms.compare import main
from pyrite.montecarlo.runner import cxr_grid

with (
    patch.object(cxr_grid, "cached_coordinates", return_value=None),
    patch.object(cxr_grid, "store_coordinates", return_value=None),
):
    main()
PY
}
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
resolve_grid standard quickstart
resolve_grid fast quickstart
resolve_grid combined dense quickstart
export PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
resolve_grid combined dense quickstart
```

### Independent control on main

The [fixture file](workloads.py) can run from standard input on a pinned
deployment of `1c0bd98947ef`, the main revision with the CPU audit.
Include its contents in the job script's here-document or redirect the
file into the worker interpreter. Keep the same environment, precision,
working directory and preflight as above. The standalone command calls the
original runner directly. No code is installed into the old deployment.

```bash
# AUDIT_FIXTURES points to checks/gpu_algorithms/workloads.py from the
# measured build. Run in the unchanged main deployment.
function original_runs() {
    pixi run --as-is -e "$PYRITE_PIXI_ENV" python - "$@" < "${AUDIT_FIXTURES:?}"
}
export PYRITE_FP64=0 PYRITE_MC_TRANSPORT_PRECISION=mixed
original_runs --phase transport early quickstart compound
original_runs quickstart preview early late tight band
original_runs hopg silicon mos2 dense selection boundary fine
original_runs lines continuous tables
original_runs --phase streamed hopg
original_runs wide-hopg wide-silicon wide-mos2
export PYRITE_FP64=1 PYRITE_MC_TRANSPORT_PRECISION=fp64
original_runs --phase transport early quickstart compound
original_runs band preview dense hopg silicon mos2 selection boundary explicit
original_runs lines continuous tables
original_runs axial axial-mixture axial-deep
original_runs quickstart
original_runs wide-hopg wide-silicon wide-mos2 smooth-silicon smooth-mos2
```

Each `GPU_MAIN` row gives the scientific digest and three warm samples
after two warmups. Compare the digest with the standard production result
or the reproducible arm of a fast pair. Timings collected in separate
jobs are unpaired and can reflect differences in load or clock rate.

### Consecutive calls on separate revisions

The [64-case sweeps](data/series.jsonl) use the original code and
the two production modes in separate processes on the same GPU.
Run a block first on `1c0bd98947ef`, then on `948a95684fe1` with
reproducible and fast math in turn. Repeat in reverse order. The same
eight seeds cycle through each block. Warm each seed twice, release
free pool blocks, then start the 64 calls. Keep the pool between calls
so each implementation pays for its own releases and refills.

Use the mixed-precision worker environment above and set
`AUDIT_FIXTURES` to the measured build's `workloads.py`. Pass
`reproducible` on the original deployment, and either `reproducible` or
`fast` on the new deployment.

```bash
function run_block() {
    pixi run --as-is -e "$PYRITE_PIXI_ENV" python - "$1" <<'PY'
import os
import runpy
import sys
from time import perf_counter
from pyrite._backend import BACKEND
from pyrite.montecarlo.runner import oom

fixture = runpy.run_path(os.environ["AUDIT_FIXTURES"])
calls = []
for offset in (0, 101, 283, 367, 481, 709, 947, 1297):
    call, seed = fixture["workload"](
        "quickstart", phase="case", fast=sys.argv[1] == "fast", seed_offset=offset
    )
    for _ in range(2):
        digest = fixture["scientific_signature"](fixture["host_output"](call()))
    calls.append((call, seed, digest))
BACKEND.release_memory()
policy = oom._RESOURCE_POLICY
policy.cases_since_free = policy.pool_peak_bytes = 0
for call, seed, digest in calls * 8:
    BACKEND.synchronize()
    start = perf_counter()
    result = call()
    BACKEND.synchronize()
    elapsed_ms = (perf_counter() - start) * 1000
    assert digest == fixture["scientific_signature"](fixture["host_output"](result))
    del result
    print(seed, digest, elapsed_ms, policy.cases_since_free, policy.pool_peak_bytes)
PY
}
```
