# Ferrite BremsLib output tiles at a four-core budget

[#1794](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1794)
compares the serial and tiled paths in the same Ferrite build against the
existing Numba scorer. The prototype in
[`bf0adb372`](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/commit/bf0adb372626daf0707075bdccbddcc643b145e8)
retains each bin's summation order. The production caller remains
`mc_brem_spectrum`.

## Reproduction

PyRITE `acc3f7ff57982abf770e317a351ba9152df2c59e`, Linux x86-64
7.0.0-44-generic, Intel Core i7-13620H, CPython 3.13.18, NumPy 2.5.5 and Numba
0.68.1. The batch-8 release ABI3 wheel SHA-256 was
`62966c5ad24b9110755d8ad9f28beb9e89cc2205bff62d1f6fa1ec3fc13bdc98`.
The locked Pixi manifest's lock SHA-256 was
`95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206`.

Build and install the optional wheel into a separate directory as in
[the hosted Ferrite workflow](../workflows/ferrite.yml). Run from the
worktree root with the resulting `wheel_site` set.

```sh
export PYTHONPATH=".:${wheel_site}" PYRITE_MC_BACKEND=cpu
export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export NUMBA_CACHE_DIR="$(mktemp -d)"
probe=.github/qualification/ferrite_brem_tiles.py
flock /tmp/pyrite-local-pinned-timing.lock taskset -c 0,2,8,10 \
  pixi run --locked python -u "$probe" --budget 4 --callers 1 --repeats 18 \
  --shape 64 32 --shape 256 128 --shape 1024 128 --shape 256 512 --shape 1024 512
for callers in 2 4; do
  flock /tmp/pyrite-local-pinned-timing.lock taskset -c 0,2,8,10 \
    pixi run --locked python -u "$probe" --budget 4 --callers "$callers" --repeats 18
done
```

Each arm scored the same seeded (1794) transport-segment fixture over the
same grid, with two C/N BremsLib tables, two escape layers and 30 eV dielectric
plasma energy. Case sizes are input segment counts and photon bins. Layer
crossings can increase the number of staged rows, captured as `block_rows`.
The band path additionally applies weights at the same photon nodes. The
fixture uses synthetic tables and representative paths through the production
scoring entry point.

Each arm had four allocated cores, one hardware thread per core. Two
callers received two disjoint cores each and four callers received one each.
Numba and tiled Ferrite used the per-caller allocation as their maximum
width. Serial Ferrite used width one. On the four-caller arm the two native
labels are width-one repeats that show residual measurement variability.

Each worker reported first score and launch time, then completed three
unrecorded warm-up rounds per phase. The 18 recorded rounds balanced all six
arm orders. Complete scoring includes segment and photon preparation through
returned output. Its row-staging timer covers `_staged_rows`. The kernel
phase reuses arguments captured from the same caller and zeros previously
written output before timing. Batch wall includes child dispatch and
collection. Core-seconds are summed process CPU time inside the calls,
including scoped Rust threads. Peak RSS is the per-worker high-water mark
through startup and warm caller timing, sampled before kernel capture
retains inputs. A second high-water mark after the kernel phase is present
in the raw samples. Shared libraries can contribute to each worker's RSS.
The first-score samples use a private compiler-cache directory per case,
arm, width and caller. Filesystem page caches were already warm. Where those
directories were reused, the first score can load cached Numba code.

## Parity

Both hosted installed-wheel parity steps for #1799 passed on
[Linux x86-64](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/47702473761/job/146249413396)
and
[macOS arm64](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/actions/runs/47702473761/job/146249413836).
They force the native binding, compare support and scores at
`128 * eps(float64)` relative tolerance with zero absolute tolerance, and
require byte agreement across native widths and split versus combined
blocks. The fixture exercises prefilled output, layered transmission,
unordered and empty nodes, and support edges. The macOS job subsequently
failed its separate lattice-share parity step. The BremsLib step passed.

## First fixed-budget pass

CPUs 0, 2, 8 and 10 are four distinct performance cores. The table entries
are median batch wall milliseconds with measured CPU milliseconds in
parentheses, first for the complete caller and then for the prepared
kernel. Paired speedup is serial divided by tiled complete-caller wall time
within a round, reported as median [minimum–maximum]. CPU milliseconds
divided by 1,000 give core-seconds per batch.

### One caller

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 0.93 (0.83) / 0.22 (0.18) | 0.91 (0.73) / 0.18 (0.10) | 0.88 (0.72) / 0.22 (0.10) | 1.00 [0.81–1.34] |
| 64 × 32 | band | 0.90 (0.87) / 0.06 (0.09) | 0.92 (0.72) / 0.08 (0.05) | 1.19 (1.17) / 0.13 (0.14) | 0.85 [0.53–1.32] |
| 256 × 128 | spectrum | 1.60 (1.90) / 0.50 (0.95) | 1.99 (1.77) / 0.93 (0.83) | 1.79 (1.99) / 0.59 (0.54) | 1.11 [0.91–1.24] |
| 256 × 128 | band | 1.50 (2.18) / 0.41 (1.02) | 1.90 (1.71) / 0.85 (0.80) | 1.56 (2.15) / 0.44 (0.90) | 1.18 [1.00–1.84] |
| 1,024 × 128 | spectrum | 4.57 (6.76) / 3.24 (4.74) | 5.68 (5.35) / 5.77 (5.54) | 4.42 (5.64) / 3.34 (5.03) | 1.37 [0.97–1.57] |
| 1,024 × 128 | band | 5.07 (8.42) / 2.06 (4.65) | 8.46 (7.47) / 3.77 (3.52) | 4.78 (7.54) / 2.90 (5.13) | 1.58 [1.06–3.10] |
| 256 × 512 | spectrum | 2.95 (4.13) / 1.69 (3.06) | 4.24 (4.00) / 2.89 (2.70) | 3.57 (4.19) / 2.28 (2.94) | 1.18 [1.03–1.50] |
| 256 × 512 | band | 3.91 (7.15) / 4.68 (8.45) | 5.94 (5.43) / 7.21 (6.86) | 4.12 (6.02) / 5.24 (7.39) | 1.63 [0.77–2.57] |
| 1,024 × 512 | spectrum | 5.72 (13.36) / 3.36 (10.53) | 13.54 (13.22) / 10.79 (10.46) | 7.12 (13.20) / 3.34 (10.89) | 1.81 [1.21–2.72] |
| 1,024 × 512 | band | 9.67 (16.99) / 8.39 (16.51) | 14.86 (14.62) / 12.97 (12.67) | 8.79 (14.69) / 9.21 (16.78) | 1.71 [1.26–1.92] |

### Two callers

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 1.35 (2.08) / 0.21 (0.22) | 1.27 (1.84) / 0.19 (0.17) | 1.38 (1.93) / 0.20 (0.24) | 1.00 [0.61–1.62] |
| 64 × 32 | band | 1.52 (2.36) / 0.20 (0.32) | 1.34 (2.09) / 0.24 (0.25) | 1.46 (2.25) / 0.25 (0.36) | 0.92 [0.66–1.27] |
| 1,024 × 512 | spectrum | 11.75 (30.73) / 10.37 (33.78) | 17.02 (31.77) / 17.82 (34.10) | 12.08 (32.48) / 11.29 (34.23) | 1.48 [0.86–1.89] |
| 1,024 × 512 | band | 19.05 (49.62) / 17.14 (45.09) | 18.52 (36.08) / 19.09 (33.23) | 16.86 (40.85) / 20.76 (58.00) | 1.72 [0.96–1.91] |

### Four callers

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 1.38 (4.04) / 0.22 (0.36) | 1.26 (3.79) / 0.20 (0.38) | 1.34 (3.83) / 0.23 (0.37) | 0.95 [0.63–2.89] |
| 64 × 32 | band | 1.67 (4.73) / 0.27 (0.42) | 1.70 (4.56) / 0.23 (0.34) | 1.68 (4.59) / 0.22 (0.35) | 0.95 [0.58–3.10] |
| 1,024 × 512 | spectrum | 33.32 (68.62) / 26.09 (55.60) | 32.54 (70.34) / 25.44 (54.81) | 32.48 (67.12) / 25.30 (55.70) | 1.02 [0.88–1.59] |
| 1,024 × 512 | band | 21.05 (74.56) / 19.40 (68.24) | 24.36 (69.01) / 16.66 (58.75) | 27.31 (70.01) / 18.32 (58.38) | 1.00 [0.63–1.18] |

### Setup and memory

For the one-caller 1,024 × 512 cases, median warm row staging ranged
from 0.73 to 0.84 ms across arms and modes. The first complete spectrum
scores took 1,879 ms for Numba, 29 ms for serial Ferrite and 34 ms for
tiled Ferrite. The first band scores took 2,371, 32 and 26 ms,
respectively. Imports plus synthetic fixture construction separately took
1.05–1.41 s across these six workers.

The one-caller large spectrum worker peaks were 251.1 MiB for Numba,
214.1 MiB for serial Ferrite and 214.4 MiB for tiled Ferrite. The band
worker peaks were 253.3, 214.5 and 214.6 MiB, respectively. Across the four
concurrent large-band workers, sums of individual high-water marks were
about 1,013 MiB, 845 MiB and 857 MiB, respectively. Individual high-water
marks can occur at different times, so these sums bound the simultaneous
sum of RSS from above.

The first pass observed host activity on the allocated cores and their
SMT siblings. The large two-caller band timing, for example, accumulated
1.70 sibling CPU-seconds during its 1.08-second caller measurement window.
The one-caller large spectrum and band cases still won all 18 paired
complete-caller samples against serial Ferrite in that pass. The four-caller
width-one controls show that concurrent batches also vary when the
native configurations are identical.

## Guarded repeat

The efficiency-core control (CPUs 12–15) stayed busy and produced no scored
samples. Before repeating on the performance cores, the guard required at
most 10% busy time over a three-second `/proc/stat` sample on each selected
CPU and on each of its SMT siblings. The sixth interval met that cutoff,
with a maximum of 9.6%. Warm timings still used shared CPU cores.
The one-caller large spectrum and band caller windows accumulated 0.06 and
0.11 sibling CPU-seconds over 0.45 and 0.57 seconds, respectively.
The two-caller large band recorded 0.04 sibling CPU-seconds over 0.62
seconds. Sibling load returned in the four-caller spectrum window, which
recorded 0.97 sibling CPU-seconds over 1.08 seconds. Per-CPU busy ticks in the archive provide the same check for each
caller and kernel window.

To repeat this pass, reuse the compiler-cache root and the same commands
above after the idle check. The one-caller repeat used 64 × 32, 256 × 128,
and 1,024 × 512. The two- and four-caller commands were identical to the
first pass.

### One caller

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 1.08 (0.99) / 0.11 (0.14) | 1.12 (0.89) / 0.15 (0.10) | 1.14 (0.90) / 0.14 (0.10) | 0.98 [0.80–1.64] |
| 64 × 32 | band | 0.95 (0.91) / 0.05 (0.08) | 0.99 (0.78) / 0.09 (0.06) | 1.20 (1.25) / 0.13 (0.17) | 0.82 [0.57–1.29] |
| 256 × 128 | spectrum | 1.67 (2.11) / 0.64 (1.02) | 2.08 (1.87) / 1.06 (0.90) | 1.93 (2.16) / 0.73 (0.59) | 1.11 [0.78–1.38] |
| 256 × 128 | band | 1.55 (2.27) / 0.49 (1.38) | 1.94 (1.76) / 1.02 (0.90) | 1.66 (2.24) / 0.65 (1.07) | 1.19 [1.05–1.80] |
| 1,024 × 512 | spectrum | 5.31 (12.90) / 3.70 (11.49) | 13.26 (12.69) / 11.71 (11.38) | 5.65 (12.94) / 3.85 (11.86) | 2.34 [1.53–2.88] |
| 1,024 × 512 | band | 7.26 (18.20) / 4.78 (16.99) | 15.62 (15.27) / 13.95 (13.63) | 6.58 (15.99) / 7.02 (16.63) | 2.40 [0.98–3.19] |

### Two callers

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 1.11 (1.68) / 0.25 (0.23) | 1.11 (1.67) / 0.24 (0.22) | 1.07 (1.64) / 0.25 (0.22) | 1.02 [0.71–1.94] |
| 64 × 32 | band | 0.97 (1.66) / 0.10 (0.13) | 0.97 (1.57) / 0.11 (0.13) | 1.14 (1.92) / 0.16 (0.26) | 0.86 [0.72–1.52] |
| 1,024 × 512 | spectrum | 7.75 (23.15) / 6.09 (20.38) | 12.07 (23.34) / 10.65 (20.57) | 7.72 (23.55) / 6.07 (20.73) | 1.54 [0.94–1.94] |
| 1,024 × 512 | band | 9.80 (33.84) / 8.49 (32.04) | 14.73 (28.45) / 13.49 (26.42) | 8.89 (28.78) / 7.55 (26.73) | 1.68 [1.00–1.83] |

### Four callers

| Input rows × bins | Mode | Numba caller / kernel | Serial caller / kernel | Tiled caller / kernel | Paired caller speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| 64 × 32 | spectrum | 1.53 (4.24) / 0.35 (0.55) | 1.30 (4.05) / 0.35 (0.52) | 1.41 (4.10) / 0.32 (0.52) | 0.93 [0.51–1.53] |
| 64 × 32 | band | 1.81 (5.59) / 0.25 (0.45) | 1.84 (5.46) / 0.23 (0.37) | 1.77 (5.47) / 0.22 (0.37) | 0.98 [0.51–1.83] |
| 1,024 × 512 | spectrum | 21.51 (59.73) / 19.21 (51.51) | 21.17 (60.27) / 19.12 (51.39) | 21.38 (60.17) / 18.74 (51.66) | 1.00 [0.57–1.25] |
| 1,024 × 512 | band | 22.15 (75.38) / 27.82 (96.20) | 18.93 (64.27) / 21.05 (76.74) | 18.78 (61.91) / 21.22 (77.23) | 1.02 [0.79–1.59] |

## Dispatch decision

Keep the existing defaults and the explicit tile opt-in. For an existing
native caller, the 64 × 32 band case favored inline scoring, while the
256 × 128 band improved with tiling in both one-caller passes. This
brackets the serial crossover on this fixture, but the intermediate shapes
and limited CPU coverage do not justify a portable row-by-bin heuristic.

The 1,024 × 512 band is the strongest explicit opt-in candidate. In the
guarded repeat, tiled Ferrite cut one-caller median wall from 15.62 ms to
6.58 ms and increased batch CPU from 0.0153 to 0.0160 core-seconds against
serial Ferrite. Warm Numba took 7.26 ms and 0.0182 core-seconds. Tiling won
9 of 18 pairs against Numba in that repeat. For two callers with two cores
each, the tiled batch took 8.89 ms at 0.0288 core-seconds, compared with
14.73 ms at 0.0285 for serial Ferrite and 9.80 ms at 0.0338 for Numba.
Tiling won 14 of 18 guarded two-caller pairs against Numba and 15 of 18 in
the first pass. That supports trying the opt-in on comparable large band
calls with spare cores. Small bands paid thread overhead. For one large
spectrum caller, warm Numba had the lower median in both passes.

When outer work has one CPU per caller, retain width one. The four-caller
control cannot distinguish a tiling gain because both native arms are
inline. At 1,024 × 512 band, two width-two callers delivered about 225
scores/s in the guarded repeat and 119 in the first pass. Four width-one
serial callers delivered 211 and 164 scores/s, respectively. Throughput
reversed between passes, so keep outer concurrency under the caller’s
allocation policy.

The [compressed JSONL samples](ferrite_brem_tiles.jsonl.gz) contain all
paired timings, cold startup, caller and kernel high-water marks, input
block sizes, digests and host safeguards. All recorded caller outputs were
byte-identical across the three arms on this host. The raw timings and
digests cover all callers and cases in both passes; the benchmark checks
cross-backend agreement at the existing tolerance and exact native width
agreement on each run.

## Narrow photon-bin follow-up (#1862)

This follow-up reuses the [#1857 Si continuum fixture and timing method](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/d7f9b5cf4/.github/qualification/ferrite_brem_tiles.md#reusable-worker-follow-up-1857).
The 24-bin native spectrum previously had one 64-bin output tile in every
row block. This prototype scores batches of individual bins or contiguous
six-bin tiles with the existing scoped scheduler. Six bins yield exactly
four tasks on the primary 24-bin grid. The smaller tiles partition output
only, so each bin still visits rows and elements in their original order.
Both experiments use the same table and row staging as the 64-bin route.
Outputs wider than 64 bins use the existing 64-bin implementation. The
weighted-band route and public defaults use their existing code paths.

### Narrow-grid reproduction

PyRITE base `5b597b255dbe792e88392aeb874bee68b0275773`, prototype
`e595dd7a9`, Linux x86-64 7.0.0-44-generic, Intel Core i7-13620H,
CPython 3.13.18, NumPy 2.5.5, Numba 0.68.1, Rust 1.93.1 and
Maturin 1.16.0. The Pixi lock SHA-256 was
`6e523a32226a2c2065ef8f9ecea188fa8fb9b4292c7d23278bd12ed6c34757da`.
The installed release wheel SHA-256 was
`d77e26eac8d761c8be606c6c61d860ca423f3285949635ba2d669be3e3096494`.

Use the [same wheel setup](#reproduction), set `PYRITE_FP64=1`,
`PYRITE_MATH=reproducible` and `PYRITE_FFT_THREADS=1`, and select the
bundled catalog. Pin CPUs 0, 2, 8 and 10 for four physical cores and CPU 0
for one core on this host. Use the same shape arguments with
`--budget 1` on one core.

```sh
probe=.github/qualification/ferrite_brem_tiles.py
flock /tmp/pyrite-local-pinned-timing.lock taskset -c 0,2,8,10 \
  pixi run --locked python -u "$probe" --budget 4 --silicon-bins 24 --repeats 10
flock /tmp/pyrite-local-pinned-timing.lock taskset -c 0,2,8,10 \
  pixi run --locked python -u "$probe" --budget 4 --narrow-photon --repeats 20 \
  --shape 1024 16 --shape 1024 24 --shape 1024 32 --shape 1024 48 --shape 1024 256
```

The matched continuum-only run sends 64 primaries at 300 keV through
200 µm of Si at 5° with seed 1469, midpoint ELSEPA and coupled BremsLib.
All arms use native electron transport. The baseline varies only the
spectrum scorer. The 16- and 32-bin Si checks retain the same lower
and upper grid bounds. The synthetic spectra reuse the previous layered
C/N fixture and seed 1794, with 1,024 input segments and 800 eV–150 keV
grids. The 256-bin shape checks the wide-grid bypass.

Repeat the 24-bin four-core run with the same command. Substitute
`--silicon-bins 16` and `--silicon-bins 32` for the nearby Si runs.
For the synthetic repeats, retain 32 bins at one core and 32, 48 and
256 bins at four cores.

Caller and prepared-kernel timing run in separate phases after a first
call and three warm-up rounds. Complete caller scores run without
instrumentation. A separate diagnostic invocation records time in row
staging while capturing the exact prepared inputs used by the kernel
phase. Caller wall includes result collection through the probe pipe.
Process CPU includes native workers and caller peak RSS is the
process high-water mark before prepared inputs are retained. Results
compare same-round arms, with affinity and per-phase host activity in
the raw samples. The host shares the physical package with other work.

### Warm measurements

Times are milliseconds and reported as median [minimum, maximum].
Native columns labeled 1 and 6 denote the requested tile grain. On the
256-bin control both requests select the 64-bin path.

#### Si continuum

| Grid and budget | Fastest existing caller | Ferrite 64 | Ferrite 1 | Ferrite 6 | Wins 1 / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 bins, 1 core | Numba 385.10 [374.18, 461.69] | 392.50 [388.96, 436.96] | 410.13 [399.75, 447.65] | 396.81 [384.46, 408.61] | 1/10 / 2/10 |
| 24 bins, 4 cores | Numba 326.92 [308.22, 340.81] | 392.29 [383.40, 445.38] | 337.42 [326.02, 345.44] | 328.31 [312.84, 336.25] | 2/10 / 3/10 |
| 24 bins, 4 cores, repeat | Numba 322.44 [313.31, 337.09] | 390.79 [379.80, 408.71] | 345.65 [332.82, 358.12] | 333.35 [324.47, 376.52] | 0/10 / 0/10 |
| 16 bins, 4 cores | Numba 314.39 [304.50, 326.02] | 365.12 [354.60, 388.10] | 327.11 [322.24, 370.93] | 314.51 [309.92, 331.85] | 0/10 / 2/10 |
| 32 bins, 4 cores | Numba 335.82 [321.06, 373.61] | 431.16 [407.11, 487.44] | 340.32 [323.81, 575.86] | 354.47 [332.60, 513.64] | 3/10 / 2/10 |

| Grid and budget | Fastest existing prepared kernel | Ferrite 64 | Ferrite 1 | Ferrite 6 |
| --- | ---: | ---: | ---: | ---: |
| 24 bins, 1 core | Numba 90.09 [89.32, 91.78] | 105.52 [104.37, 129.82] | 117.76 [116.47, 123.07] | 100.68 [99.77, 103.23] |
| 24 bins, 4 cores | Numba 32.74 [30.90, 33.21] | 108.04 [102.48, 112.02] | 44.57 [42.91, 45.32] | 34.32 [32.95, 40.43] |
| 24 bins, 4 cores, repeat | Numba 33.87 [32.75, 49.86] | 112.22 [111.37, 195.52] | 45.86 [45.23, 80.84] | 32.50 [32.02, 55.81] |
| 16 bins, 4 cores | Numba 23.10 [21.61, 25.13] | 78.47 [77.05, 79.54] | 40.31 [39.46, 43.11] | 36.81 [35.10, 37.92] |
| 32 bins, 4 cores | Numba 40.68 [39.04, 43.25] | 133.06 [129.69, 144.31] | 47.63 [45.88, 58.00] | 52.38 [50.42, 53.57] |

#### Synthetic layered spectrum

| Grid and budget | Fastest existing caller | Ferrite 64 | Ferrite 1 | Ferrite 6 | Wins 1 / 6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 bins, 1 core | Numba 1.97 [1.89, 2.21] | 2.18 [2.02, 2.39] | 2.13 [1.88, 2.28] | 1.98 [1.93, 2.20] | 5/20 / 6/20 |
| 24 bins, 1 core | Numba 2.26 [2.09, 2.55] | 2.42 [2.23, 2.61] | 2.52 [2.32, 2.70] | 2.31 [2.13, 2.55] | 2/20 / 7/20 |
| 32 bins, 1 core | Numba 2.64 [2.47, 2.81] | 2.70 [2.51, 2.83] | 2.95 [2.81, 3.08] | 2.60 [2.54, 2.74] | 1/20 / 11/20 |
| 48 bins, 1 core | Ferrite 64 2.96 [2.86, 3.24] | 2.96 [2.86, 3.24] | 3.64 [3.53, 3.93] | 3.00 [2.88, 3.35] | 0/20 / 6/20 |
| 256 bins, 1 core | Numba 5.92 [5.75, 6.41] | 6.19 [6.03, 7.02] | 6.19 [6.01, 6.43] | 6.19 [6.04, 6.97] | 1/20 / 0/20 |
| 16 bins, 4 cores | Numba 1.64 [1.49, 1.91] | 2.00 [1.91, 2.27] | 1.90 [1.70, 2.91] | 1.76 [1.60, 2.04] | 1/20 / 4/20 |
| 24 bins, 4 cores | Numba 1.66 [1.46, 1.92] | 2.22 [2.07, 2.72] | 1.87 [1.67, 2.40] | 1.83 [1.64, 2.20] | 1/20 / 2/20 |
| 32 bins, 4 cores | Numba 1.85 [1.58, 2.07] | 2.41 [2.31, 2.60] | 1.91 [1.65, 2.47] | 1.77 [1.67, 2.10] | 7/20 / 11/20 |
| 48 bins, 4 cores | Numba 1.89 [1.77, 2.28] | 2.72 [2.56, 2.90] | 1.95 [1.83, 2.11] | 1.81 [1.65, 2.18] | 8/20 / 16/20 |
| 256 bins, 4 cores | Numba 2.86 [2.57, 3.61] | 2.91 [2.61, 4.61] | 2.84 [2.59, 3.78] | 2.79 [2.61, 3.69] | 11/20 / 14/20 |
| 32 bins, 1 core, repeat | Numba 2.46 [2.40, 2.78] | 2.54 [2.46, 2.91] | 2.83 [2.71, 3.08] | 2.54 [2.42, 2.84] | 0/20 / 4/20 |
| 32 bins, 4 cores, repeat | Numba 1.85 [1.60, 2.74] | 2.40 [2.32, 2.74] | 1.94 [1.60, 2.78] | 1.80 [1.60, 2.68] | 7/20 / 12/20 |
| 48 bins, 4 cores, repeat | Numba 1.90 [1.73, 2.11] | 2.63 [2.58, 2.88] | 1.92 [1.77, 2.09] | 1.89 [1.76, 2.67] | 10/20 / 9/20 |
| 256 bins, 4 cores, repeat | Ferrite 64 2.64 [2.40, 3.20] | 2.64 [2.40, 3.20] | 2.71 [2.39, 3.73] | 2.73 [2.54, 3.01] | 9/20 / 8/20 |

| Grid and budget | Fastest existing prepared kernel | Ferrite 64 | Ferrite 1 | Ferrite 6 |
| --- | ---: | ---: | ---: | ---: |
| 16 bins, 1 core | Numba 0.69 [0.66, 0.76] | 0.90 [0.84, 0.92] | 0.85 [0.80, 0.91] | 0.78 [0.76, 0.82] |
| 24 bins, 1 core | Numba 1.00 [0.96, 1.07] | 1.15 [1.11, 1.20] | 1.22 [1.16, 1.29] | 1.06 [1.03, 1.10] |
| 32 bins, 1 core | Numba 1.34 [1.28, 1.40] | 1.38 [1.33, 1.45] | 1.65 [1.55, 1.70] | 1.32 [1.25, 1.36] |
| 48 bins, 1 core | Ferrite 64 1.67 [1.66, 1.69] | 1.67 [1.66, 1.69] | 2.38 [2.37, 2.41] | 1.71 [1.70, 1.73] |
| 256 bins, 1 core | Numba 4.69 [4.60, 4.90] | 4.94 [4.90, 5.07] | 4.95 [4.91, 5.09] | 4.93 [4.91, 5.07] |
| 16 bins, 4 cores | Numba 0.31 [0.22, 0.40] | 0.83 [0.78, 1.43] | 0.49 [0.42, 1.15] | 0.45 [0.43, 1.08] |
| 24 bins, 4 cores | Numba 0.34 [0.31, 0.49] | 1.05 [1.01, 1.12] | 0.53 [0.50, 1.29] | 0.42 [0.41, 0.60] |
| 32 bins, 4 cores | Numba 0.46 [0.40, 0.57] | 1.24 [1.19, 1.37] | 0.55 [0.48, 0.77] | 0.55 [0.53, 0.65] |
| 48 bins, 4 cores | Numba 0.56 [0.55, 0.66] | 1.52 [1.49, 1.57] | 0.68 [0.66, 0.83] | 0.50 [0.49, 0.56] |
| 256 bins, 4 cores | Ferrite 64 1.49 [1.38, 4.12] | 1.49 [1.38, 4.12] | 1.59 [1.44, 2.85] | 1.50 [1.41, 2.89] |
| 32 bins, 1 core, repeat | Numba 1.34 [1.28, 1.46] | 1.38 [1.30, 1.52] | 1.66 [1.55, 1.82] | 1.32 [1.26, 1.47] |
| 32 bins, 4 cores, repeat | Numba 0.52 [0.43, 1.50] | 1.22 [1.18, 1.25] | 0.55 [0.47, 1.47] | 0.54 [0.52, 0.56] |
| 48 bins, 4 cores, repeat | Numba 0.58 [0.55, 0.66] | 1.54 [1.48, 1.68] | 0.69 [0.67, 0.74] | 0.49 [0.47, 0.53] |
| 256 bins, 4 cores, repeat | Ferrite 64 1.54 [1.39, 1.78] | 1.54 [1.39, 1.78] | 1.52 [1.36, 1.65] | 1.52 [1.38, 1.61] |

### Interpretation and disposition

On the matched 24-bin Si fixture, six-bin work reduced the median
prepared Ferrite kernel from 108.04 to 34.32 ms and from 112.22 to
32.50 ms in the repeat. It cut whole-case wall against the existing
Ferrite scorer by 15–16% across the two four-core passes. Numba's
complete caller was 326.92 ms and 322.44 ms in those passes, compared
with 328.31 ms and 333.35 ms for six bins. The candidate won three of
twenty same-round comparisons with Numba. In the second pass, Numba
was faster on every round even though the six-bin median prepared
kernel was slightly faster.
Both candidates also trailed Numba on the 16- and 32-bin Si caller
medians. Six-bin partitioning used three tasks at those widths and
four tasks at 24 bins.

In the first four-core Si pass, median caller process CPU for Numba,
Ferrite 64, individual bins and six-bin tiles was 415.37, 391.97,
432.76 and 412.07 ms. Process RSS high-water marks were 585.1, 573.7,
575.6 and 574.4 MiB. The repeated pass recorded 526.7, 525.4, 525.1
and 525.2 MiB. Those timings and memory peaks include the same
native transport path. The single diagnostic capture per arm measures
row staging separately from the timed repetitions.

On one core, individual bins took 410.13 ms for the Si whole case
compared with 392.50 ms for 64 bins and 385.10 ms for Numba. The
48-bin synthetic case also regressed on one core from 2.96 to
3.64 ms against the existing 64-bin route. The four-core 48-bin
synthetic case favored six bins in 16 of 20 paired rounds initially,
then 9 of 20 in the repeat. At four cores and 32 synthetic bins,
the six-bin arm's paired median advantage over Numba was 3.3% and
0.8% in the independent passes, with overlapping ranges.

The 256-bin control kept the existing native grain and bitwise
output. On one core, all three native whole-caller medians were
6.19 ms. At four cores, the 64-bin medians were 2.91 and 2.64 ms
across two passes, compared with 2.79 and 2.73 ms for the six-bin
request. Caller CPU and peak RSS for all three native settings
were 6.01–6.14 ms and 215.2–215.5 MiB in the first pass. The warm
ranges overlapped and the ordering reversed across passes.

**Decision for #1862**. Keep the present caller selection and grain.
Finer tiles recovered most of the narrow Ferrite kernel gap, with
comparable peak memory. Neither experiment showed a repeatable
whole-case win against Numba on the matched Si fixture. The small
synthetic gains are workload-specific and the 48-bin result did
not repeat. The exploratory binding and evidence record the
comparison for reproduction.

The installed-wheel parity suite passed 21 tests. Coverage includes
additive prefills, support edges, split row blocks, ordered and
unordered grids, wide spectrum and weighted-band controls and
native widths 1, 2 and 4. All native arms matched bitwise, with
the existing FP64 tolerance against Numba. Each production Si run
reproduced 166,050 rows and the prior table hashes. On 24 bins,
all six result arrays also matched the #1857 archived digests.
[Raw JSONL samples](ferrite_brem_narrow.jsonl.gz) include repeat-level
wall and process CPU, prepared-kernel timings, first calls, staged
block shapes, result digests, and caller and kernel RSS. Local cache
and wheel import paths are placeholders.

## Reusable worker follow-up (#1857)

The experiment uses the process-wide Ferrite Rayon pool with the same output
chunks as the scoped implementation. An additional arm scores inline when
there are fewer than 4,096 estimated supported cells per usable lane. It
estimates support from up to 16 deterministic row samples for ordered
photons and uses the full row-by-bin count for unordered photons. One tile
or one lane already runs inline. The bindings expose the two candidates to
the qualification probe. Normal caller selection still uses the existing
scoped setting.

### Measurement

PyRITE base `6a9a25ce95552e3910e7071612c2f9cb796d81c9`, Linux x86-64
7.0.0-44-generic, Intel Core i7-13620H, CPython 3.13.18, NumPy 2.5.5,
Numba 0.68.1, Rust 1.93.1 and Maturin 1.16.0. The Pixi lock SHA-256 was
`6e523a32226a2c2065ef8f9ecea188fa8fb9b4292c7d23278bd12ed6c34757da`.
The pool-only wheel SHA-256 was
`7e1f077bfb65f61500021551f2b405a7e767bdcde59b64a95b6e270c0ba6fe05`.
The cutoff wheel SHA-256 was
`b84843081e7ac48b6d794d02e0f9820999afe47ad8b32749cd2f36ffabf32867`.

Use the [same fixture and wheel setup](#reproduction), with
`PYRITE_FP64=1`, `PYRITE_MATH=reproducible` and `PYRITE_FFT_THREADS=1`.
Pin one caller to CPU 0 or to CPUs 0, 2, 8 and 10, which are distinct
performance cores. Two concurrent callers split the latter allocation
into disjoint pairs. All arms are measured through the same scoring caller
and inputs. The sparse control shifts the nodes to 185–240 keV, where 787
of 528,384 cells have kinematic support. The dense controls use the
same previous 800 eV to 150 keV grid and seed 1794.

Pass `--pool` to the [worker reuse probe](ferrite_brem_workers.py) with the parameter sets below. Add
`--inline-cells-per-lane 4096` with the cutoff wheel for its repeated
four-core runs. Use an isolated install directory as in the earlier
workflow.

| Allocation | Probe arguments | Warm rounds |
| --- | --- | ---: |
| 1 or 4 cores, one caller | `--budget 1` or `--budget 4`, with `--shape 64 32 --shape 256 128 --shape 1024 512` | 16 |
| 4 cores, one caller, sparse | `--budget 4 --shape 1024 512 --sparse` | 16 |
| 4 cores, two callers | `--budget 4 --callers 2 --shape 64 32 --shape 1024 512` | 16 |
| 1 or 4 cores, whole case | `--budget 1` or `--budget 4`, with `--silicon` | 8 |
| 4 cores, cutoff passes | `--budget 4`, covering dense shapes above plus `--shape 1024 32`, sparse control, and two callers at 1,024 × 512 | 20 |

There are three unrecorded warm-up rounds per phase. Complete caller
timing, row staging with timers, and prepared kernel timing run in
separate phases. The kernel phase captures the exact inputs staged by
the normal caller and clears output before the measured interval.
Samples record batch wall and caller wall and process CPU time. The
sums of worker RSS high-water marks bound the simultaneous sum from above.
First scores can reuse on-disk caches, such as width-one controls
repeated across allocations. Affinity is fixed, with host activity on
the measured cores and their SMT siblings reported by phase.

In a fresh process, `--dispatch-units 8` exercises the same scheduler
and partition with no scoring. At four cores test the scoped setting and
`--dispatch-pool` separately. At one core the probe runs inline. The
first/warm-median times in microseconds were inline 9.9/0.30, scoped
290.3/54.39 and pooled 238.1/38.19. Warm ranges over 64 calls were
0.29–0.75, 51.36–155.27 and 34.22–117.08 µs, respectively. These calls
include the binding and a tiny output allocation.

### Whole-caller timings

Milliseconds, median [minimum, maximum]. The existing arm is the one
with the lowest median for that workload and allocation. Wins compare
the candidate and that arm within the same timing round.

| Allocation | Workload | Fastest existing | Pool | Pool wins |
| --- | --- | ---: | ---: | ---: |
| 1 core | 64 × 32 spectrum | Serial 0.72 [0.68, 0.92] | 0.73 [0.70, 0.78] | 9/16 |
| 1 core | 64 × 32 band | Scoped 0.67 [0.64, 0.72] | 0.67 [0.64, 0.71] | 5/16 |
| 1 core | 256 × 128 spectrum | Numba 1.86 [1.73, 2.01] | 1.90 [1.77, 6.24] | 6/16 |
| 1 core | 256 × 128 band | Serial 1.82 [1.73, 2.08] | 1.85 [1.73, 2.02] | 7/16 |
| 1 core | 1,024 × 512 spectrum | Numba 11.77 [11.21, 12.13] | 12.05 [11.69, 12.54] | 4/16 |
| 1 core | 1,024 × 512 band | Serial 15.03 [14.65, 20.49] | 15.17 [14.63, 21.63] | 5/16 |
| 4 cores | 64 × 32 spectrum | Numba 0.84 [0.71, 0.93] | 0.85 [0.79, 1.00] | 6/16 |
| 4 cores | 64 × 32 band | Numba 0.95 [0.73, 1.72] | 1.03 [0.88, 1.85] | 5/16 |
| 4 cores | 256 × 128 spectrum | Numba 1.50 [1.42, 2.39] | 1.72 [1.56, 2.75] | 3/16 |
| 4 cores | 256 × 128 band | Numba 1.46 [1.29, 2.18] | 1.42 [1.25, 1.76] | 8/16 |
| 4 cores | 1,024 × 512 spectrum | Numba 7.30 [6.40, 8.43] | 8.01 [6.84, 9.27] | 2/16 |
| 4 cores | 1,024 × 512 band | Scoped 5.13 [4.36, 10.76] | 5.46 [4.51, 8.52] | 7/16 |
| 4 cores, sparse | 1,024 × 512 spectrum | Numba 1.62 [1.42, 2.49] | 1.81 [1.61, 2.63] | 3/16 |
| 4 cores, sparse | 1,024 × 512 band | Numba 1.40 [1.19, 2.19] | 1.50 [1.24, 1.82] | 6/16 |
| 4 cores, 2 callers | 64 × 32 spectrum | Numba 0.81 [0.63, 1.76] | 0.77 [0.65, 1.56] | 12/16 |
| 4 cores, 2 callers | 64 × 32 band | Serial 0.79 [0.70, 1.77] | 0.92 [0.77, 1.75] | 4/16 |
| 4 cores, 2 callers | 1,024 × 512 spectrum | Scoped 7.37 [6.63, 12.68] | 7.60 [6.85, 8.69] | 9/16 |
| 4 cores, 2 callers | 1,024 × 512 band | Scoped 8.27 [7.52, 15.12] | 8.05 [7.50, 13.92] | 12/16 |
| 1 core | Si continuum | Numba 421.38 [414.71, 668.01] | 445.16 [432.32, 454.15] | 1/8 |
| 4 cores | Si continuum | Numba 345.40 [334.33, 401.05] | 441.31 [422.22, 489.81] | 0/8 |

| Allocation | Workload | Fastest existing | Pool | Pool + cutoff | Cutoff wins |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 cores, cutoff | 64 × 32 spectrum | Scoped 0.84 [0.76, 1.20] | 0.86 [0.70, 1.72] | 0.85 [0.74, 1.88] | 11/20 |
| 4 cores, cutoff | 64 × 32 band | Numba 0.78 [0.69, 1.00] | 0.90 [0.78, 1.95] | 0.81 [0.74, 1.16] | 7/20 |
| 4 cores, cutoff | 1,024 × 32 spectrum | Numba 2.22 [2.06, 3.02] | 2.99 [2.71, 3.95] | 3.07 [2.76, 4.03] | 1/20 |
| 4 cores, cutoff | 1,024 × 32 band | Scoped 1.68 [1.54, 2.72] | 1.78 [1.48, 2.35] | 1.82 [1.56, 2.97] | 7/20 |
| 4 cores, cutoff | 256 × 128 spectrum | Numba 1.22 [1.13, 2.33] | 1.37 [1.14, 1.84] | 1.33 [1.14, 1.65] | 10/20 |
| 4 cores, cutoff | 256 × 128 band | Numba 1.17 [0.94, 1.85] | 1.27 [1.00, 2.14] | 1.18 [0.96, 2.16] | 7/20 |
| 4 cores, cutoff | 1,024 × 512 spectrum | Numba 4.90 [3.99, 7.78] | 4.78 [3.84, 7.34] | 4.79 [3.94, 7.21] | 13/20 |
| 4 cores, cutoff | 1,024 × 512 band | Numba 7.39 [5.07, 10.46] | 5.66 [4.32, 8.57] | 5.57 [4.54, 11.93] | 16/20 |
| 4 cores, cutoff, sparse | 1,024 × 512 spectrum | Numba 1.28 [1.12, 1.51] | 1.47 [1.24, 2.15] | 1.41 [1.26, 1.64] | 4/20 |
| 4 cores, cutoff, sparse | 1,024 × 512 band | Serial 1.41 [1.21, 1.63] | 1.61 [1.31, 2.23] | 1.46 [1.26, 1.82] | 10/20 |
| 4 cores, 2 callers, cutoff | 1,024 × 512 spectrum | Numba 8.13 [6.80, 12.56] | 8.18 [7.30, 12.15] | 7.95 [6.89, 12.32] | 9/20 |
| 4 cores, 2 callers, cutoff | 1,024 × 512 band | Scoped 12.82 [7.33, 22.12] | 12.64 [7.42, 17.23] | 25.31 [15.57, 27.03] | 0/20 |
| 4 cores, cutoff repeat | 1,024 × 512 spectrum | Scoped 4.39 [3.83, 5.78] | 4.46 [3.71, 5.81] | 4.32 [3.93, 6.01] | 12/20 |
| 4 cores, cutoff repeat | 1,024 × 512 band | Scoped 4.77 [4.32, 10.99] | 4.71 [4.37, 7.60] | 8.73 [7.13, 8.97] | 2/20 |
| 4 cores, 2 callers, cutoff repeat | 1,024 × 512 spectrum | Numba 7.45 [6.43, 12.76] | 7.53 [6.62, 11.88] | 7.17 [6.65, 8.62] | 8/20 |
| 4 cores, 2 callers, cutoff repeat | 1,024 × 512 band | Scoped 7.49 [7.17, 12.48] | 7.46 [7.10, 14.06] | 7.57 [7.19, 9.25] | 8/20 |

### Attribution and decision

The small dense band's prepared kernel took 0.062 ms in Numba, 0.094 ms
inline in Ferrite, 0.126 ms with scoped threads, and 0.103 ms with the
pool on four cores. Median row staging was 0.165–0.188 ms across arms.
Pooling reduced scheduling overhead and retained a gap to the Numba
kernel. The support-aware cutoff reduced the pool caller median from
0.90 to 0.81 ms on this shape and from 1.61 to 1.46 ms on the sparse
wide band. Both shapes selected inline scoring. The 32-bin spectrum
control had one tile, so it already bypassed either parallel scheduler.

The matched whole case is the prior 300 keV, 64-history Si continuum
fixture with a 200 µm slab at 5°, midpoint ELSEPA and coupled BremsLib,
seed 1469 and 24 continuum nodes. The same native transport ran in every
arm. The SBETHE input SHA-256 was
`cd239554bb6e823692ea4611d443df8684b4cace06006fc271a4168cb78c62d2`.
Every arm produced exactly 166,050 rows and identical result array bytes.
The three scoring blocks had 65,536, 65,536 and 34,978 rows. Numba's
narrow-spectrum path parallelizes over photon bins and visits the rows
of each cache block in order within each bin. Ferrite's 64-bin tile
gives each 24-bin spectrum block one native output task. The pool and
inline-cutoff experiments preserve that decomposition, so all Ferrite
arms score this case inline. For wide ordered spectra, both scorers
already divide the photon grid into 64-bin tiles.

At four cores, the prepared kernel took 36.4 ms for Numba and 109.9 ms
for the pool arm running inline. Median staging was 45.0 and 42.6 ms.
Whole-case process CPU was 446 and 438 ms and caller peak RSS was 582
and 572 MiB. At one core, prepared kernel medians were 94.7 and
112.3 ms. The one-core gap shows that the kernels differ in cost even
when both run on one core. Four cores gave Numba more bin-level
parallelism, while the native scheduler still had only one task.

The four-core dense 1,024 × 512 band provides the clearest case for
native parallelism. Against serial Ferrite, both parallel paths improved
caller wall. Against the fastest existing arm, the pool won one of three
one-caller passes by more than 2%. For two callers, pool and scoped
medians differed by 0.03–0.23 ms, with overlapping ranges in all three
passes. In the first two-caller pass, they used 27.3 and 27.2 ms of median
process CPU and had summed caller high-water marks of 431.1 and
431.5 MiB, respectively. The cutoff arm's large dense-band results varied even
though its support estimate selected the pool. Repeat runs recorded both
gains and losses against the fastest existing arm.

**Decision for #1857**. Keep the existing schedulers. The pool reduced
dispatch overhead, and the tested cutoff recovered overhead on small
and sparsely supported calls. Neither delivered a repeatable
whole-caller win against the fastest existing arm with comparable
memory. The opt-in research binding and probe retain the experiment
for reproduction.

The installed-wheel BremsLib parity suite passed 13 tests. It covers
native widths 1, 2 and 4, split and combined row blocks, exact native
output bytes, prefills, ordered, unordered and empty grids, and FP64
agreement with Numba at its existing tolerance. The qualification
probe also checked exact native output bytes and FP64 parity on every
case. The
[compressed JSONL samples](ferrite_brem_workers.jsonl.gz)
retain the paired wall and CPU timings, startup, row staging, cell
counts, peak memory, dispatch and output digests. Local cache and
wheel paths in the archive are placeholders.
