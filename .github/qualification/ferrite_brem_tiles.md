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
