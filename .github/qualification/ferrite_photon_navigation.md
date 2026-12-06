# Ferrite photon navigation qualification

Archive `061da137324ce077e2d108e1075ac501777c3e58`, from
`crates/pyrite-transport/src/photon_navigation.rs` and the matching
`crates/pyrite-py/src/photon.rs` bindings. PyRITE base
`8a1b6474175d58dd069522f93d04353beb66203f`.

## Contract audit

The CPU photon history queue batches one active generation in
`photon_histories._flight`. It constructs rays, energies and two draws per
photon, calls `scene_first_interactions`, then computes collision masks and
positions. The scene caller validates rays and layer metadata, clips one
stack batch and one batch per oriented box, and concatenates interval
matrices. Per-composition EPDL coefficients, total-rate reduction,
`log1p` conversion, and channel and element selection stay in NumPy.
The fetched table is cached. Interpolated rates and interval matrices are
computed each call.

The archive owns extra ray and layer validation, an arm64 OpenBLAS-specific
FMA emulation for the box frame, and a platform-libm `log1p`. A transform
rounding difference can change the parallel-face branch. A depth rounding
difference can move an exact-threshold collision between regions. The
qualification uses the live NumPy frame transform, totals and draws on
both arms. It ports the half-open axis clip and stable optical-depth
inversion. Python also keeps ownership of EPDL, channel choice, RNG,
history scheduling and GPU dispatch. The switch is private and off by
default. Extended-precision clipping and inversion use the existing
NumPy implementation.

The NumPy clip broadcasts across rays and regions axis by axis and
allocates temporary arrays for the plane distances, masks and extrema.
The Rust clip combines those operations in one serial pass and writes two
row-major output arrays directly. NumPy inversion materializes depths,
order, gathered depths and cumulative depth. Rust reuses row-order
scratch, accumulates in the same order and stops at the first strict
crossing. Calls borrow aligned C-order arrays while holding the GIL.
The archived bindings copied inputs into buffers before detaching.
This port transfers its output vectors to NumPy. Boundary setup converts
scalar faces to one-element arrays and packs incompatible layouts. The
box transform, column copies, and scene concatenation are shared.
The 16,384-ray strided case copies 786,432 bytes at the layer clip for
the two ray buffers. No thread pool or additional cache is used.

## Local parity

The focused CI pair starts with `tests/montecarlo/transport/test_photon_navigation.py`.
It ran locally with 29 passes and three native-only skips after confirming
the extension was absent, and 32 passes with the installed release wheel
forced. The neighboring photon scene and history modules also passed in
both modes. Formatting, Clippy with warnings denied, and all 32 locked
Rust tests passed. The matrix schedules the same checks on Linux x86-64 and
macOS arm64 and checks the extension loader, install path and compiled
symbols. Hosted execution remains pending.

Coverage includes parallel lower/upper faces, a corner graze, rotated
boxes, inside and empty batches, zero-rate regions, reversed encounter
order, vacuum gaps, touching regions, exact exhaustion, and the two
adjacent float64 optical depths. The CPU flight fixture compares region,
element and channel IDs, masks, distances and collision positions.
The benchmark observed zero differing bits in every compared endpoint,
mask, ID, distance and position. Tests use exact numeric comparisons.
The edge fixture permits either sign of a zero interval endpoint because
NumPy SIMD min/max can select either equal operand. No nonzero tolerance
is used for the cross-backend comparisons.

## Local paired timing

Linux x86-64 on an Intel Core i7-13620H with CPU affinity 2, CPython
3.13.18, NumPy 2.5.5, OpenBLAS 0.3.34, Rust 1.93.1 and Maturin 1.16.0.
Release `cp313-abi3-linux_x86_64` wheel, ABI 1. SHA-256
`8327d5d42a6478b6035b4639108e158fb68b75dff032a4e7e890f4f264b9231f`.
Cargo lock SHA-256
`1b00308ce681965137879e2c6bad67f3ab0b069001eb1119fbdd74f3e7376ce8`.
Pixi lock SHA-256
`95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206`.

The seed-1770 fixture uses 20–60 keV forward rays, a finite three-layer
stack with vacuum and mixed material, and two rotated downstream boxes.
The two large layouts use the same values. The 32-ray and 16,384-ray
batches had 3 and 396 material hits. Each comparison used nine
paired samples in alternating arm order, at 70 and 7 calls per sample,
respectively. Both arms were parity-checked and warmed before measurement.
Shared table setup took 29.13 ms and fixture setup took 0.51, 2.46 and
3.12 ms in table order. Peak process RSS was 172.4 MiB for the two-arm
probe.

Medians and ranges are in µs per call. Geometry includes both validated
ray wrappers. Scene includes the host first-interaction caller through
channel selection. Both include validation, allocation and any packing.
Paired speedups are the median and range of the per-sample NumPy/Ferrite
ratio.

| Batch | Path | NumPy median [min, max] | Ferrite median [min, max] | Paired speedup |
| --- | --- | ---: | ---: | ---: |
| 32 C | Geometry | 355.0 [321.7, 375.0] | 211.5 [198.6, 223.0] | 1.66× [1.51, 1.80] |
| 32 C | Scene | 1,381.8 [1,375.9, 1,418.8] | 1,177.6 [1,169.6, 1,214.3] | 1.17× [1.15, 1.21] |
| 16,384 C | Geometry | 6,726.9 [6,706.8, 6,776.0] | 5,223.7 [5,168.2, 5,254.8] | 1.29× [1.28, 1.30] |
| 16,384 C | Scene | 42,046.1 [40,510.2, 43,242.8] | 35,964.8 [34,703.4, 40,255.0] | 1.16× [1.04, 1.22] |
| 16,384 strided | Geometry | 8,136.8 [7,938.7, 8,652.3] | 6,661.4 [6,349.1, 6,942.2] | 1.23× [1.19, 1.27] |
| 16,384 strided | Scene | 41,900.9 [40,722.4, 55,317.8] | 34,838.8 [34,208.4, 45,149.0] | 1.22× [1.08, 1.24] |

A separate `cProfile` probe used 20 warmed calls per arm on the contiguous
large batch. Coefficient construction took 0.491 s cumulative in NumPy and
0.505 s with Ferrite, including 0.419 and 0.433 s in interpolation.
The NumPy clip spent 0.104 s cumulative and 0.101 s exclusive. The Ferrite
host clip spent 0.072 s cumulative, with 0.065 s in the compiled binding.
NumPy inversion spent 0.091 s cumulative and 0.046 s exclusive. The
Ferrite inversion binding spent 0.019 s. Keep this slice opt-in.
These timings cover the first-flight host call, with no inference about
full history speedups.

Run from a checkout with its locked environment, fetched EPDL table and
the installed Ferrite wheel in `scratch/1770/site`.

```bash
export PYTHONPATH="$PWD/scratch/1770/site"
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1
export NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
taskset -c 2 pixi run --locked python .github/qualification/ferrite_photon_navigation.py
```
