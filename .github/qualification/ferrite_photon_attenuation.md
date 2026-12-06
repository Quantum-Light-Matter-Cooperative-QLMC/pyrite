# Ferrite photon cross sections and attenuation (#1764)

PyRITE base `8a1b6474175d58dd069522f93d04353beb66203f`. Ferrite source
`061da137324ce077e2d108e1075ac501777c3e58`,
`crates/pyrite-materials/src/photon.rs`, the composition fold from
`crates/pyrite-materials/src/attenuation.rs` and the corresponding
`crates/pyrite-py/src/materials.rs` bindings.

## Production boundary

- Python decodes and checksums the packed EPDL table once, freezes the knot
  views and converts barns to Å². The five channels share an energy grid and
  use vectorized, right-sided searches. The elemental total materializes
  the five channel arrays on a miss and memoizes the ordered sum in a
  256-entry LRU keyed by element, grid shape and exact float64 grid bytes.
  A hit still pays for normalization, byte copy and hashing per element.
- The production mixture folds density times total in composition order.
  Homogeneous filter coefficients use this fold before conversion to
  mm⁻¹. Stack escape and spectrum consumers use its Å⁻¹ result. Accelerator
  callers transfer energies to CPU for evaluation and return coefficients
  to the input device. The attenuation accessor supplies no worker pool.
- The archived kernel reuses each channel's previous interval, uses a
  right-sided binary search on misses and fuses channel summation. Its
  binding copies knots and energies to detach from Python. Its mixture takes
  precomputed elemental rows, copies them at the boundary and reuses the
  first row for the result.
- The private port borrows the pinned C-contiguous knot views and normalized
  energy grid while holding the GIL. It moves each Rust output buffer into
  NumPy. One binding call evaluates an ordered elemental total or folds an
  entire composition directly into one output buffer. The fused mixture
  streams each element's total and retains the original multiplication and
  summation order. Inputs with a different dtype, layout or alignment incur
  a NumPy conversion. Each private call runs on one CPU thread.

## Qualification

Tests use the pinned EPDL SHA-256
`fcc2f00c5bb969e99bc84cac16762f13e939f071d585c433a5c0f420913fcfc9`.
They cover knots and adjacent representable values for H, O, Al, Si, Cu, Pb
and Fm, repeated absorption edges, channel thresholds, invalid and out-of-band
queries, scalar and empty grids, strided and Fortran-order arrays, and the
ordered sum for single and multiple elements. The installed-wheel tests require
all three bindings to come from the compiled extension in the wheel install
directory.

The contract is identical NaN masks and exact float64 bits for all other
outputs, including signed zeros. NaN payloads are outside the comparison.
Both paths use the same float64 subtraction, division, multiplication and
addition sequence with no fused multiply-add, so no tolerance is needed for
the coefficient. The filter and stack fixtures substitute the candidate at
the resolved composition boundary and require the same bits for the
resulting coefficient, filter transmission and layered escape.

## Paired CPU timings

Linux x86-64, Intel Core i7-13620H, Python 3.13.18 and NumPy 2.5.5. Release
`cp313-abi3-manylinux_2_34_x86_64` wheel built with locked Cargo, Rust 1.93.1
and maturin 1.16.0. Wheel SHA-256
`082c1285704843ea4b9f93ecdc4014a104090bf640a1c3938d0fd703a3225dd5`.

From the worktree with `FERRITE_SITE` set to the isolated wheel install:

```sh
PYTHONPATH="$FERRITE_SITE" PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 \
  NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  /usr/bin/time -v taskset -c 2 pixi run --locked python -u \
  .github/qualification/ferrite_photon_attenuation.py --profile
```

One logical CPU, no GPU. Seed 1764. Nine paired repeats, each processing 48
distinct grids in the same order on both arms. The first arm alternated
between repeats. Tables, module imports and fixture generation were warmed
before measurement. The miss arm cleared the production memo before each
repeat and the hit arm primed it with the same grids. The candidate evaluated
each grid on each call. Timing covers the Python wrapper, conversion, copies,
memo work where applicable and the complete result. The strided fixture
includes conversion from float32 to aligned contiguous float64. The complete
paired process, including setup and profiling, took 20.18 s and peaked at
89,160 KiB RSS.

| Workload | Production memo | NumPy median [min, max] µs/call | Ferrite median [min, max] µs/call | Median paired NumPy/Ferrite |
|---|---|---|---|---|
| Cu channels, 4,096 sorted f64 | none | 351.99 [344.79, 363.85] | 81.43 [78.96, 86.15] | 4.39× |
| Cu total, 4,096 sorted f64 | miss | 407.85 [393.32, 423.86] | 67.44 [65.17, 72.92] | 6.07× |
| Cu total, 4,096 sorted f64 | hit | 42.06 [40.20, 43.15] | 67.72 [65.82, 70.12] | 0.62× |
| Al/O, 4,096 sorted f64 | miss | 850.56 [802.90, 863.77] | 134.42 [130.66, 139.03] | 6.25× |
| Al/O, 4,096 sorted f64 | hit | 94.97 [83.40, 100.69] | 136.90 [130.87, 148.32] | 0.69× |
| Si/O/B, 128×128 shuffled strided f32 | miss | 13,504.84 [12,957.10, 17,970.40] | 2,724.36 [2,546.89, 4,500.07] | 4.92× |
| Si/O/B, 128×128 shuffled strided f32 | hit | 638.52 [509.46, 782.25] | 3,109.90 [2,663.00, 3,875.09] | 0.20× |

The timing fixtures yielded 2,162,688 byte-equal values with zero maximum
absolute error. Both mixtures yielded zero maximum absolute error in
Beer–Lambert transmission through 0.1 mm. In the separate 48-call profile for
the shuffled mixture, NumPy spent 0.868 of 0.981 s in interpolation, including
0.623 s in `searchsorted`. Ferrite spent 0.136 of 0.139 s in the compiled
binding and about 0.001 s converting the input. Profiling records the
binding as one C call.

## Disposition

Keep the port as a private CPU qualification path. Memo hits beat the
uncached candidate in every measured reuse regime. Production adoption
requires a separate comparison at the existing cache boundary and on a
full caller workload. GIL release and multi-thread scheduling are deferred,
along with GPU dispatch, photon events, table generation, CXR gather and
segment geometry. The installed-wheel check is registered on Linux x86-64
and macOS arm64. The local run covered Linux.
