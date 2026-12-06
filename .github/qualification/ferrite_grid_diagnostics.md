# Ferrite energy-grid diagnostics (#1765)

The PyRITE reference is base `8a1b64741` (see the full SHA below).
The Ferrite source is `061da137324ce077e2d108e1075ac501777c3e58`,
`crates/pyrite-core/src/energy_grid.rs` and `crates/pyrite-py/src/grids.rs`.
Qualification is opt-in through `PYRITE_FERRITE_GRID_DIAGNOSTICS=1` on CPU.

## Boundary audit

- PyRITE's bandwidth path already batches coordinate, cumulative-sum and
  interpolation work across whole arrays in NumPy. The node grid is reused
  directly. Bin-mean midpoint geometry comes from the characteristic bin
  convention and gets rebuilt on each call. The intrinsic comparison bins both
  densities, then reconstructs reference cell masses for the split estimate.
- The archive accepts individual vectors, copies each binding input, detaches
  from Python, and runs serially. Its intrinsic comparison fuses both
  histograms with deviation and splits, reusing coordinates and the reference
  cell masses. It uses sequential cumulative sums, pairwise reductions and
  target-specific interpolation rounding. There is no persistent cache or
  internal worker scheduling in either diagnostic path.
- The port keeps the fusion and borrows aligned, contiguous float64 inputs.
  Node coordinates remain borrowed, and Rust transfers ownership of new array
  results to NumPy. Bin accumulation writes cumulative mass directly, then
  writes bin differences from successive interpolated values. Split estimates
  recompute only the addressed cell masses. Yield and centroid share a
  trapezoid workspace. Candidate-edge snapping stays in the current Python
  code, and the fused comparison takes its resulting edges.
- The convergence path uses trapezoidal yield and first moment with a centroid
  defined only for positive yield. The bandwidth path defines its centroid for
  any nonzero yield. Prominence, FWHM, detector response, Richardson acceptance,
  grid selection and encoding stay with their existing owners. The wheel
  accepts matching vectors for the private numerical boundary. Python retains
  its layout and broadcasting behavior for other inputs.

## Paired timings

Linux x86-64, Intel Core i7-13620H pinned to logical CPU 2, CPython 3.13.18,
NumPy 2.5.5, Rust/Cargo 1.93.1, Maturin 1.16.0 release CPython 3.13 ABI3
wheel built with the locked Rust manifest. CPU FP64, one thread per
Numba, OpenBLAS, OMP, MKL and vecLib budget. The deterministic fixtures use two
sinc-squared lines at 8047 and 8906 eV, a uniform 50–30000 eV reference,
a nonuniform 400–16000 eV candidate, 1200 fixed 25 eV histogram bins,
and 100 eV nominal intrinsic comparison bins. Setup and input allocation are
outside the timed calls. Each row uses five warm-up pairs and 21 alternating
pairs in the same process. There is no RNG. The paired process peaked at
185.0 MiB RSS.

```bash
pixi run --locked python -m build --wheel --outdir scratch/wheels native/ferrite
# Install the release wheel without dependencies into scratch/ferrite-site.
PYTHONPATH="$PWD/scratch/ferrite-site" PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 \
NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 taskset -c 2 pixi run --locked python \
  .github/qualification/ferrite_grid_diagnostics.py
```

The batch measures both source moments, candidate cells, the fused intrinsic
comparison, both fixed-edge mass histograms and their deviation through Python
dispatch. Per-stage rows time direct wheel entry, including binding overhead.
Times are median [min, max] in milliseconds.

| Reference / candidate nodes | Quadrature | Stage | NumPy | Ferrite | Speedup |
|---:|---|---|---:|---:|---:|
| 4097 / 1367 | node | Reference bin masses | 0.0427 [0.0415, 0.1074] | 0.0356 [0.0349, 0.0549] | 1.20× |
| 4097 / 1367 | node | Reference moments | 0.0305 [0.0299, 0.0447] | 0.0055 [0.0053, 0.0073] | 5.49× |
| 4097 / 1367 | node | Batch | 0.2483 [0.2397, 0.3121] | 0.1509 [0.1416, 0.1789] | 1.64× |
| 4097 / 1367 | bin-mean | Reference midpoint cells | 0.0233 [0.0221, 0.0444] | 0.0050 [0.0043, 0.0075] | 4.70× |
| 4097 / 1367 | bin-mean | Reference bin masses | 0.0564 [0.0546, 0.0726] | 0.0346 [0.0338, 0.0387] | 1.63× |
| 4097 / 1367 | bin-mean | Reference moments | 0.0258 [0.0251, 0.0341] | 0.0048 [0.0046, 0.0060] | 5.34× |
| 4097 / 1367 | bin-mean | Batch | 0.3757 [0.3622, 0.4973] | 0.1601 [0.1494, 0.2140] | 2.35× |
| 400001 / 13335 | node | Reference bin masses | 3.2776 [2.8243, 3.8970] | 1.6046 [0.9180, 1.9127] | 2.04× |
| 400001 / 13335 | node | Reference moments | 5.8522 [5.2265, 6.2573] | 0.8709 [0.6754, 1.1490] | 6.72× |
| 400001 / 13335 | node | Batch | 16.5291 [14.5721, 17.9840] | 3.1906 [2.9643, 4.8826] | 5.18× |
| 400001 / 13335 | bin-mean | Reference midpoint cells | 3.3211 [3.0842, 4.1861] | 0.5254 [0.4501, 0.6600] | 6.32× |
| 400001 / 13335 | bin-mean | Reference bin masses | 9.0694 [8.1366, 11.1729] | 3.5240 [3.0162, 4.8522] | 2.57× |
| 400001 / 13335 | bin-mean | Reference moments | 5.9194 [5.1892, 7.7126] | 0.9463 [0.6857, 1.4996] | 6.26× |
| 400001 / 13335 | bin-mean | Batch | 30.1164 [28.0368, 41.1815] | 8.3432 [7.5610, 11.3382] | 3.61× |

For the dense reference, yield and centroid are the largest individually
measured NumPy stage for node quadrature. Bin masses are the largest
individually measured stage for bin-mean quadrature on both arms. This measures
host diagnostics over precomputed spectra. Detector response construction,
transport and GPU execution would require separate timings for a production
adoption decision. Keep this boundary opt-in.

## Numerical comparison

Each direct timing comparison and all seven result groups in each batch were
byte-equal on Linux. The installed-wheel fixtures check exact coordinate,
bin-edge and dyadic-mass bytes, right-cell split indexing, matching shape
decisions, and both uniform and nonuniform encodings. Sequential accumulation
matches NumPy's order. The remaining per-bin allowance is
`4e-15 × reference total` for interpolation and cumulative subtraction,
where cancellation makes per-bin relative error unsuitable. The whole-mass
check against an independently reduced integral allows `n × eps64` for the
difference between sequential and pairwise summation. Ratios allow a small
additional rounding budget for interpolation and normalization. NaNs in
empty-peak diagnostics compare by classification.

The installed-wheel checks are registered on Linux x86-64 and macOS arm64.
The timings and local wheel run cover Linux x86-64.

| Build input | Digest |
|---|---|
| Full PyRITE base | `8a1b647415d58dd069522f93d04353beb66203f` |
| `pixi.lock` SHA-256 | `95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206` |
| `native/ferrite/Cargo.lock` SHA-256 | `1b00308ce681965137879e2c6bad67f3ab0b069001eb1119fbdd74f3e7376ce8` |
| Release wheel SHA-256 | `e30c456efff842db6ab268f6ef6541499125dc75b6d094df2822ff025ab634b8` |
