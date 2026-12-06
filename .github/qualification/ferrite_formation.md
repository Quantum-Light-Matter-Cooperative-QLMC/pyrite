# Ferrite coherent CXR formation qualification

Issue [#1750](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1750) covers the private CPU wheel. The local Ferrite archive SHA is `061da137324ce077e2d108e1075ac501777c3e58`. The port uses its `crates/pyrite-spectrum/src/formation.rs` arithmetic and `crates/pyrite-py/src/spectrum_host.rs::formation_factor` binding boundary.

## Kernel and caller

`formation_profile` computes the dimensionless phase detuning `v` across a piece-by-energy grid. It broadcasts three piece columns over the energies. The factor is the normalized integral over one straight piece with affine optical depth. The endpoint weights use optical depth `tau` and field attenuation `exp(-tau/2)`. The phase, weights, and normalized complex output are dimensionless. The transparent limit is `sin(v)/v`, with unity at zero detuning. See the [formation derivation](../../docs/validation/radiation-physics/coherent-formation-absorption.md).

NumPy evaluates the series and closed form across the whole grid, selects via `where`, and assembles `re + 1j * im`. Ferrite preserves the arithmetic grouping and strict `q*q + v*v < 1e-6` switch. Each output uses only the selected branch. Separate sine and cosine calls preserve the archived rounding strategy across libm implementations.

The archive broadcast over flattened row-major indices through cached Rayon pools, with disjoint output pairs. It held the GIL, borrowed C-contiguous float64 inputs, and copied non-C layouts once in logical order. It accepted Python floats and left complex assembly to NumPy. The archive's Python route also gated on float64 inputs, `v` spanning the result grid, NumPy error handling, and an explicit backend selection.

The private wheel runs the traversal serially under the GIL using the ndarray dependency already in the wheel. It borrows aligned float64 strided views, including 0-D inputs and broadcast strides. It allocates two real output buffers and transfers ownership to NumPy. Complex assembly adds a complex multiplication temporary and a complex result. NumPy's own path also allocates full-grid branch intermediates. The qualification wrapper normalizes shape and dtype with `np.require`. This borrows aligned float64 arrays and copies the `v` grid once in the float32 conversion case. For the largest grid, each native output component occupies 4.88 MiB and each complex assembly buffer occupies 9.77 MiB.

## Numerical parity

The installed compiled extension passed the 13 qualification cases and the existing 37 absorption and grouped-reduction cases. The component-wise NumPy gate uses an absolute and relative tolerance of eight float64 epsilons (about `1.78e-15`) for sin/cos rounding and cancellation. The 400,001-node trapezoid oracle uses a `1e-9` absolute gate on each component. Measured maxima against quadrature were `5.2084e-11` real and `1.6147e-11` imaginary. Midpoint normalization, transparent and uniformly damped imaginary zeros, reversal conjugation, output shapes and dtypes are checked exactly. The tests also cover opaque pieces, near-zero phases and sinc zeros, the strict switch, empty and incompatible grids, and non-C layouts.

## Paired timings

Linux 7.0.0-44-generic x86-64, Intel Core i7-13620H, Rust 1.93.1, release Maturin 1.16.0 wheel, CPython 3.13.18, NumPy 2.5.5. Wheel SHA-256 `646af02db7a427fcd3cbf99b47f86bbb646f83eea450f72f30e673be1784a2e1`.

Each process used one pinned logical CPU and single-thread settings. The seeded synthetic inputs use 1550–1800 eV grids, piece widths of 0.02–0.4 eV⁻¹ and mixed transparent, uniform, and asymmetric attenuation. Inputs and imports were prepared ahead of timing. Three warmups preceded 15 pairs per workload, alternating order. Timed calls include input normalization, allocation, binding overhead and complex assembly. The float32 row includes widening in both arms to compare the same float64 arithmetic. Whole-process peak RSS was 238.8 and 238.9 MiB, respectively, including imports and both arms.

| Pieces × energies and layout | Run | NumPy ms, median [min, max] | Ferrite ms, median [min, max] | Median ratio |
| --- | ---: | ---: | ---: | ---: |
| 8 × 1024 float64 | 1 | 0.596 [0.585, 0.628] | 0.427 [0.414, 0.457] | 1.40× |
| 32 × 2048 float64 | 1 | 5.739 [5.051, 6.009] | 3.698 [2.922, 3.830] | 1.55× |
| 128 × 5000 float64 | 1 | 33.483 [24.259, 41.209] | 22.232 [15.568, 26.606] | 1.51× |
| 32 × 2048 strided float64 | 1 | 1.941 [1.845, 2.113] | 1.239 [1.169, 1.321] | 1.57× |
| 32 × 2048 float32 widened | 1 | 1.982 [1.923, 2.042] | 1.290 [1.248, 1.359] | 1.54× |
| 8 × 1024 float64 | 2 | 0.241 [0.235, 0.251] | 0.159 [0.156, 0.172] | 1.51× |
| 32 × 2048 float64 | 2 | 2.530 [2.228, 3.029] | 1.462 [1.161, 1.794] | 1.73× |
| 128 × 5000 float64 | 2 | 30.904 [27.065, 57.357] | 16.446 [15.278, 37.405] | 1.88× |
| 32 × 2048 strided float64 | 2 | 2.005 [1.891, 2.087] | 1.245 [1.207, 1.716] | 1.61× |
| 32 × 2048 float32 widened | 2 | 1.924 [1.858, 2.293] | 1.259 [1.216, 1.396] | 1.53× |

All timed workload inputs had zero measured maximum absolute error for both components in each run's parity check. Absolute timings varied between processes. The result warrants a whole-route dispatch comparison for representative dense CPU workloads where profiling shows substantial time in `formation_factor`. Existing fused CPU reductions evaluate the factor inside a larger loop and need their own end-to-end baseline.

With the optional wheel installed into an isolated target directory on Linux, reproduce each timed process with

```sh
PYTHONPATH="$wheel_site" PYRITE_MC_BACKEND=cpu PYRITE_FP64=1 \
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 PYRITE_FFT_THREADS=1 \
  taskset -c 4 timeout 60s pixi run --locked python .github/qualification/ferrite_formation.py
```

The Ferrite CI matrix runs the focused parity cases against the installed wheel on Linux x86-64 and macOS arm64. Hosted results follow publication.
