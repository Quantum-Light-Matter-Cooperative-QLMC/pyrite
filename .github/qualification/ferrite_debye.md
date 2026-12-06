# Ferrite Debye qualification (#1752)

Ferrite source commit `061da137324ce077e2d108e1075ac501777c3e58`, from the local
`refs/archive/ferrite/main`. The numerical kernel comes from
`crates/pyrite-materials/src/thermal.rs` and the binding from
`crates/pyrite-py/src/materials.rs`. The PyRITE owner is
`src/pyrite/materials/channeling/thermal.py`. The qualification preserves the
existing [derivation](../../docs/validation/channeling/cr-debye-b-of-t.md) and the
`cr-debye-b-of-t` ledger entry. The rule computes dimensionless
`phi(Theta/T)`. The isotropic B factor is in Å², with T and Theta in K and
the Python CODATA prefactor in Å²·K.

## Caller and allocation audit

- PyRITE computes `leggauss(64)` once at import. Its NumPy helper batches along
  the final, contiguous quadrature axis and uses a pairwise reduction. The batch
  builds rows of nodes, integrands and weighted products, with an additional
  `expm1` temporary. The B calculation also allocates the ratio and elementwise
  B intermediates. The tabulated site lookup uses scalar interpolation inside
  the table. Its extrapolation uses scalar calls inside Brent fitting followed
  by a scalar B evaluation. No numeric worker scheduling is present at that
  boundary.
- The archived binding copies the 64 nodes and 64 weights into fixed arrays
  (1,024 bytes per call), copies the contiguous input batch into a Vec, then
  detaches from Python and maps serially. It allocates one result buffer and
  transfers it to NumPy. The archived kernel keeps only 64 products on the stack
  per evaluation and preserves NumPy's eight-lane pairwise sum.
- The port borrows the rule and C-contiguous float64 input under the GIL. It
  validates the rule lengths on each call and transfers the result Vec into an
  ndarray without a data copy. It computes the B prefactor scale and
  `Theta**2` once per call and checks the ratio during the serial evaluation.
  The timed compatibility wrapper constructs a 0-D buffer and unboxes the
  result for Python scalars. Contiguous float64 batches pass through unchanged.
  Strided float32 arrays require one contiguous float64 conversion. The private
  binding takes scalar mass and Debye temperature and accepts 0-D through
  n-dimensional C-contiguous float64 temperature or ratio buffers.
- Brent, interpolation, catalog data, channeling solvers and production dispatch
  continue through their existing entry points. The port adds no Cargo crate
  or dependency.

## Numerical checks

The parity criterion is 16 binary64 epsilons (about 3.55e-15) relative, with
zero absolute tolerance, for the shared 64-point rule. Positive terms and the
same reduction order limit accumulation differences. The tolerance allows
independent NumPy and libm implementations of `expm1` and power. Shape, float64
dtype, zero and NaN classifications, error types, and a native scalar versus
batch B identity are checked exactly. The analytic checks use the small-ratio
series, the resolved large-ratio limit at y=200, and the classical and
zero-point B limits. At much larger y the quadrature can underresolve the peak
or underflow to zero, so those fixtures compare to the existing finite rule.
The prior optional wheel failed the forced-native test at setup because it
lacked the new binding.

## Paired measurements

Linux x86-64, glibc 2.43, Intel i7-13620H, logical CPU 2. CPython 3.13.18,
NumPy 2.5.5, SciPy 1.18.1, Rust 1.93.1, Maturin 1.16.0, release ABI3 wheel.
The installed extension loaded from the isolated wheel target and reported
ABI 1. The PyRITE baseline is `91a98de137e3f7f13a03248f13970539a7455ea7`.

```text
pixi.lock    95ed4f8b0251f447798c8aa29f9c5c6973c3b0bd65754362fe960c2820e07206
Cargo.lock   1b00308ce681965137879e2c6bad67f3ab0b069001eb1119fbdd74f3e7376ce8
wheel        63eaa0053cab59a21a6d5770d234f823ada7c0479bb173fb6373b5f036239c69
```

From the worktree with the release wheel installed into an isolated target,
substitute that directory for `<wheel-site>`. Set the thread limits at process
startup.

```bash
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
    PYTHONPATH="<wheel-site>" taskset -c 2 pixi run --locked python \
    .github/qualification/ferrite_debye.py
```

The 300 K scalar and deterministic 10–1,500 K log grids use Si mass 28.0855
and Theta = 561 K. The 8-entry array is a small scan and the 32,768-entry
grid is a synthetic batched workload. Each arm has three warm-ups, then
seven paired repeats with alternating arm order and 2,000, 1,000, 3, or 12
calls per repeat for the scalar, small, large, or strided workload,
respectively. Input grids and the rule are built before timing. No RNG, GPU,
or timed cold import is involved.

Each cell reports per-call median [min, max]. The prepared Rust arm includes
PyO3 extraction of the input and both rule arrays and transfer of the output
to Python. End-to-end adds Python input normalization and scalar unboxing.
The copy arm additionally allocates and copies both rule arrays on each call.
It measures sensitivity to per-call rule transfer through Python and includes
two ndarray allocations. The archived Rust copies had stack storage.

| Operation | Values | Unit | NumPy | Rust prepared | Rust end-to-end | Rust + rule copies |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| phi scalar | 1 | µs | 12.04 [9.58, 16.95] | 0.96 [0.80, 2.12] | 2.33 [2.03, 2.94] | 4.00 [2.63, 5.26] |
| phi small | 8 | µs | 18.98 [12.79, 31.82] | 4.42 [4.00, 8.88] | 6.67 [4.54, 10.05] | 5.56 [5.20, 11.31] |
| phi large | 32,768 | ms | 63.93 [48.10, 74.78] | 20.03 [14.23, 27.62] | 18.06 [14.04, 24.14] | 20.54 [13.83, 25.66] |
| phi strided float32 | 4,096 | ms | 2.68 [2.53, 4.33] | 2.10 [1.93, 3.52] | 1.96 [1.90, 4.32] | 1.98 [1.93, 4.30] |
| B scalar | 1 | µs | 34.99 [34.12, 36.04] | 2.29 [2.24, 2.37] | 5.44 [5.39, 5.52] | 6.91 [6.86, 6.98] |
| B small | 8 | µs | 34.40 [31.58, 46.73] | 7.13 [6.73, 9.53] | 8.15 [7.81, 10.78] | 9.28 [8.97, 12.34] |
| B large | 32,768 | ms | 48.25 [46.53, 72.13] | 15.33 [14.58, 20.69] | 18.54 [15.46, 21.41] | 20.95 [14.78, 22.78] |
| B strided float32 | 4,096 | ms | 3.41 [2.72, 3.96] | 2.62 [1.83, 2.68] | 2.65 [1.73, 2.81] | 2.64 [1.74, 2.95] |

All 36,873 values per operation were bitwise equal on these fixtures
(max absolute and relative error 0). A separate range check was bitwise equal
on all 4,144 integral values over ratios 1e-300–1e300 and all 2,160 B values
over temperatures 0.01–1e12 K for C, Si and W. This describes the observed
Linux run. CI uses the tolerance above on both architectures.

The timing process peaked at 140.4 MiB RSS. Four large B calls in fresh
processes raised peak RSS from 90.5 to 139.7 MiB for NumPy and from 90.5 to
90.8 MiB for Rust. A separate 24-call cProfile
comparison of large-array B had 1.130 s cumulative in the NumPy B call,
including 1.110 s in its integral (1.079 s exclusive, including NumPy array
expressions). The native wrapper took 0.344 s cumulative, with 0.344 s in the
compiled binding. The host restricts perf events, so native subroutine times
were unavailable.

Scalar B was 6.4× faster end-to-end on this host. A separate production-boundary
comparison is warranted for out-of-table site lookups, including the existing
Brent fit and a representative profile build. The large batch result applies
to the array helper. The current site lookup uses scalar calls, and the
benchmark provides no evidence about whole-profile speedup or GIL contention.
