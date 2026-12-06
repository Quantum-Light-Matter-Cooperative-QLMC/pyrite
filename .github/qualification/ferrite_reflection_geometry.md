# Ferrite reflection geometry qualification (#1769)

The archive source is `061da137324ce077e2d108e1075ac501777c3e58` (`crates/pyrite-materials/src/crystal.rs` and `crates/pyrite-py/src/materials.rs`).
The production reference base is `8a1b6474175d58dd069522f93d04353beb66203f`.

## Current boundary

`materials.crystal._reflection_families` uses a cached reciprocal basis,
enumerates a Miller mesh (or multiples of a fiber axis), projects all rows
with `hkl @ B`, and computes `norm(axis=1)`. NumPy allocates the vectors,
the norm's squared-component temporary, the magnitudes, and subsequent
filtered arrays. The reciprocal cache is keyed by sorted lattice parameters.
On a full-lattice cache miss the existing caller also computes the direct
basis independently to bound the mesh. The fiber branch uses a scalar norm
for its count. Both branches hand the vectorized magnitudes to the existing
cutoff, form factors, family grouping and ranking.

The archive's standalone batch exports projected each row as a scalar GEMV,
used a dot-based norm for magnitudes, and copied the input to owned vector
storage to release the GIL. Returning vectors and magnitudes separately
would project the same batch twice. The archived candidate enumerator fused enumeration and cutoff with a
GEMM-style projection, used a site-configurable FMA policy, and emitted
only surviving rows. The qualification ports the row-based direct and reciprocal formulas
and the batch axis-norm arithmetic. It uses ordinary float64 multiply-add
order and platform trigonometric functions. NumPy's BLAS kernel and scalar
libm can round differently.

The private candidate shares a one-off direct basis with reciprocal
construction. The batch binding borrows contiguous float64 Miller rows
under the GIL and copies the nine basis coefficients into column order. One
serial loop writes final vector and magnitude buffers and transfers their
ownership to NumPy. The loop uses the calling thread and holds only the
output buffers and a fixed-size basis. The caller must prepare other
dtypes or layouts. The forced-wheel test substitutes the two
bases and batch geometry at the existing Python selection boundary.

## Numerical evidence

The fixtures cover all five cell forms, the dual-basis identity
`A @ B.T = 2π I`, reciprocal lengths, signed and zero Miller rows, sizes
0 to 32,769, and two singular constructions. For singular cells they compare
the numerical NaN/Inf results with NumPy warnings suppressed. The native
binding returns IEEE values directly. The tolerance applies to the tested
well-conditioned cells. The singular fixtures exercise zero-volume propagation.

For well-conditioned fixtures the component error is bounded by
`16 * eps64 * (abs(hkl) @ abs(B))`, allowing for three products, two
additions, and basis rounding even when a component cancels. Norms use
`16 * eps64` relative tolerance because the norm reduction sums nonnegative
terms. The dual-basis check uses the corresponding absolute tolerance
scaled by `2π` for residual off-diagonal terms.

The handoff matches ordered family keys, ordered members, and ranked
reflections on full-lattice and fiber fixtures away from boundaries.
Brackets on either side of a cutoff tie give matching inclusion.
At an exact cutoff or near the six- and nine-decimal family-key half
steps, equal real values may round differently across BLAS and Rust.
The production NumPy selector remains authoritative at these boundaries.

Exact float64 bit patterns from the Linux benchmark include zero signs.

| Cell | Direct | Reciprocal | Vector components | Magnitudes | Max absolute geometry error (Å⁻¹) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cubic | 9/9 | 9/9 | 375/375 | 125/125 | 0 |
| Hexagonal | 9/9 | 9/9 | 24,123/25,857 | 8,051/8,619 | 3.55e-15 |
| General skew | 9/9 | 9/9 | 140,267/166,257 | 47,467/55,419 | 1.42e-14 |

## Paired local timings

Linux x86-64, Intel Core i7-13620H, pinned to logical CPU 2.
CPython 3.13.18, NumPy 2.5.5, OpenBLAS 0.3.34, Rust 1.93.1,
Maturin 1.16.0 release wheel, PyO3 0.30.1, extension ABI 1.
Wheel SHA-256 `492dd559f5622fa8c83f08af11a251900410e195de429e622b0361d1fefac915`.
The benchmark took 82.8 MiB peak RSS for the shared process.

Run the probe with the release wheel installed into a separate site.

```bash
export PYTHONPATH="$PWD/scratch/ferrite-1769/wheel-site"
export PYRITE_MC_BACKEND=cpu PYRITE_FP64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 2 pixi run --locked python .github/qualification/ferrite_reflection_geometry.py
```

Both arms use the same deterministic mesh in current selector order, with
cutoffs 3.4, 12.2 and 29.1 Å⁻¹ respectively. The meshes are prebuilt and use
no random seed. There are three warmups per mode and nine paired repeats
with alternating arm order, using 800, 350 and 40 calls per repeat for the
125-, 8,619- and 55,419-row workloads. Prepared timings use a held basis and
contiguous float64 rows. One-off timings force a NumPy basis-cache miss and
include both direct and reciprocal construction. Strided timings also
include the conversion from a padded int32 view. Mesh building, filtering,
structure factors and ranking are outside the timed boundary.

Times are median [min–max] per call in μs. Speedup is the median paired
NumPy/Ferrite ratio from the unprofiled run.

| Cell (rows) | Mode | NumPy μs | Ferrite μs | Speedup |
| --- | --- | ---: | ---: | ---: |
| Cubic (125) | Basis only | 17.80 [17.71–19.13] | 1.65 [1.64–1.76] | 10.76× |
| | Prepared | 8.39 [8.34–8.46] | 2.10 [2.01–2.24] | 3.98× |
| | One-off basis + batch | 26.98 [26.96–27.17] | 4.09 [4.08–4.14] | 6.59× |
| | One-off + strided int32 | 27.93 [27.79–28.31] | 5.24 [5.19–5.33] | 5.33× |
| Hexagonal (8,619) | Basis only | 21.20 [21.03–21.60] | 1.67 [1.63–1.83] | 12.75× |
| | Prepared | 255.13 [254.62–256.67] | 78.40 [78.16–78.48] | 3.26× |
| | One-off basis + batch | 280.18 [278.44–281.42] | 80.43 [80.14–80.83] | 3.47× |
| | One-off + strided int32 | 305.88 [303.88–306.72] | 99.11 [98.53–99.43] | 3.08× |
| General skew (55,419) | Basis only | 25.85 [25.39–27.10] | 1.77 [1.69–1.81] | 14.62× |
| | Prepared | 3,033.44 [3,024.59–3,039.20] | 530.87 [518.91–540.84] | 5.71× |
| | One-off basis + batch | 3,065.97 [3,052.86–3,093.13] | 533.90 [517.37–541.91] | 5.74× |
| | One-off + strided int32 | 3,261.75 [3,250.65–3,285.50] | 1,745.43 [1,738.48–1,757.22] | 1.87× |

A separate `python -m cProfile` run of the same probe attributed 4.71 s
cumulative to the NumPy norm, including 3.49 s in ufunc reductions. The
projection wrapper had 1.77 s exclusive and the fused Rust binding 1.68 s
exclusive in that run. The largest strided batch showed the strongest
conversion cost in the paired timings. These measurements qualify the
geometry boundary only. Retain private qualification until an integration
also addresses boundary decisions and measures whole-selector performance.

The focused tests ran locally with and without the optional installed
wheel. The hosted matrix requires the wheel's compiled module from the
isolated install directory on Linux x86-64 and macOS arm64.
