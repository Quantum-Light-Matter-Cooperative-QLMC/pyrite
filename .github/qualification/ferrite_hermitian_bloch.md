# Ferrite Hermitian Bloch qualification (#1791)

The source is [Ferrite archive commit 56dc57a7607b](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/56dc57a7607bb6fc78db136081ed79a12fab8113/crates/pyrite-quantum/src/bloch.rs#L39-L130).
The current PyRITE reference is `ee09f590c`.

## Operator and caller

The archived faer decomposition consumes the lower triangle. Its
vector-returning path then multiplies by the full matrix for the Rayleigh
quotient. With lower entry 1, zero real diagonal, and upper entry 0, the
unfixed Rust regression returned −0.5 in vector mode where the analytic
answer was −1. Values-only already returned −1.

Both private wheel functions now materialize the operator from the lower
triangle, its conjugate transpose above the diagonal, and the real
diagonal. The vector path uses that same operator in the Rayleigh
refinement and sorts the refined eigenpairs. The values-only path
retains faer's eigenvalue-only solve. Both preserve the archive's
whole-input finiteness check, sequential execution and QR threshold
of 192. The optional extension accepts a C-contiguous square
`complex128` matrix and takes an owned copy before releasing the GIL.

The current planar caller `transverse_states` builds both triangles from
signed potential harmonics and adds real kinetic energy on the diagonal.
The test exercises silicon (110) at 293.15 K, 40 MeV, requested
`k = 1.3089 Å⁻¹`, and 64 positive plane-wave orders (129 total).
Its production Hamiltonian is exactly Hermitian, so it does not expose
the archived upper-triangle defect. The synthetic sentinels exercise it
directly. PyRITE continues to dispatch the production solve to NumPy.
Axial stepper ownership and workspace qualification belong to #1797.

## Numerical budget

- Direct Rust 2×2 oracle uses the analytic eigenvalues `±|z|` for lower
  entry `z` and zero real diagonal. It tests real and complex entries,
  finite upper-triangle sentinels and an imaginary diagonal. Its
  eigenvalue tolerance is `32 ε |z|`. The column relation,
  normalization and orthogonality use `32 ε`.
- The installed-wheel cases use NumPy `eigh(UPLO="L")` and
  `eigvalsh(UPLO="L")`. For dimension `n` and float64 epsilon `ε`,
  eigenvalue differences (including between the two Ferrite modes) and
  maximum column residuals in the 2-norm must be at most
  `32 n ε ‖H‖∞`. The dimension factor allows for accumulation in
  dense transforms and residual evaluation. The Gram matrix error in
  the infinity norm uses `32 n ε`.
- The dense test with a threefold eigenvalue compares subspace projectors
  in the 2-norm, allowing twice the residual budget divided by the gap
  of 5. The gap sets the sensitivity to perturbations, and the projector
  is invariant under phases and rotations within the degenerate space.

## Local Linux x86-64 results

The release ABI3 wheel passed 37 focused tests with CPython 3.13.18
and NumPy 2.5.5. The no-wheel run passed 28 with nine native-only skips.

| Silicon (110), 129 states | Observed maximum | Budget |
| --- | ---: | ---: |
| Vector-mode eigenvalue error versus NumPy | 1.6e-12 eV | 2.0e-9 eV |
| Values-only eigenvalue error versus NumPy | 6.6e-11 eV | 2.0e-9 eV |
| Eigenvalue difference between Ferrite modes | 6.8e-11 eV | 2.0e-9 eV |
| Column residual in the 2-norm | 5.8e-12 eV | 2.0e-9 eV |
| Gram matrix error in the infinity norm | 4.0e-14 | 9.2e-13 |

The hosted Linux x86-64 and macOS arm64 jobs are pending publication.

## Production selection and checkpoint identity

The current planar `CHANNELING_MODEL` contributes to campaign and case
hashes and physics provenance. Numerical parity here allows rounding
differences and changes of basis within degenerate eigenspaces. Before
selecting Ferrite in a persisted channeling calculation, #1720 must decide
how solver selection and version enter checkpoint identity and provenance,
and which checkpoints can be resumed or reused across solvers. This slice
uses no production selector or identity marker.

The Ferrite workflow runs locked Rust tests and requires the installed
extension for the differential cases on Linux x86-64. A manual dispatch
with `macos=true` adds macOS arm64. The no-wheel step exercises the
current production fixture on each selected platform.
