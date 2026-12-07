//! Hermitian Bloch eigensolve from Ferrite archive 56dc57a7607b,
//! crates/pyrite-quantum/src/bloch.rs.

mod axial_step;
mod coherence;

pub use axial_step::AxialStepWorkspace;
pub use coherence::CoherenceGrid;

use std::cmp::Ordering;

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par, Spec, c64 as C64};

// Keep the archive's sequential solve and its QR cutoff through planar size 129.
const RECURSION_THRESHOLD: usize = 192;

/// Validate all entries for finiteness, then materialize the Hermitian
/// operator defined by the lower triangle and the real part of the diagonal.
fn checked_hermitian(h: &[C64], n: usize) -> Result<Mat<C64>, &'static str> {
    let Some(len) = n.checked_mul(n) else {
        return Err("matrix is too large");
    };
    if h.len() != len {
        return Err("matrix must hold n * n entries");
    }
    if !h.iter().all(|z| z.is_finite()) {
        return Err("matrix must be finite");
    }
    Ok(Mat::from_fn(n, n, |i, j| match i.cmp(&j) {
        Ordering::Less => h[j * n + i].conj(),
        Ordering::Equal => C64::new(h[i * n + i].re, 0.0),
        Ordering::Greater => h[i * n + j],
    }))
}

/// Ascending eigenvalues and column eigenvectors of the row-major Hermitian
/// `n x n` matrix `h`, shaped like `numpy.linalg.eigh`: `energies` holds the
/// ascending eigenvalues and `vectors` the row-major `n x n` matrix whose
/// columns are the matching orthonormal eigenvectors.
///
/// Both decomposition and Rayleigh refinement use the Hermitian operator
/// defined by the lower triangle and the real part of the diagonal.
/// The refined eigenpairs are sorted again by ascending eigenvalue.
pub fn hermitian_eigh(h: &[C64], n: usize) -> Result<(Vec<f64>, Vec<C64>), &'static str> {
    let a = checked_hermitian(h, n)?;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut spec = Spec::<SelfAdjointEvdParams, C64>::default();
    spec.recursion_threshold = RECURSION_THRESHOLD;
    let mut scratch = MemBuffer::new(self_adjoint_evd_scratch::<C64>(
        n,
        ComputeEigenvectors::Yes,
        Par::Seq,
        spec,
    ));
    let mut s = Diag::zeros(n);
    let mut u = Mat::zeros(n, n);
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        Par::Seq,
        MemStack::new(&mut scratch),
        spec,
    )
    .map_err(|_| "Hermitian eigendecomposition failed")?;

    // Re-evaluate the eigenvalues against the same Hermitian operator. Rayleigh
    // quotients reduce roundoff from the tridiagonal QR solve.
    let mut hu = Mat::zeros(n, n);
    matmul(
        &mut hu,
        Accum::Replace,
        &a,
        &u,
        C64::new(1.0, 0.0),
        Par::Seq,
    );
    let values: Vec<_> = u
        .col_iter()
        .zip(hu.col_iter())
        .map(|(v, hv)| {
            let numerator: f64 = v
                .iter()
                .zip(hv.iter())
                .map(|(&v, &hv)| (v.conj() * hv).re)
                .sum();
            let denominator: f64 = v.iter().map(|v| v.norm_sqr()).sum();
            numerator / denominator
        })
        .collect();
    let mut order: Vec<_> = (0..n).collect();
    order.sort_by(|&i, &j| values[i].total_cmp(&values[j]));
    let energies = order.iter().map(|&i| values[i]).collect();
    let vectors = (0..n)
        .flat_map(|i| {
            let u = &u;
            order.iter().map(move |&j| u[(i, j)])
        })
        .collect();
    Ok((energies, vectors))
}

/// Ascending eigenvalues only of the row-major Hermitian `n x n` matrix `h`,
/// shaped like `numpy.linalg.eigvalsh`.
///
/// The input is validated and copied exactly as in [`hermitian_eigh`]. The
/// solve runs with `ComputeEigenvectors::No`, so no eigenvectors are formed
/// and no Rayleigh-quotient refinement is applied; faer returns the
/// eigenvalues sorted ascending.
pub fn hermitian_eigvalsh(h: &[C64], n: usize) -> Result<Vec<f64>, &'static str> {
    let a = checked_hermitian(h, n)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut spec = Spec::<SelfAdjointEvdParams, C64>::default();
    spec.recursion_threshold = RECURSION_THRESHOLD;
    let mut scratch = MemBuffer::new(self_adjoint_evd_scratch::<C64>(
        n,
        ComputeEigenvectors::No,
        Par::Seq,
        spec,
    ));
    let mut s = Diag::zeros(n);
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        None,
        Par::Seq,
        MemStack::new(&mut scratch),
        spec,
    )
    .map_err(|_| "Hermitian eigendecomposition failed")?;
    Ok(s.as_ref().column_vector().iter().map(|z| z.re).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_by_two_lower_triangle_oracle() {
        // A zero diagonal and lower entry z give roots ±|z| with
        // eigenvectors proportional to (1, ±z/|z|).
        for lower in [C64::new(1.0, 0.0), C64::new(3.0, 4.0)] {
            for upper in [C64::new(0.0, 0.0), lower.conj(), C64::new(9.0, -2.0)] {
                let input = [C64::new(0.0, 7.0), upper, lower, C64::new(0.0, -2.0)];
                let (values, vectors) = hermitian_eigh(&input, 2).unwrap();
                let values_only = hermitian_eigvalsh(&input, 2).unwrap();
                let magnitude = lower.norm();
                let tol = 32.0 * f64::EPSILON;
                for (col, sign) in [-1.0, 1.0].into_iter().enumerate() {
                    let expected = sign * magnitude;
                    assert!((values_only[col] - expected).abs() <= tol * magnitude);
                    assert!(
                        (values[col] - expected).abs() <= tol * magnitude,
                        "lower={lower:?}, upper={upper:?}: expected {expected}, got {}",
                        values[col]
                    );
                    let v0 = vectors[col];
                    let v1 = vectors[2 + col];
                    assert!((v1 - sign * lower / magnitude * v0).norm() <= tol);
                    assert!((v0.norm_sqr() + v1.norm_sqr() - 1.0).abs() <= tol);
                }
                assert!(
                    (vectors[0].conj() * vectors[1] + vectors[2].conj() * vectors[3]).norm() <= tol
                );
            }
        }
    }
}
