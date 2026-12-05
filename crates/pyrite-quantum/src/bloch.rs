//! Plane-wave Hamiltonian and Hermitian Bloch eigensolve.
//!
//! Validation: cr-transverse-eigenproblem, cr-axial-2d-eigenproblem

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{
    ComputeEigenvectors, SelfAdjointEvdParams, self_adjoint_evd, self_adjoint_evd_scratch,
};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Spec};

pub use faer::Par;

use crate::{Complex, QuantumError, parallel};

type C64 = Complex<f64>;

/// Tuning of [`hermitian_eigh`] and [`hermitian_eigvalsh`].
#[derive(Clone, Copy, Debug)]
pub struct EighParams {
    /// Matrix sizes strictly below this use faer's tridiagonal QR solve; at
    /// or above it, divide and conquer.
    pub recursion_threshold: usize,
    /// Internal parallelism of the faer solve. The workspace builds faer
    /// without its `rayon` feature, so only `Par::Seq` exists: the algorithm
    /// and its partition are fixed and the eigenpairs are bit-identical for
    /// every thread count passed to a binding.
    pub par: Par,
}

/// The Bloch basis solve's tuning: tridiagonal QR through the planar
/// production size (129).
pub const BLOCH_EIGH: EighParams = EighParams {
    recursion_threshold: 192,
    par: Par::Seq,
};

/// Validate a row-major Hermitian `n x n` input and copy it into an owned
/// matrix with the diagonal's imaginary part zeroed, as LAPACK does: only
/// the lower triangle and the real part of the diagonal are read.
fn checked_hermitian(h: &[C64], n: usize) -> Result<Mat<C64>, QuantumError> {
    let Some(len) = n.checked_mul(n) else {
        return Err(QuantumError::BlochInput("matrix is too large"));
    };
    if h.len() != len {
        return Err(QuantumError::BlochInput("matrix must hold n * n entries"));
    }
    if !h.iter().all(|z| z.is_finite()) {
        return Err(QuantumError::BlochInput("matrix must be finite"));
    }
    let mut a = Mat::from_fn(n, n, |i, j| h[i * n + j]);
    for i in 0..n {
        a[(i, i)].im = 0.0;
    }
    Ok(a)
}

/// Ascending eigenvalues and column eigenvectors of the row-major Hermitian
/// `n x n` matrix `h`, shaped like `numpy.linalg.eigh`: `energies` holds the
/// ascending eigenvalues and `vectors` the row-major `n x n` matrix whose
/// columns are the matching orthonormal eigenvectors.
///
/// Only the lower triangle and the real part of the diagonal are read, as
/// LAPACK does; the imaginary part of the diagonal is zeroed on the
/// internal copy. The eigenvalues are re-evaluated as Rayleigh quotients
/// against the original matrix and re-sorted ascending, which reduces the
/// roundoff of the tridiagonal solve. The solve runs with `params.par`, so
/// with `Par::Seq` the result does not depend on any thread count.
pub fn hermitian_eigh(
    h: &[C64],
    n: usize,
    params: EighParams,
) -> Result<(Vec<f64>, Vec<C64>), QuantumError> {
    let a = checked_hermitian(h, n)?;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut spec = Spec::<SelfAdjointEvdParams, C64>::default();
    spec.recursion_threshold = params.recursion_threshold;
    let mut scratch = MemBuffer::new(self_adjoint_evd_scratch::<C64>(
        n,
        ComputeEigenvectors::Yes,
        params.par,
        spec,
    ));
    let mut s = Diag::zeros(n);
    let mut u = Mat::zeros(n, n);
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        Some(u.as_mut()),
        params.par,
        MemStack::new(&mut scratch),
        spec,
    )
    .map_err(|_| QuantumError::BlochInput("Hermitian eigendecomposition failed"))?;

    // Re-evaluate the eigenvalues against the original Hamiltonian. Rayleigh
    // quotients reduce roundoff from the tridiagonal QR solve.
    let mut hu = Mat::zeros(n, n);
    matmul(
        &mut hu,
        Accum::Replace,
        &a,
        &u,
        C64::new(1.0, 0.0),
        params.par,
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
/// eigenvalues sorted ascending. The solve runs with `params.par`, so with
/// `Par::Seq` the result does not depend on any thread count.
pub fn hermitian_eigvalsh(
    h: &[C64],
    n: usize,
    params: EighParams,
) -> Result<Vec<f64>, QuantumError> {
    let a = checked_hermitian(h, n)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut spec = Spec::<SelfAdjointEvdParams, C64>::default();
    spec.recursion_threshold = params.recursion_threshold;
    let mut scratch = MemBuffer::new(self_adjoint_evd_scratch::<C64>(
        n,
        ComputeEigenvectors::No,
        params.par,
        spec,
    ));
    let mut s = Diag::zeros(n);
    self_adjoint_evd(
        a.as_ref(),
        s.as_mut(),
        None,
        params.par,
        MemStack::new(&mut scratch),
        spec,
    )
    .map_err(|_| QuantumError::BlochInput("Hermitian eigendecomposition failed"))?;
    Ok(s.as_ref().column_vector().iter().map(|z| z.re).collect())
}

/// Eigenvalues and column eigenvectors for a batch of Bloch blocks.
pub struct BlochBasis {
    /// Ascending eigenvalues per block, shape `(cells, orders)`.
    pub energies: Vec<f64>,
    /// Orthonormal column eigenvectors, row-major `(cells, orders, orders)`.
    pub vectors: Vec<C64>,
}

fn coefficients<'a>(orders: &[i64], potential: &'a [C64]) -> Result<&'a [C64], QuantumError> {
    let padded = orders.len().saturating_mul(2);
    if let (Some(&low), Some(&high)) = (orders.iter().min(), orders.iter().max())
        && i128::from(high) - i128::from(low) >= padded as i128
    {
        return Err(QuantumError::BlochInput(
            "orders span more than the padded harmonic band",
        ));
    }
    Ok(&potential[..potential.len().min(padded)])
}

fn matrix(orders: &[i64], coeff: &[C64], g: f64, kinetic_scale: f64, kappa: f64) -> Mat<C64> {
    let n = orders.len();
    let kinetic: Vec<_> = orders
        .iter()
        .map(|&order| kinetic_scale * (kappa + order as f64 * g).powi(2))
        .collect();
    Mat::from_fn(n, n, |i, j| {
        let lag = i128::from(orders[i]) - i128::from(orders[j]);
        let mut value = coeff
            .get(lag.unsigned_abs() as usize)
            .copied()
            .unwrap_or_default();
        if lag < 0 {
            value = value.conj();
        }
        if i == j {
            value.re += kinetic[i];
        }
        value
    })
}

/// Build the row-major Hamiltonian at one Bloch wavevector.
///
/// `kinetic_scale` is ħ² / (2γm) in eV Å², and `g` and `kappa` are in Å⁻¹.
pub fn hamiltonian(
    orders: &[i64],
    potential: &[C64],
    g: f64,
    kinetic_scale: f64,
    kappa: f64,
) -> Result<Vec<C64>, QuantumError> {
    let coeff = coefficients(orders, potential)?;
    let h = matrix(orders, coeff, g, kinetic_scale, kappa);
    Ok(crate::row_major(h.as_ref()))
}

/// Form and diagonalize the plane-wave Hamiltonian for every Bloch wavevector.
///
/// Faer eigensolves run sequentially. Outer block parallelism only changes
/// which worker computes each block.
pub fn basis(
    orders: &[i64],
    potential: &[C64],
    g: f64,
    kinetic_scale: f64,
    kappa: &[f64],
    threads: usize,
) -> Result<BlochBasis, QuantumError> {
    let coeff = coefficients(orders, potential)?;
    let n = orders.len();
    let cells = kappa.len();
    let len = cells
        .checked_mul(n)
        .and_then(|x| x.checked_mul(n))
        .filter(|&x| x <= isize::MAX as usize / size_of::<C64>())
        .ok_or(QuantumError::BlochInput(
            "orders and kappa dimensions are too large",
        ))?;
    let mut blocks = (0..cells)
        .map(|_| Ok((Vec::new(), Vec::new())))
        .collect::<Vec<_>>();
    parallel::for_each_mut(threads.min(cells), &mut blocks, |r, block| {
        let h = matrix(orders, coeff, g, kinetic_scale, kappa[r]);
        *block = hermitian_eigh(&crate::row_major(h.as_ref()), n, BLOCH_EIGH);
    });
    let mut energies = Vec::with_capacity(cells * n);
    let mut vectors = Vec::with_capacity(len);
    for block in blocks {
        let (values, eigenvectors) = block?;
        energies.extend(values);
        vectors.extend(eigenvectors);
    }
    Ok(BlochBasis { energies, vectors })
}
