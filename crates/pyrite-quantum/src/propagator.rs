//! No-jump half-step propagators on the retained planar Bloch subspace.
//!
//! Validation: cr-density-matrix-split-operator, cr-dechanneling-collapse

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};

use crate::{Complex, QuantumError, expm::matrix_exponential, parallel};

type C64 = Complex<f64>;
const ONE: C64 = C64::new(1.0, 0.0);

/// Retained states for each Bloch block and a common plane-wave loss operator.
pub struct PropagatorBasis<'a> {
    /// Shape `(cells, orders, orders)` of the vectors, which must be square.
    pub shape: [usize; 3],
    /// Eigenvalues in row-major `(cells, orders)` layout.
    pub energies: &'a [f64],
    /// Column eigenvectors in row-major `(cells, orders, orders)` layout.
    pub vectors: &'a [C64],
    /// Active subspace mask with the same layout as the energies.
    pub keep: &'a [bool],
    /// Unit-scale loss in the plane-wave basis, row-major `(orders, orders)`.
    pub loss: &'a [C64],
}

/// Return row-major no-jump half-step matrices, zero outside the retained slots.
///
/// `dz` is in Å, `hbar_v` in eV Å, and `scale` scales the loss operator.
pub fn half_steps(
    basis: PropagatorBasis<'_>,
    dz: f64,
    hbar_v: f64,
    scale: f64,
    threads: usize,
) -> Result<Vec<C64>, QuantumError> {
    let [cells, n, cols] = basis.shape;
    let count = n
        .checked_mul(n)
        .ok_or(QuantumError::DensityInput("vectors shape is too large"))?;
    let dimensions = cells.checked_mul(n);
    for (valid, argument) in [
        (
            n == cols && cells.checked_mul(count) == Some(basis.vectors.len()),
            "vectors must hold square Bloch blocks",
        ),
        (
            dimensions == Some(basis.energies.len()),
            "energies shape must match vectors",
        ),
        (
            dimensions == Some(basis.keep.len()),
            "keep shape must match vectors",
        ),
        (count == basis.loss.len(), "loss shape must match vectors"),
    ] {
        if !valid {
            return Err(QuantumError::DensityInput(argument));
        }
    }
    let mut out = vec![C64::default(); basis.vectors.len()];
    let mut status: Vec<_> = (0..cells).map(|_| Ok(())).collect();
    let lc = MatRef::from_row_major_slice(basis.loss, n, n).as_dyn_stride();
    // Hold disjoint slabs in pairs with their error slots. The caller sees
    // any failed block in block order.
    let mut blocks: Vec<_> = out.chunks_mut(count.max(1)).zip(&mut status).collect();
    parallel::for_each_mut(threads.min(cells), &mut blocks, |r, (out, status)| {
        let keep: Vec<_> = basis.keep[r * n..][..n]
            .iter()
            .enumerate()
            .filter_map(|(i, &retained)| retained.then_some(i))
            .collect();
        if keep.is_empty() {
            return;
        }
        let vectors = &basis.vectors[r * count..][..count];
        let energies = &basis.energies[r * n..][..n];
        match half_step(lc, vectors, energies, &keep, dz, hbar_v, scale) {
            Ok(half) => {
                for (i, &row) in keep.iter().enumerate() {
                    for (j, &col) in keep.iter().enumerate() {
                        out[row * n + col] = half[(i, j)];
                    }
                }
            }
            Err(error) => **status = Err(error),
        }
    });
    status.into_iter().collect::<Result<(), _>>()?;
    Ok(out)
}

fn half_step(
    loss: MatRef<'_, C64>,
    vectors: &[C64],
    energies: &[f64],
    keep: &[usize],
    dz: f64,
    hbar_v: f64,
    scale: f64,
) -> Result<Mat<C64>, QuantumError> {
    let n = energies.len();
    let a = keep.len();
    let vectors = Mat::from_fn(n, a, |i, j| vectors[i * n + keep[j]]);
    let mut work = Mat::zeros(a, n);
    let mut projected = Mat::zeros(a, a);
    matmul(
        &mut work,
        Accum::Replace,
        vectors.adjoint(),
        loss,
        ONE,
        Par::Seq,
    );
    matmul(
        &mut projected,
        Accum::Replace,
        &work,
        &vectors,
        ONE,
        Par::Seq,
    );
    let loss_factor = C64::new(0.0, -0.5 * hbar_v);
    let step_factor = C64::new(0.0, -0.5 * dz / hbar_v);
    let generator = Mat::from_fn(a, a, |i, j| {
        let diagonal = if i == j { energies[keep[i]] } else { 0.0 };
        step_factor * (C64::new(diagonal, 0.0) + loss_factor * (projected[(i, j)] * scale))
    });
    matrix_exponential(generator)
}
