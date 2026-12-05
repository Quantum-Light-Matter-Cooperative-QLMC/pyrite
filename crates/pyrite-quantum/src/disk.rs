//! Band-limited interpolation of a periodic grid state onto disk polar nodes.
//!
//! The OAM projection of `montecarlo/channeling/vortex.py` evaluates
//! `psi = e^{i k_t . r} phi` at the polar nodes `(x, y)` of a disk from the
//! band-limited Fourier series of `phi`. With `spectrum = fft2(phi) / phi.size`
//! on the `(nx, ny)` grid and the cached Fourier bases `ex[r, t, a] = e^{i kx_a x_{rt}}`,
//! `ey[r, t, b] = e^{i ky_b y_{rt}}`, the node values are
//!
//! `values[r, t] = sum_a ex[r, t, a] * sum_b spectrum[a, b] * ey[r, t, b]`,
//!
//! the two `np.einsum` calls of the reference. Here `ey` is read as an
//! `(n_radial * n_theta, ny)` row-major matrix and multiplied by the transposed
//! `(ny, nx)` spectrum with one faer product, then each row is contracted with
//! the matching `ex` row. The matmul runs over fixed row blocks of
//! [`BLOCK_ROWS`] rows, so the set of products is independent of the worker
//! count and the output bits do not depend on `threads`.
//!
//! Parity of this family is bounded, not bit-exact: the reference contracts
//! the einsums in NumPy's order, the kernel in faer's, so the two agree only
//! to rounding.
//!
//! Validation: cr-vortex-string-coupling

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rayon::prelude::*;

use crate::{Complex, QuantumError, parallel};

type C64 = Complex<f64>;
const ONE: C64 = C64::new(1.0, 0.0);

/// Rows of the flattened `(n_radial * n_theta, ny)` basis per matmul block.
///
/// Fixed (not derived from `threads`) so every worker count runs the same
/// sequence of products over the same row blocks.
const BLOCK_ROWS: usize = 16;

/// Owned Fourier bases of one disk and angular node count.
pub struct DiskInterpolator {
    n_radial: usize,
    n_theta: usize,
    n_x: usize,
    n_y: usize,
    /// `ex[r, t, a]`, row-major `(n_radial * n_theta, nx)`.
    ex: Vec<C64>,
    /// `ey[r, t, b]`, row-major `(n_radial * n_theta, ny)`.
    ey: Vec<C64>,
}

impl DiskInterpolator {
    /// Validate and take ownership of the flattened bases.
    ///
    /// `ex` must hold `n_radial * n_theta * n_x` entries and `ey`
    /// `n_radial * n_theta * n_y` entries; all dimensions must be positive.
    pub fn new(
        ex: Vec<C64>,
        ey: Vec<C64>,
        [n_radial, n_theta, n_x, n_y]: [usize; 4],
    ) -> Result<Self, QuantumError> {
        if n_radial == 0 || n_theta == 0 || n_x == 0 || n_y == 0 {
            return Err(QuantumError::DiskInput(
                "ex and ey need positive radial, angular and grid dimensions",
            ));
        }
        let rows = n_radial
            .checked_mul(n_theta)
            .ok_or(QuantumError::DiskInput("ex and ey are too large"))?;
        if ex.len()
            != rows
                .checked_mul(n_x)
                .ok_or(QuantumError::DiskInput("ex is too large"))?
        {
            return Err(QuantumError::DiskInput(
                "ex must hold n_radial * n_theta * nx entries",
            ));
        }
        if ey.len()
            != rows
                .checked_mul(n_y)
                .ok_or(QuantumError::DiskInput("ey is too large"))?
        {
            return Err(QuantumError::DiskInput(
                "ey must hold n_radial * n_theta * ny entries",
            ));
        }
        Ok(Self {
            n_radial,
            n_theta,
            n_x,
            n_y,
            ex,
            ey,
        })
    }

    /// Shape of the returned `values`: `(n_radial, n_theta)`.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.n_radial, self.n_theta]
    }

    /// Shape of the input `spectrum`: `(nx, ny)`.
    #[must_use]
    pub fn spectrum_shape(&self) -> [usize; 2] {
        [self.n_x, self.n_y]
    }

    /// Interpolate the copied `(nx, ny)` spectrum onto the polar nodes.
    ///
    /// Returns `values[r, t] = sum_a ex[r, t, a] * sum_b spectrum[a, b] *
    /// ey[r, t, b]`, row-major `(n_radial * n_theta,)`. The result is
    /// bit-identical for any `threads`.
    pub fn values(&self, spectrum: &[C64], threads: usize) -> Result<Vec<C64>, QuantumError> {
        let [n_x, n_y] = self.spectrum_shape();
        if spectrum.len()
            != n_x
                .checked_mul(n_y)
                .ok_or(QuantumError::DiskInput("spectrum is too large"))?
        {
            return Err(QuantumError::DiskInput(
                "spectrum must hold nx * ny entries",
            ));
        }
        let rows = self.n_radial * self.n_theta;
        let mut partial = vec![C64::default(); rows * n_x];
        let mut values = vec![C64::default(); rows];
        let chunk = BLOCK_ROWS.min(rows);
        // Fixed row blocks (not derived from `threads`), so every worker
        // count runs the same sequence of products over the same blocks.
        parallel::run_parallel(threads, || {
            partial
                .par_chunks_mut(chunk * n_x)
                .zip(values.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(block, (slab, out))| {
                    let rows_in = slab.len() / n_x;
                    self.interpolate_block(spectrum, block * chunk, rows_in, slab, out);
                });
        });
        Ok(values)
    }

    /// The owned bases and dimensions: `[n_radial, n_theta, n_x, n_y]`, `ex`, `ey`.
    pub(crate) fn parts(&self) -> ([usize; 4], &[C64], &[C64]) {
        (
            [self.n_radial, self.n_theta, self.n_x, self.n_y],
            &self.ex,
            &self.ey,
        )
    }

    /// One row block of the interpolation, shared by
    /// [`DiskInterpolator::values`] and the fused vortex batch of `vortex.rs`.
    ///
    /// `partial` (row-major `rows_in x n_x`) receives `ey[row0..row0+rows_in]
    /// @ spectrum^T` and `out[row]` receives `sum_a ex[row0+row, a] *
    /// partial[row, a]`. `spectrum` is the row-major `(n_x, n_y)` spectrum.
    pub(crate) fn interpolate_block(
        &self,
        spectrum: &[C64],
        row0: usize,
        rows_in: usize,
        partial: &mut [C64],
        out: &mut [C64],
    ) {
        let [n_x, n_y] = [self.n_x, self.n_y];
        debug_assert_eq!(partial.len(), rows_in * n_x);
        debug_assert_eq!(out.len(), rows_in);
        let spectrum_t = MatRef::from_row_major_slice(spectrum, n_x, n_y).transpose();
        let ey_block = MatRef::from_row_major_slice(
            &self.ey[row0 * n_y..(row0 + rows_in) * n_y],
            rows_in,
            n_y,
        );
        matmul(
            MatMut::from_row_major_slice_mut(partial, rows_in, n_x),
            Accum::Replace,
            ey_block,
            spectrum_t,
            ONE,
            Par::Seq,
        );
        for row in 0..rows_in {
            let ex_row = &self.ex[(row0 + row) * n_x..(row0 + row + 1) * n_x];
            let partial_row = &partial[row * n_x..(row + 1) * n_x];
            out[row] = ex_row
                .iter()
                .zip(partial_row)
                .map(|(&a, &b)| a * b)
                .sum::<C64>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(ex: &[C64], ey: &[C64], spectrum: &[C64], dims: [usize; 4]) -> Vec<C64> {
        let [n_radial, n_theta, n_x, n_y] = dims;
        let mut values = vec![C64::default(); n_radial * n_theta];
        for r in 0..n_radial {
            for t in 0..n_theta {
                let mut value = C64::default();
                for a in 0..n_x {
                    let mut partial = C64::default();
                    for b in 0..n_y {
                        partial += spectrum[a * n_y + b] * ey[(r * n_theta + t) * n_y + b];
                    }
                    value += ex[(r * n_theta + t) * n_x + a] * partial;
                }
                values[r * n_theta + t] = value;
            }
        }
        values
    }

    fn bases(dims: [usize; 4]) -> (Vec<C64>, Vec<C64>, Vec<C64>) {
        let [n_radial, n_theta, n_x, n_y] = dims;
        let rows = n_radial * n_theta;
        let ex = (0..rows * n_x)
            .map(|i| C64::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
            .collect();
        let ey = (0..rows * n_y)
            .map(|i| C64::new((i as f64 * 0.23).cos(), (i as f64 * 0.41).sin()))
            .collect();
        let spectrum = (0..n_x * n_y)
            .map(|i| C64::new((i as f64 * 0.17).cos(), (i as f64 * 0.29).sin()))
            .collect();
        (ex, ey, spectrum)
    }

    #[test]
    fn values_match_the_direct_sums() {
        let dims = [3, 5, 4, 6];
        let (ex, ey, spectrum) = bases(dims);
        let interpolator = DiskInterpolator::new(ex.clone(), ey.clone(), dims).unwrap();
        let expected = reference(&ex, &ey, &spectrum, dims);
        let values = interpolator.values(&spectrum, 1).unwrap();
        assert_eq!(values.len(), dims[0] * dims[1]);
        for (got, want) in values.iter().zip(&expected) {
            assert!((got - want).norm() < 1e-12, "{got} != {want}");
        }
    }

    #[test]
    fn values_do_not_depend_on_the_thread_count() {
        let dims = [5, 33, 8, 4];
        let (ex, ey, spectrum) = bases(dims);
        let interpolator = DiskInterpolator::new(ex, ey, dims).unwrap();
        let single = interpolator.values(&spectrum, 1).unwrap();
        for threads in [2, 3, 4, 17] {
            let multi = interpolator.values(&spectrum, threads).unwrap();
            assert_eq!(single, multi, "threads={threads} changed the bits");
        }
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let dims = [2, 4, 3, 5];
        let (ex, ey, spectrum) = bases(dims);
        assert!(DiskInterpolator::new(ex.clone(), ey.clone(), [0, 4, 3, 5]).is_err());
        assert!(DiskInterpolator::new(ex[..ex.len() - 1].to_vec(), ey.clone(), dims).is_err());
        assert!(DiskInterpolator::new(ex.clone(), vec![], dims).is_err());
        let interpolator = DiskInterpolator::new(ex, ey, dims).unwrap();
        assert!(
            interpolator
                .values(&spectrum[..spectrum.len() - 1], 1)
                .is_err()
        );
        assert_eq!(interpolator.shape(), [2, 4]);
        assert_eq!(interpolator.spectrum_shape(), [3, 5]);
    }
}
