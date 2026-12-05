//! Planar Bloch-state density reconstruction.
//!
//! Validation: cr-planar-spatial-density-reconstruction

use std::f64::consts::TAU;

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};

use crate::{Complex, parallel};

type C64 = Complex<f64>;

/// Evaluate the unconditioned folded density at each position in `x_ang`.
///
/// Arrays are row-major: `density[r,n,m]` is the density matrix of block
/// `r` and `coefficients[r,h,n]` gives its eigenvectors in plane-wave
/// order `h`. The two contractions form the Bloch orbitals and evaluate
/// `sum_r psi_r(x) rho_r psi_r(x)^†`. Positions are independent and each
/// position sums blocks in index order, including when run in parallel.
#[allow(clippy::too_many_arguments)]
pub fn spatial_density(
    x_ang: &[f64],
    density: &[C64],
    coefficients: &[C64],
    orders: &[f64],
    kappa_inv_ang: &[f64],
    period_ang: f64,
    n_states: usize,
    threads: usize,
) -> Result<Vec<f64>, &'static str> {
    let n_blocks = kappa_inv_ang.len();
    let n_orders = orders.len();
    if x_ang.is_empty() || x_ang.iter().any(|x| !x.is_finite()) {
        return Err("x_ang must be nonempty and finite");
    }
    if !period_ang.is_finite() || period_ang <= 0.0 {
        return Err("period_ang must be positive and finite");
    }
    if kappa_inv_ang.iter().any(|k| !k.is_finite()) {
        return Err("kappa_inv_ang must be finite");
    }
    let mut sorted_orders = orders.to_vec();
    sorted_orders.sort_unstable_by(f64::total_cmp);
    if orders.iter().any(|h| !h.is_finite() || h.round() != *h)
        || sorted_orders.windows(2).any(|h| h[0] == h[1])
    {
        return Err("orders must contain distinct finite integers");
    }
    let density_stride = n_states.checked_mul(n_states);
    if density_stride.and_then(|n| n.checked_mul(n_blocks)) != Some(density.len())
        || density.iter().any(|z| !z.is_finite())
    {
        return Err("density must hold finite n_blocks * n_states * n_states entries");
    }
    let coefficient_stride = n_orders.checked_mul(n_states);
    if coefficient_stride.and_then(|n| n.checked_mul(n_blocks)) != Some(coefficients.len())
        || coefficients.iter().any(|z| !z.is_finite())
    {
        return Err("coefficients must hold finite n_blocks * n_orders * n_states entries");
    }

    let mut result = vec![0.0; x_ang.len()];
    if n_blocks == 0 || n_orders == 0 || n_states == 0 {
        return Ok(result);
    }
    let normalization = C64::new(period_ang.sqrt().recip(), 0.0);
    let harmonics: Vec<_> = orders.iter().map(|h| TAU * h / period_ang).collect();
    const POSITIONS_PER_TILE: usize = 64;
    let threads = threads.min(x_ang.len().div_ceil(POSITIONS_PER_TILE));
    parallel::for_each_chunks_mut(threads, &mut result, POSITIONS_PER_TILE, |tile, out| {
        let len = out.len();
        let x = &x_ang[tile * POSITIONS_PER_TILE..][..len];
        let mut psi = Mat::zeros(len, n_states);
        let mut weighted = Mat::zeros(len, n_states);
        for ((&kappa, vectors), rho) in kappa_inv_ang
            .iter()
            .zip(coefficients.chunks_exact(n_orders * n_states))
            .zip(density.chunks_exact(n_states * n_states))
        {
            let waves = Mat::from_fn(len, n_orders, |i, h| {
                C64::cis(x[i] * (kappa + harmonics[h]))
            });
            matmul(
                &mut psi,
                Accum::Replace,
                &waves,
                MatRef::from_row_major_slice(vectors, n_orders, n_states),
                normalization,
                Par::Seq,
            );
            matmul(
                &mut weighted,
                Accum::Replace,
                &psi,
                MatRef::from_row_major_slice(rho, n_states, n_states),
                C64::new(1.0, 0.0),
                Par::Seq,
            );
            for (i, value) in out.iter_mut().enumerate() {
                let mut block = 0.0;
                for n in 0..n_states {
                    let a: C64 = weighted[(i, n)];
                    let b: C64 = psi[(i, n)];
                    block += a.re * b.re + a.im * b.im;
                }
                *value += block;
            }
        }
    });
    Ok(result)
}
