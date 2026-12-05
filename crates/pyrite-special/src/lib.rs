#![forbid(unsafe_code)]
//! SciPy-compatible numerics for PyRITE sampling.
//!
//! Cephes and Brent expressions follow the configured SciPy rounding.

pub mod airy;
pub mod bessel;
pub mod cephes;
pub mod faddeeva;
/// Bounded scalar minimization.
pub mod minimize;
pub mod modified_bessel;
pub mod polynomials;
pub mod roots;
pub mod sici;
/// The real dilogarithm.
pub mod spence;
/// Student-t quantile for integer degrees of freedom.
pub mod student_t;
pub mod voigt;

use pyrite_rng::counter::{open_uniform, stream_key};

use std::collections::TryReserveError;

/// Standard-normal draws in electron-major order, with one uniform per draw.
///
/// Electron indices start at `start` and wrap modulo 2^64. Each electron's
/// draw counters start at zero.
///
/// # Panics
///
/// Panics if the requested number of values exceeds the vector capacity.
#[must_use]
pub fn counter_normals(root: u64, n_electrons: usize, n_draws: usize, start: u64) -> Vec<f64> {
    try_counter_normals(root, n_electrons, n_draws, start)
        .expect("failed to allocate counter normals")
}

/// Generate counter-addressed normals with a fallible output allocation.
///
/// # Errors
///
/// Returns an error if the requested output cannot be allocated.
pub fn try_counter_normals(
    root: u64,
    n_electrons: usize,
    n_draws: usize,
    start: u64,
) -> Result<Vec<f64>, TryReserveError> {
    let mut out = Vec::new();
    out.try_reserve_exact(n_electrons.saturating_mul(n_draws))?;
    if n_draws == 0 {
        return Ok(out);
    }
    for offset in 0..n_electrons as u64 {
        let key = stream_key(root, start.wrapping_add(offset));
        out.extend((0..n_draws as u64).map(|draw| cephes::ndtri(open_uniform(key, draw))));
    }
    Ok(out)
}
