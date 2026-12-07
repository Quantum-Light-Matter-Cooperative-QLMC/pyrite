//! Serial fused CXR line kinematics adapted from Ferrite's
//! `crates/pyrite-spectrum/src/line_interp.rs` at
//! 56dc57a7607bb6fc78db136081ed79a12fab8113.

use crate::line_interp::{Bracket, line_bracket_iter};

pub struct ResonanceBracket {
    pub k_mag: Vec<f64>,
    pub energy: Vec<f64>,
    pub keep: Vec<bool>,
    pub bracket: Bracket,
}

/// Bracket resonance energies while evaluating refraction and energy masks.
/// The pair inputs are row-major, with one gradient and electron mask per row.
#[allow(clippy::too_many_arguments)]
pub fn line_bracket_fused(
    omega: &[f64],
    delta: &[f64],
    grad2: &[f64],
    electrons: &[bool],
    cols: usize,
    grid: &[f64],
    hbarc: f64,
    lo_keep: f64,
    hi_keep: f64,
) -> Result<ResonanceBracket, &'static str> {
    if omega.len() != delta.len()
        || grad2.len() != electrons.len()
        || grad2.len().checked_mul(cols) != Some(omega.len())
    {
        return Err("incompatible CXR pair and row shapes");
    }
    let mut k_mag = Vec::with_capacity(omega.len());
    let mut energy = Vec::with_capacity(omega.len());
    let mut keep = Vec::with_capacity(omega.len());
    let queries = omega.iter().zip(delta).enumerate().map(|(i, (&om, &d))| {
        let row = i / cols;
        let grad = grad2[row];
        let arg = if grad == 0.0 {
            1.0
        } else {
            1.0 - 2.0 * d + (d * d) * grad
        };
        let e = hbarc * om;
        k_mag.push(om * arg.sqrt());
        energy.push(e);
        keep.push(electrons[row] && e > lo_keep && e > 10.0 && e < hi_keep);
        e
    });
    let bracket = line_bracket_iter::<false, false>(queries, grid)?;
    Ok(ResonanceBracket {
        k_mag,
        energy,
        keep,
        bracket,
    })
}
