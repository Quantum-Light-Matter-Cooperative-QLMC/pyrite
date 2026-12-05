//! Relativistic kinematics device functions (`montecarlo/transport/kinematics.py`).
//!
//! The counter-addressed RNG streams of the same module live in the
//! `pyrite-rng` crate (`crates/pyrite-rng`).

/// Electron rest energy [keV] (`kinematics` literal `510.99895`).
pub const MC2_KEV: f64 = 510.998_95;

/// `x ** 0.5` as Numba computes it: correctly rounded like `sqrt` for
/// non-negative `x`, with the C99 `pow` special cases (`pow(-0.0, 0.5) =
/// +0.0`, `pow(-inf, 0.5) = +inf`, negative `x` -> NaN) for the rest.
#[inline]
fn pow_half(x: f64) -> f64 {
    if x.is_sign_positive() {
        x.sqrt()
    } else {
        x.powf(0.5)
    }
}

/// Relativistic speed `beta` at kinetic energy `E_i` [keV]
/// (`kinematics.beta_from_keV_scalar`).
#[must_use]
#[allow(non_snake_case)]
pub fn beta_from_keV_scalar(e_i: f64) -> f64 {
    let g = 1.0 + e_i / MC2_KEV;
    let g_inv_square = 1.0 / (g * g);
    pow_half(1.0 - g_inv_square)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beta_matches_manual() {
        for e in [0.0, 0.1, 30.0, 300.0, 100_000.0, -100.0] {
            let g = 1.0 + e / MC2_KEV;
            let g_inv_square = 1.0 / (g * g);
            assert_eq!(
                beta_from_keV_scalar(e).to_bits(),
                pow_half(1.0 - g_inv_square).to_bits()
            );
        }
    }
}
