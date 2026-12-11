//! Analytic screened-Rutherford and Browning/Mott elastic elements
//! (`montecarlo/transport/scattering.py`), adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (scattering.rs).
//!
//! Each element keeps the operation order of the compiled Numba per-electron
//! core, so rates and cosines round the same way.
//!
//! Validation: electron-transport

use std::hint::black_box;

/// Screened-Rutherford element with the staged `numer / J` rate factor
/// (`_sr_stage_rate_over_joy`) and the Joy/Bishop numerator `J`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScreenedRutherford {
    pub rate_over_joy: f64,
    pub joy: f64,
}

/// Browning fit to the Mott totals, with an optional calibrated
/// `(log10 E_eV, log10 alpha)` screening table; absent a table the angles
/// use the Joy/Bishop screening parameter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mott<'a> {
    pub numer: f64,
    pub denom1: f64,
    pub denom2: f64,
    pub joy: f64,
    pub alpha: Option<(&'a [f64], &'a [f64])>,
}

/// `((E + 511) / (E + 1024))^2` (`_sr_energy_factor_scalar`).
#[inline]
#[must_use]
pub fn sr_energy_factor(energy_kev: f64) -> f64 {
    let ratio = (energy_kev + 511.0) / (energy_kev + 1024.0);
    ratio * ratio
}

/// `1 - 2 a R / (1 + a - R)` (`_sample_cos_theta_from_alpha`).
#[inline]
#[must_use]
pub fn cosine_from_alpha(alpha: f64, uniform: f64) -> f64 {
    1.0 - 2.0 * alpha * uniform / (1.0 + alpha - uniform)
}

impl ScreenedRutherford {
    /// Elastic rate [cm⁻¹] (`_rate_sr_staged_scalar`).
    #[inline]
    #[must_use]
    pub fn rate(&self, energy_kev: f64) -> f64 {
        self.rate_over_joy / (energy_kev + self.joy) * sr_energy_factor(energy_kev)
    }

    #[inline]
    #[must_use]
    pub fn cosine(&self, energy_kev: f64, uniform: f64) -> f64 {
        cosine_from_alpha(self.joy / energy_kev, uniform)
    }
}

impl Mott<'_> {
    /// Browning total cross-section rate [cm⁻¹] (`_sigma_browning_cm2_scalar`).
    #[inline]
    #[must_use]
    pub fn rate(&self, energy_kev: f64) -> f64 {
        let root = energy_kev.sqrt();
        self.numer / (energy_kev + self.denom1 * root + self.denom2 / root)
    }

    /// Polar cosine from the calibrated or Joy screening parameter. `None`
    /// marks an empty or mismatched calibration table.
    #[must_use]
    pub fn cosine(&self, energy_kev: f64, uniform: f64) -> Option<f64> {
        let alpha = match self.alpha {
            // An opaque base keeps libm `pow`, as in Numba's `10.0**x`; LLVM
            // rewrites a constant-base `powf` to `exp10`, which rounds differently.
            Some((log_energy, log_alpha)) => black_box(10.0_f64).powf(interp_log_alpha(
                (energy_kev * 1e3).log10(),
                log_energy,
                log_alpha,
            )?),
            None => self.joy / energy_kev,
        };
        Some(cosine_from_alpha(alpha, uniform))
    }
}

/// Clamped linear interpolation in `log10 E` (`_interp_mott_log_alpha_scalar`).
#[must_use]
pub fn interp_log_alpha(query: f64, nodes: &[f64], values: &[f64]) -> Option<f64> {
    if nodes.is_empty() || nodes.len() != values.len() {
        return None;
    }
    let last = nodes.len() - 1;
    if query <= nodes[0] {
        return Some(values[0]);
    }
    if query >= nodes[last] {
        return Some(values[last]);
    }
    let (mut lo, mut hi) = (0, last);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if nodes[mid] <= query {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (x0, x1, y0, y1) = (nodes[lo], nodes[hi], values[lo], values[hi]);
    Some(y0 + (query - x0) * (y1 - y0) / (x1 - x0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screened_rutherford_matches_unstaged_rate() {
        let (z, n) = (14.0_f64, 0.05_f64);
        let joy = 3.4e-3 * z.powf(0.67);
        let numer = 2.0e-3 * n * z * (z + 1.0);
        let element = ScreenedRutherford {
            rate_over_joy: numer / joy,
            joy,
        };
        for energy in [0.5, 5.0, 30.0, 300.0] {
            let a = joy / energy;
            let ratio = (energy + 511.0) / (energy + 1024.0);
            let direct = numer / (energy * energy) / (a * (1.0 + a)) * (ratio * ratio);
            let staged = element.rate(energy);
            assert!((staged - direct).abs() <= 4.0 * f64::EPSILON * direct);
        }
    }

    #[test]
    fn cosine_spans_the_sphere() {
        assert_eq!(cosine_from_alpha(0.01, 0.0), 1.0);
        assert!((cosine_from_alpha(0.01, 1.0) + 1.0).abs() < 1e-13);
        let mid = cosine_from_alpha(0.01, 0.5);
        assert!(mid > -1.0 && mid < 1.0);
    }

    #[test]
    fn mott_table_interpolates_and_clamps() {
        let nodes = [1.0, 2.0, 3.0];
        let values = [-1.0, -2.0, -4.0];
        assert_eq!(interp_log_alpha(0.0, &nodes, &values), Some(-1.0));
        assert_eq!(interp_log_alpha(4.0, &nodes, &values), Some(-4.0));
        assert_eq!(interp_log_alpha(2.5, &nodes, &values), Some(-3.0));
        assert_eq!(interp_log_alpha(1.0, &[], &[]), None);
        let mott = Mott {
            numer: 1.0,
            denom1: 0.1,
            denom2: 0.01,
            joy: 0.02,
            alpha: Some((&nodes, &values)),
        };
        // log10(100 eV) = 2 → alpha = 1e-2.
        let expected = cosine_from_alpha(1e-2, 0.3);
        assert_eq!(mott.cosine(0.1, 0.3), Some(expected));
        let joy_only = Mott {
            alpha: None,
            ..mott
        };
        assert_eq!(
            joy_only.cosine(2.0, 0.3),
            Some(cosine_from_alpha(0.01, 0.3))
        );
        assert!((joy_only.rate(4.0) - 1.0 / (4.0 + 0.2 + 0.005)).abs() < 1e-16);
    }
}
