//! Voigt line profile (`scipy.special.voigt_profile`) built on the existing
//! bit-exact Faddeeva port `wofz`.
//!
//! `voigt_profile(x, sigma, gamma) = Re w((x + i gamma)/(sigma sqrt 2)) /
//! (sigma sqrt(2 pi))`, with the pure-Lorentzian (`sigma == 0`) and
//! pure-Gaussian (`gamma == 0`) limits handled separately, exactly as SciPy
//! does. On the pinned SciPy 1.18.1 arm64 build the `wofz` twin is bit-exact,
//! so the profile matches SciPy to within a rounding of the final divide.
//! See `tests/test_native_special_functions.py`.

use std::f64::consts::{PI, SQRT_2};

use crate::faddeeva;

/// Voigt profile: Lorentzian of half width `gamma` convolved with a Gaussian
/// of RMS `sigma`, evaluated at `x` (`scipy.special.voigt_profile`).
///
/// Returns NaN for negative `sigma` or `gamma`; the Python binding turns
/// those into `ValueError`s. Both widths zero is the delta function: `inf`
/// at `x == 0` and `0` elsewhere, as in SciPy.
#[must_use]
pub fn voigt_profile(x: f64, sigma: f64, gamma: f64) -> f64 {
    if x.is_nan() || sigma.is_nan() || gamma.is_nan() {
        return f64::NAN;
    }
    if sigma < 0.0 || gamma < 0.0 {
        return f64::NAN;
    }
    if sigma == 0.0 {
        if gamma == 0.0 {
            return if x == 0.0 { f64::INFINITY } else { 0.0 };
        }
        return gamma / (PI * (x * x + gamma * gamma));
    }
    if !sigma.is_finite() {
        return 0.0;
    }
    let norm = sigma * (2.0 * PI).sqrt();
    if gamma == 0.0 {
        return (-x * x / (2.0 * sigma * sigma)).exp() / norm;
    }
    if !gamma.is_finite() {
        return 0.0;
    }
    let scale = sigma * SQRT_2;
    let (w_re, _) = faddeeva::wofz(x / scale, gamma / scale);
    w_re / norm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits() {
        use std::f64::consts::FRAC_1_PI;
        // Pure Gaussian: 1/sqrt(2 pi) at the centre.
        assert!((voigt_profile(0.0, 1.0, 0.0) - 1.0 / (2.0 * PI).sqrt()).abs() < 1e-15);
        // Pure Lorentzian: 1/pi at the centre.
        assert!((voigt_profile(0.0, 0.0, 1.0) - FRAC_1_PI).abs() < 1e-15);
        assert!((voigt_profile(1.0, 0.0, 1.0) - 0.5 * FRAC_1_PI).abs() < 1e-15);
        // Delta function.
        assert_eq!(voigt_profile(0.0, 0.0, 0.0), f64::INFINITY);
        assert_eq!(voigt_profile(1.0, 0.0, 0.0), 0.0);
        // Mixed value matches the wofz definition directly.
        let (w_re, _) = faddeeva::wofz(1.0 / SQRT_2, 1.0 / SQRT_2);
        assert!((voigt_profile(1.0, 1.0, 1.0) - w_re / (2.0 * PI).sqrt()).abs() < 1e-16);
    }

    #[test]
    fn invalid_widths() {
        assert!(voigt_profile(1.0, -1.0, 1.0).is_nan());
        assert!(voigt_profile(1.0, 1.0, -1.0).is_nan());
        assert!(voigt_profile(f64::NAN, 1.0, 1.0).is_nan());
        assert_eq!(voigt_profile(1.0, f64::INFINITY, 1.0), 0.0);
        assert_eq!(voigt_profile(1.0, 1.0, f64::INFINITY), 0.0);
    }

    #[test]
    fn unit_area_and_positivity() {
        let sigma = 1.3;
        let gamma = 0.7;
        let mut area = 0.0;
        let n = 20001;
        let x_max = 2000.0;
        for i in 0..n {
            let x = -x_max + 2.0 * x_max * i as f64 / (n - 1) as f64;
            let y = voigt_profile(x, sigma, gamma);
            assert!(y >= 0.0);
            if i > 0 {
                let x_prev = -x_max + 2.0 * x_max * (i - 1) as f64 / (n - 1) as f64;
                area += 0.5 * (y + voigt_profile(x_prev, sigma, gamma)) * (x - x_prev);
            }
        }
        assert!((area - 1.0).abs() < 1e-3, "area {area}");
    }
}
