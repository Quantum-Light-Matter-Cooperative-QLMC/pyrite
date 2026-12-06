//! Deterministic CPU Compton primitives, adapted from Ferrite
//! 56dc57a7607bb6fc78db136081ed79a12fab8113 (photon_scattering.rs).

use std::f64::consts::{FRAC_1_SQRT_2 as D1, SQRT_2 as D2};

#[derive(Clone, Copy, Debug)]
pub enum ProfileError {
    ZeroDivision,
    MathDomain,
}

fn divide(numerator: f64, denominator: f64) -> Result<f64, ProfileError> {
    if denominator == 0.0 {
        return Err(ProfileError::ZeroDivision);
    }
    Ok(numerator / denominator)
}

/// Cumulative analytical one-electron Compton profile, with momentum in a.u.
/// Validation: photon-compton-scattering
pub fn profile_cdf(j0: f64, momentum: f64) -> f64 {
    if momentum < 0.0 {
        let a = D1 - D2 * j0 * momentum;
        return 0.5 * (0.5 - a * a).exp();
    }
    let a = D1 + D2 * j0 * momentum;
    1.0 - 0.5 * (0.5 - a * a).exp()
}

/// Inverse of the analytical profile, in a.u.
/// Validation: photon-compton-scattering
pub fn profile_inverse(j0: f64, level: f64) -> Result<f64, ProfileError> {
    if level < 0.5 {
        if level <= 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        return divide(D1 - (0.5 - (2.0 * level).ln()).sqrt(), D2 * j0);
    }
    let tail = 1.0 - level;
    if tail <= 0.0 {
        return Ok(f64::INFINITY);
    }
    divide((0.5 - (2.0 * tail).ln()).sqrt() - D1, D2 * j0)
}

/// Projected momentum in m_e c at energy ratio tau and angle parameter delta.
/// Validation: photon-compton-scattering
pub fn projected_momentum(tau: f64, tau_c: f64, delta: f64) -> Result<f64, ProfileError> {
    let rest = 1.0 - tau;
    let radicand = rest * rest + 2.0 * tau * delta;
    if radicand < 0.0 {
        return Err(ProfileError::MathDomain);
    }
    divide(tau - tau_c, tau_c * radicand.sqrt())
}

// Python min/max keep the first operand on equality or an unordered comparison.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Recover the clipped energy ratio from the signed projected momentum.
/// Validation: photon-compton-scattering
pub fn doppler_ratio(
    momentum: f64,
    tau_c: f64,
    delta: f64,
    tau_max: f64,
) -> Result<f64, ProfileError> {
    let t = momentum * momentum;
    let a = 1.0 - t * tau_c * tau_c;
    let b = tau_c * (1.0 - t * tau_c * (1.0 - delta));
    let c = tau_c * tau_c * (1.0 - t);
    let q = b + py_max(b * b - a * c, 0.0).sqrt().copysign(b);
    let mut best = py_min(tau_c, tau_max);
    let mut miss = f64::INFINITY;
    let roots = [
        if q != 0.0 { c / q } else { f64::NAN },
        if a != 0.0 { q / a } else { f64::NAN },
    ];
    for mut root in roots {
        if root.is_finite() {
            root = py_min(py_max(root, 0.0), tau_max);
            let error = (projected_momentum(root, tau_c, delta)? - momentum).abs();
            if error < miss {
                best = root;
                miss = error;
            }
        }
    }
    Ok(best)
}
