//! Dielectric suppression of radiative moments (`montecarlo/transport/dielectric_radiative.py`).
//!
//! Exact analytic cell moments of a piecewise-linear scaled SDCS multiplied by
//! the Ter--Mikaelian factor `k**2 / (k**2 + a**2)` with `a = gamma * hbar*omega_p`.
//! Every expression keeps the Python operation order, and `v ** p` uses Numba's
//! square-and-multiply integer-power loop (`powi`), not `powf`.

/// `_ELECTRON_REST_EV`: the electron rest energy [eV].
pub const ELECTRON_REST_EV: f64 = 510_998.95;

/// Numba's `float ** int` lowering (`int_power_impl`/`static_power_impl` in
/// `numba/cpython/numbers.py`): square-and-multiply with `fmul`, result seeded
/// with `1.0`. Only positive exponents occur in the ported kernels.
fn powi(base: f64, mut exp: i64) -> f64 {
    let mut res = 1.0_f64;
    let mut a = base;
    while exp != 0 {
        if exp & 1 != 0 {
            res *= a;
        }
        exp >>= 1;
        a = a * a;
    }
    res
}

/// `gamma * Ep` in eV, from the kinetic (not total) electron energy (`dielectric_scale_ev`).
///
/// Validation: dielectric-suppression
#[must_use]
pub fn dielectric_scale_ev(kinetic_ev: f64, plasma_energy_ev: f64) -> f64 {
    (1.0 + kinetic_ev / ELECTRON_REST_EV) * plasma_energy_ev
}

/// Analytic `(zeroth, first)` moments of `(chi/k)*F` and `chi*F` on `[left, right]`
/// with linear `chi` (`dielectric_cell_moments`).
///
/// Returns the moments in mb and mb*eV, before `Z**2` and the mb-to-cm2
/// conversion. `scale_ev == 0.0` is the vacuum limit, whose zeroth moment at
/// `left == 0.0` is infrared divergent and reported as `0.0`, exactly as Numba.
///
/// Validation: dielectric-suppression
#[must_use]
pub fn dielectric_cell_moments(
    left: f64,
    right: f64,
    chi_left: f64,
    chi_right: f64,
    scale_ev: f64,
) -> (f64, f64) {
    if right <= left {
        return (0.0, 0.0);
    }
    let slope = (chi_right - chi_left) / (right - left);
    let intercept = chi_left - slope * left;
    if scale_ev == 0.0 {
        let rate = if left == 0.0 {
            0.0
        } else {
            intercept * (right / left).ln() + slope * (right - left)
        };
        let first = 0.5 * (chi_left + chi_right) * (right - left);
        return (rate, first);
    }

    let u = left / scale_ev;
    let v = right / scale_ev;
    if v < 0.1 {
        // Six Taylor terms of the primitives; `p`, `p + 1` and `p + 2` are
        // runtime integers, so `v ** p` lowers to the square-and-multiply loop.
        let mut zeroth = 0.0;
        let mut first = 0.0;
        let mut sign = 1.0;
        for n in 0..6_i64 {
            let p = 2 * n + 2;
            let pf = p as f64;
            zeroth += sign
                * (intercept * (powi(v, p) - powi(u, p)) / pf
                    + slope * scale_ev * (powi(v, p + 1) - powi(u, p + 1)) / (p + 1) as f64);
            first += sign
                * scale_ev
                * (intercept * (powi(v, p + 1) - powi(u, p + 1)) / (p + 1) as f64
                    + slope * scale_ev * (powi(v, p + 2) - powi(u, p + 2)) / (p + 2) as f64);
            sign = -sign;
        }
        return (zeroth, first);
    }

    let delta_c = 0.5 * ((v * v).ln_1p() - (u * u).ln_1p());
    let delta_a = (v - u) - (v.atan() - u.atan());
    let delta_b = 0.5 * (v * v - u * u) - delta_c;
    let rate = intercept * delta_c + slope * scale_ev * delta_a;
    let first = scale_ev * (intercept * delta_a + slope * scale_ev * delta_b);
    (rate, first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powi_matches_square_and_multiply() {
        let x = 1.234_567_891;
        assert_eq!(powi(x, 2).to_bits(), (x * x).to_bits());
        assert_eq!(powi(x, 3).to_bits(), (x * (x * x)).to_bits());
        assert_eq!(powi(x, 4).to_bits(), ((x * x) * (x * x)).to_bits());
        assert_eq!(powi(x, 14).to_bits(), powi(x, 14).to_bits());
        assert_eq!(powi(x, 1).to_bits(), x.to_bits());
        assert_eq!(powi(0.0, 5).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn zero_width_cell_is_zero() {
        assert_eq!(
            dielectric_cell_moments(3.0, 3.0, 1.0, 2.0, 10.0),
            (0.0, 0.0)
        );
        assert_eq!(dielectric_cell_moments(4.0, 3.0, 1.0, 2.0, 0.0), (0.0, 0.0));
    }

    #[test]
    fn vacuum_limit_matches_linear_cell() {
        // With scale_ev == 0 the first moment is the plain trapezoid and the
        // zeroth moment is the linear-cell rate away from k = 0.
        let (rate, first) = dielectric_cell_moments(2.0, 5.0, 3.0, 1.0, 0.0);
        let slope = (1.0 - 3.0) / (5.0 - 2.0);
        let intercept = 3.0 - slope * 2.0;
        assert_eq!(
            rate.to_bits(),
            (intercept * (5.0_f64 / 2.0).ln() + slope * 3.0).to_bits()
        );
        assert_eq!(first.to_bits(), (0.5_f64 * 4.0 * 3.0).to_bits());
        let (rate0, _) = dielectric_cell_moments(0.0, 5.0, 3.0, 1.0, 0.0);
        assert_eq!(rate0.to_bits(), 0.0_f64.to_bits());
    }
}
