// Adapted from SciPy 1.18.1's scipy/optimize/_optimize.py (BSD-3-Clause).
// optimize.py module by Travis E. Oliphant.
// You may copy and use this module as you see fit with no
// guarantee implied provided you keep this notice in all copies.

//! SciPy's bounded scalar minimizer (Brent's method).

/// The numerical exit status of SciPy's bounded scalar minimizer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BoundedStatus {
    /// The active interval satisfies the tolerance test.
    Converged,
    /// The function evaluation budget was exhausted.
    MaxEvaluations,
    /// The incumbent or last objective value is NaN.
    Nan,
}

/// A minimizer input or callback error.
#[derive(Debug, PartialEq)]
pub enum BoundedError<E> {
    /// Both bounds must be finite.
    NonFiniteBounds,
    /// The lower bound exceeds the upper bound.
    ReversedBounds,
    /// The objective failed at a trial point.
    Objective(E),
}

/// The final point, objective value and evaluation count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundedMinimum {
    /// Best point found.
    pub x: f64,
    /// Objective value at that point.
    pub fun: f64,
    /// Number of calls made, reported as both `nit` and `nfev` by SciPy.
    pub evaluations: usize,
    /// Exit status.
    pub status: BoundedStatus,
}

// NumPy's sign(x) + (x == 0) chooses the positive direction on either zero.
fn direction(x: f64) -> f64 {
    if x == 0.0 { 1.0 } else { x.signum() }
}

/// Minimize an objective on finite bounds using SciPy's bounded Brent steps.
///
/// The trial-point arithmetic uses separate operations as in SciPy's Python
/// and NumPy scalar expressions. The callback is evaluated once per trial.
///
/// # Errors
/// Returns an error for invalid bounds or a failed objective evaluation.
pub fn minimize_bounded<E>(
    mut objective: impl FnMut(f64) -> Result<f64, E>,
    mut a: f64,
    mut b: f64,
    xatol: f64,
    max_evaluations: usize,
) -> Result<BoundedMinimum, BoundedError<E>> {
    if !a.is_finite() || !b.is_finite() {
        return Err(BoundedError::NonFiniteBounds);
    }
    if a > b {
        return Err(BoundedError::ReversedBounds);
    }

    let sqrt_eps = 2.2e-16_f64.sqrt();
    let golden_mean = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut xf = a + golden_mean * (b - a);
    let mut fx = objective(xf).map_err(BoundedError::Objective)?;
    let (mut fulc, mut ffulc) = (xf, fx);
    let (mut nfc, mut fnfc) = (xf, fx);
    let (mut rat, mut e): (f64, f64) = (0.0, 0.0);
    let mut evaluations = 1;
    let mut fu = f64::INFINITY;
    let mut status = BoundedStatus::Converged;

    loop {
        let xm = 0.5 * (a + b);
        let tol1 = sqrt_eps * xf.abs() + xatol / 3.0;
        let tol2 = 2.0 * tol1;
        // The comparison also terminates when either operand is NaN.
        if (xf - xm).abs().partial_cmp(&(tol2 - 0.5 * (b - a))) != Some(std::cmp::Ordering::Greater)
        {
            break;
        }

        let mut golden = true;
        if e.abs() > tol1 {
            let r = (xf - nfc) * (fx - ffulc);
            let q = (xf - fulc) * (fx - fnfc);
            let mut p = (xf - fulc) * q - (xf - nfc) * r;
            let q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            let q = q.abs();
            let r = e;
            e = rat;
            if p.abs() < (0.5 * q * r).abs() && p > q * (a - xf) && p < q * (b - xf) {
                rat = (p + 0.0) / q;
                let x = xf + rat;
                if (x - a) < tol2 || (b - x) < tol2 {
                    rat = tol1 * direction(xm - xf);
                }
                golden = false;
            }
        }
        if golden {
            e = if xf >= xm { a - xf } else { b - xf };
            rat = golden_mean * e;
        }

        let abs_rat = rat.abs();
        let step = if abs_rat > tol1 || abs_rat.is_nan() {
            abs_rat
        } else {
            tol1
        };
        let x = xf + direction(rat) * step;
        fu = objective(x).map_err(BoundedError::Objective)?;
        evaluations += 1;

        if fu <= fx {
            if x >= xf {
                a = xf;
            } else {
                b = xf;
            }
            (fulc, ffulc) = (nfc, fnfc);
            (nfc, fnfc) = (xf, fx);
            (xf, fx) = (x, fu);
        } else {
            if x < xf {
                a = x;
            } else {
                b = x;
            }
            if fu <= fnfc || nfc == xf {
                (fulc, ffulc) = (nfc, fnfc);
                (nfc, fnfc) = (x, fu);
            } else if fu <= ffulc || fulc == xf || fulc == nfc {
                (fulc, ffulc) = (x, fu);
            }
        }

        // SciPy checks the budget after evaluating and updating the incumbent.
        if evaluations >= max_evaluations {
            status = BoundedStatus::MaxEvaluations;
            break;
        }
    }
    if xf.is_nan() || fx.is_nan() || fu.is_nan() {
        status = BoundedStatus::Nan;
    }
    Ok(BoundedMinimum {
        x: xf,
        fun: fx,
        evaluations,
        status,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parabolic_minimum_matches_scipy() {
        let result = minimize_bounded(
            |x| Ok::<_, ()>((x - 0.25) * (x - 0.25)),
            -2.0,
            3.0,
            1e-11,
            500,
        );
        let result = result.unwrap();
        assert_eq!(result.x.to_bits(), 0x3fcf_ffff_ffff_fffc);
        assert_eq!(result.fun.to_bits(), 0x3950_0000_0000_0000);
        assert_eq!(result.evaluations, 6);
        assert_eq!(result.status, BoundedStatus::Converged);
    }

    #[test]
    fn budget_is_checked_after_the_first_step() {
        let mut points = Vec::new();
        let limited = minimize_bounded(
            |x| {
                points.push(x);
                Ok::<_, ()>(x)
            },
            0.0,
            1.0,
            1e-5,
            1,
        )
        .unwrap();
        assert_eq!(limited.status, BoundedStatus::MaxEvaluations);
        assert_eq!(limited.evaluations, 2);
        assert_eq!(
            points.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            [0x3fd8_7221_91a0_2d60, 0x3fe3_c6ef_372f_e94f]
        );
    }

    #[test]
    fn objective_failure_stops_iteration() {
        assert_eq!(
            minimize_bounded(|_| Err("callback failed"), -1.0, 1.0, 1e-5, 500),
            Err(BoundedError::Objective("callback failed")),
        );
    }
}
