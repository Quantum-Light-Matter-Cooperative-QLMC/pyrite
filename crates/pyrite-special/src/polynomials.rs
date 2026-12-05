//! Orthogonal polynomial evaluation: physicists' Hermite `H_n` and
//! generalized Laguerre `L_n^alpha` (`scipy.special.eval_hermite`,
//! `scipy.special.eval_genlaguerre`).
//!
//! Both are evaluated with their three-term recurrences,
//! `H_{k+1} = 2x H_k - 2k H_{k-1}` and
//! `(k+1) L_{k+1} = (2k + 1 + alpha - x) L_k - (k + alpha) L_{k-1}`, which
//! are forward-stable for the dominant polynomial solution over the caller
//! ranges (Hermite modes `|u| <= ~20`, orders `<= ~24`; Laguerre `|l| <= ~8`,
//! `p <= ~8`, `u >= 0 <= ~200`). Checked against SciPy 1.18.1 there with
//! rtol `1e-12` (the recurrence error is `O(n eps)`); see
//! `tests/test_native_special_functions.py`.

/// Largest degree the recurrences accept before returning NaN.
pub const MAX_DEGREE: f64 = 1.0e5;

/// Physicists' Hermite polynomial `H_n(x)` for non-negative integer `n`.
///
/// Returns NaN for non-integral, negative or huge `n` and for non-finite
/// `x` other than the natural overflow; the Python binding turns invalid `n`
/// into a `ValueError`.
#[must_use]
pub fn eval_hermite(n: f64, x: f64) -> f64 {
    if n.is_nan() || x.is_nan() || !n.is_finite() {
        return f64::NAN;
    }
    let d = n.round();
    if d != n || d < 0.0 || d > MAX_DEGREE {
        return f64::NAN;
    }
    let n = d as usize;
    if n == 0 {
        return 1.0;
    }
    let (mut h0, mut h1) = (1.0, 2.0 * x);
    for k in 1..n {
        let h2 = 2.0 * x * h1 - 2.0 * k as f64 * h0;
        h0 = h1;
        h1 = h2;
    }
    h1
}

/// Generalized Laguerre polynomial `L_n^alpha(x)` for non-negative integer
/// `n` (`scipy.special.eval_genlaguerre`).
///
/// Returns NaN for non-integral, negative or huge `n`; the Python binding
/// turns invalid `n` into a `ValueError`.
#[must_use]
pub fn eval_genlaguerre(n: f64, alpha: f64, x: f64) -> f64 {
    if n.is_nan() || x.is_nan() || !n.is_finite() {
        return f64::NAN;
    }
    let d = n.round();
    if d != n || d < 0.0 || d > MAX_DEGREE {
        return f64::NAN;
    }
    let n = d as usize;
    if n == 0 {
        return 1.0;
    }
    let (mut l0, mut l1) = (1.0, 1.0 + alpha - x);
    for k in 1..n {
        let l2 =
            ((2.0 * k as f64 + 1.0 + alpha - x) * l1 - (k as f64 + alpha) * l0) / (k as f64 + 1.0);
        l0 = l1;
        l1 = l2;
    }
    l1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn low_degree_exact_values() {
        assert_eq!(eval_hermite(0.0, 3.7), 1.0);
        assert_eq!(eval_hermite(1.0, 3.7), 7.4);
        assert_eq!(eval_hermite(2.0, 3.0), 34.0);
        assert_eq!(eval_hermite(3.0, 2.0), 40.0);
        assert_eq!(eval_genlaguerre(0.0, 2.5, 1.25), 1.0);
        assert_eq!(eval_genlaguerre(1.0, 1.0, 3.0), -1.0);
        assert_eq!(eval_genlaguerre(2.0, 1.0, 3.0), -1.5);
        // L_2^alpha(x) = ((1+alpha)(2+alpha) - 2(2+alpha)x + x^2) / 2
        let alpha = 3.0;
        let x = 2.5;
        let want = ((1.0 + alpha) * (2.0 + alpha) - 2.0 * (2.0 + alpha) * x + x * x) / 2.0;
        assert!((eval_genlaguerre(2.0, alpha, x) - want).abs() < 1e-14);
    }

    #[test]
    fn invalid_degrees_are_nan() {
        assert!(eval_hermite(-1.0, 1.0).is_nan());
        assert!(eval_hermite(2.5, 1.0).is_nan());
        assert!(eval_genlaguerre(-1.0, 0.0, 1.0).is_nan());
        assert!(eval_genlaguerre(1.5, 0.0, 1.0).is_nan());
        assert!(eval_hermite(MAX_DEGREE * 2.0, 1.0).is_nan());
        assert!(eval_hermite(f64::NAN, 1.0).is_nan());
    }

    #[test]
    fn three_term_recurrence_holds() {
        for &x in &[-18.0, -3.5, 0.0, 2.25, 11.0, 19.5] {
            for n in 1..40 {
                let lhs = eval_hermite((n + 1) as f64, x);
                let rhs = 2.0 * x * eval_hermite(n as f64, x)
                    - 2.0 * n as f64 * eval_hermite((n - 1) as f64, x);
                let scale = lhs.abs().max(rhs.abs()).max(1e-300);
                assert!(
                    (lhs - rhs).abs() / scale < 1e-11,
                    "H recurrence at {x}, {n}"
                );
            }
        }
        for &alpha in &[-0.5, 0.0, 1.0, 7.5] {
            for &x in &[0.0, 0.5, 3.0, 37.0, 199.0] {
                for n in 1..30 {
                    let lhs = (n as f64 + 1.0) * eval_genlaguerre((n + 1) as f64, alpha, x);
                    let rhs = (2.0 * n as f64 + 1.0 + alpha - x)
                        * eval_genlaguerre(n as f64, alpha, x)
                        - (n as f64 + alpha) * eval_genlaguerre((n - 1) as f64, alpha, x);
                    let scale = lhs.abs().max(rhs.abs()).max(1e-300);
                    assert!(
                        (lhs - rhs).abs() / scale < 1e-10,
                        "L recurrence at {x}, {alpha}, {n}"
                    );
                }
            }
        }
    }
}
