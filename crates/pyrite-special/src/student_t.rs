//! Student-t quantile for integer degrees of freedom.
//!
//! The central mass `A(t) = P(|T| < t)` and its complement use the exact
//! finite sums of Abramowitz & Stegun 26.7.3-26.7.4 for integer `nu`, and the
//! algebraically identical positive tail sums (from
//! `sum_k a_k c^(2k) = 1/s` and `s * sum_k b_k c^(2k+1) = asin(c)`) where the
//! subtraction `1 - A` would lose precision. The quantile is a safeguarded
//! Newton solve. Original code; no third-party notice.

use std::f64::consts::PI;

/// Largest supported degrees of freedom.
pub const MAX_DF: u64 = 1_000;

/// Kahan-compensated accumulator for sums of positive terms.
#[derive(Default)]
struct Kahan {
    sum: f64,
    comp: f64,
}

impl Kahan {
    fn push(&mut self, x: f64) {
        let y = x - self.comp;
        let t = self.sum + y;
        self.comp = (t - self.sum) - y;
        self.sum = t;
    }

    fn value(&self) -> f64 {
        self.sum
    }
}

/// Student-t quantile function for integer degrees of freedom `df`.
///
/// Returns `t` with `P(T <= t) = p` for `1 <= df <= MAX_DF`.
///
/// # Errors
///
/// Returns an error when `df` lies outside `[1, MAX_DF]`, or when `p` is NaN
/// or not strictly inside `(0, 1)`.
pub fn t_ppf(p: f64, df: u64) -> Result<f64, &'static str> {
    if !(1..=MAX_DF).contains(&df) {
        return Err("df must be an integer in [1, 1000]");
    }
    if !(p > 0.0 && p < 1.0) {
        return Err("p must lie strictly inside (0, 1)");
    }
    if p == 0.5 {
        return Ok(0.0);
    }
    let (q, sign) = if p < 0.5 { (p, -1.0) } else { (1.0 - p, 1.0) };
    let t = if df == 1 {
        // tan(pi (0.5 - q)); the cotangent form avoids rounding pi (0.5 - q)
        // in the far tail, the direct form avoids it near q = 0.5.
        if q < 0.25 {
            1.0 / (PI * q).tan()
        } else {
            (PI * (0.5 - q)).tan()
        }
    } else if df == 2 {
        (1.0 - 2.0 * q) / (2.0 * q * (1.0 - q)).sqrt()
    } else {
        solve(q, df)?
    };
    Ok(sign * t)
}

/// Central mass `A(t) = P(|T| < t)` from the finite A&S 26.7.3/26.7.4 sums.
fn central_mass(t: f64, df: u64) -> f64 {
    let nu = df as f64;
    let denom = nu + t * t;
    let s = t / denom.sqrt();
    let c2 = nu / denom;
    let c = c2.sqrt();
    let even = df.is_multiple_of(2);
    let m = if even { df / 2 } else { (df - 1) / 2 };
    let mut acc = Kahan::default();
    let mut coeff = 1.0f64;
    let mut cp = 1.0f64;
    for k in 0..m {
        acc.push(coeff * cp);
        cp *= c2;
        coeff = if even {
            coeff * (2 * k + 1) as f64 / (2 * k + 2) as f64
        } else {
            coeff * (2 * k + 2) as f64 / (2 * k + 3) as f64
        };
    }
    if even {
        s * acc.value()
    } else {
        let theta = (t / nu.sqrt()).atan();
        (2.0 / PI) * (theta + s * c * acc.value())
    }
}

/// Tail mass `U(t) = 1 - A(t)` from the positive infinite tail sums.
///
/// Even `nu`: `U = s * sum_{k >= nu/2} a_k c2^k`; odd `nu`:
/// `U = (2/pi) s c sum_{k >= (nu-1)/2} b_k c2^k`. Terms stop once one falls
/// below `1e-17` of the running sum, capped at 2,000,000 terms.
fn tail_mass(t: f64, df: u64) -> f64 {
    let nu = df as f64;
    let denom = nu + t * t;
    let s = t / denom.sqrt();
    let c2 = nu / denom;
    let c = c2.sqrt();
    let even = df.is_multiple_of(2);
    let start = if even { df / 2 } else { (df - 1) / 2 };
    let mut acc = Kahan::default();
    let mut coeff = 1.0f64;
    let mut cp = 1.0f64;
    let mut k = 0u64;
    let mut terms = 0u64;
    loop {
        if k >= start {
            let term = coeff * cp;
            acc.push(term);
            terms += 1;
            if term <= 1e-17 * acc.value() || terms >= 2_000_000 {
                break;
            }
        }
        if k >= start + 2_000_000 {
            break;
        }
        k += 1;
        cp *= c2;
        coeff = if even {
            coeff * (2 * k - 1) as f64 / (2 * k) as f64
        } else {
            coeff * (2 * k) as f64 / (2 * k + 1) as f64
        };
    }
    if even {
        s * acc.value()
    } else {
        (2.0 / PI) * s * c * acc.value()
    }
}

/// Central mass and tail mass at `t >= 0`: `(A(t), U(t))`.
///
/// The finite `A` is used while `A <= 0.9` (so `U = 1 - A`); past that the
/// tail sum computes `U` directly without cancellation.
fn masses(t: f64, df: u64) -> (f64, f64) {
    let a = central_mass(t, df);
    if a <= 0.9 {
        (a, 1.0 - a)
    } else {
        (a, tail_mass(t, df))
    }
}

/// Ratio `r(nu) = Gamma((nu+1)/2) / Gamma(nu/2)` from its exact recurrence.
fn r_ratio(df: u64) -> f64 {
    let odd = !df.is_multiple_of(2);
    let mut r = if odd {
        1.0 / PI.sqrt()
    } else {
        PI.sqrt() / 2.0
    };
    let mut k = if odd { 1u64 } else { 2u64 };
    while k + 2 <= df {
        r *= (k + 1) as f64 / k as f64;
        k += 2;
    }
    r
}

/// Solve for `t >= 0` with upper tail `S(t) = q`, for `3 <= df <= MAX_DF`.
///
/// Solves `A(t) = 1 - 2q` when `q >= 0.25` and `ln U(t) = ln(2q)` otherwise,
/// by Newton steps safeguarded with bisection on a doubling bracket.
fn solve(q: f64, df: u64) -> Result<f64, &'static str> {
    let nu = df as f64;
    let c_nu = r_ratio(df) / (nu * PI).sqrt();
    let use_a = q >= 0.25;
    let two_q = 2.0 * q;
    let target = if use_a { 1.0 - 2.0 * q } else { two_q.ln() };
    let passed = |t: f64| {
        let (a, u) = masses(t, df);
        if use_a { a >= target } else { u <= two_q }
    };
    let mut lo = 0.0f64;
    let mut hi = 1.0f64;
    let mut doublings = 0;
    while !passed(hi) {
        lo = hi;
        hi *= 2.0;
        doublings += 1;
        if doublings > 200 {
            return Err("failed to bracket the Student-t quantile");
        }
    }
    let mut t = 0.5 * (lo + hi);
    for _ in 0..200 {
        let (a, u) = masses(t, df);
        let c2 = nu / (nu + t * t);
        let f = c_nu * c2.powf((nu + 1.0) / 2.0);
        let (residual, slope) = if use_a {
            (a - target, 2.0 * f)
        } else {
            (u.ln() - target, -2.0 * f / u)
        };
        let above = if use_a {
            residual > 0.0
        } else {
            residual < 0.0
        };
        if above {
            hi = t;
        } else {
            lo = t;
        }
        let mut t_new = t - residual / slope;
        if !(t_new > lo && t_new < hi) || !t_new.is_finite() {
            t_new = 0.5 * (lo + hi);
        }
        let dt = t_new - t;
        if dt.abs() <= 4.0 * f64::EPSILON * t || (hi - lo) <= 4.0 * f64::EPSILON * hi {
            return Ok(t_new);
        }
        t = t_new;
    }
    Ok(t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closed_forms_and_tabulated_quantiles() {
        for (p, df, expected) in [
            (0.75, 1u64, 1.0),
            (0.25, 1, -1.0),
            (0.75, 2, 0.816_496_580_927_726),
            (0.25, 2, -0.816_496_580_927_726),
        ] {
            let got = t_ppf(p, df).unwrap();
            assert!(
                (got - expected).abs() <= 1e-15,
                "p={p} df={df}: got {got}, expected {expected}"
            );
        }
        // Two-sided 95% quantiles t_{0.975, nu}.
        let cases = [
            (1u64, 12.706204736174698),
            (10, 2.228138851986273),
            (30, 2.042272456301238),
        ];
        for (df, expected) in cases {
            let got = t_ppf(0.975, df).unwrap();
            assert!(
                (got - expected).abs() <= 1e-12 * expected,
                "df={df}: got {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn median_and_symmetry() {
        for df in [1u64, 2, 3, 7, 10, 100, 1000] {
            assert_eq!(t_ppf(0.5, df).unwrap(), 0.0);
            // Exactly complementary probabilities negate exactly.
            for p in [0.25, 0.125, 0.375] {
                assert_eq!(
                    t_ppf(p, df).unwrap(),
                    -t_ppf(1.0 - p, df).unwrap(),
                    "df={df} p={p}"
                );
            }
            // Otherwise 1 - p rounds, so only approximate symmetry holds.
            for p in [0.4, 1e-6] {
                let a = t_ppf(p, df).unwrap();
                let b = t_ppf(1.0 - p, df).unwrap();
                assert!((a + b).abs() <= 1e-9 * a.abs(), "df={df} p={p}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn rejects_out_of_domain_inputs() {
        for p in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
            assert!(t_ppf(p, 5).is_err(), "p={p} should be rejected");
        }
        for df in [0u64, 1001, u64::MAX] {
            assert!(t_ppf(0.5, df).is_err(), "df={df} should be rejected");
        }
    }

    #[test]
    fn root_satisfies_the_tail_equation() {
        for df in [3u64, 4, 5, 7, 10, 30, 100, 1000] {
            for p in [
                1e-12,
                1e-6,
                0.01,
                0.1,
                0.24,
                0.3,
                0.49,
                0.7,
                0.9,
                0.999999999999,
            ] {
                let t = t_ppf(p, df).unwrap().abs();
                let (a, u) = masses(t, df);
                let q = p.min(1.0 - p);
                if q >= 0.25 {
                    let target = 1.0 - 2.0 * q;
                    assert!(
                        (a - target).abs() <= 1e-12,
                        "df={df} p={p}: A={a} target={target}"
                    );
                } else {
                    let target = 2.0 * q;
                    assert!(
                        (u - target).abs() <= 1e-12 * target,
                        "df={df} p={p}: U={u} target={target}"
                    );
                }
            }
        }
    }

    #[test]
    fn quantile_is_monotone_in_p() {
        for df in [3u64, 10, 1000] {
            let mut prev = t_ppf(1e-12, df).unwrap();
            for i in 1..199 {
                let p = 10f64.powf(-12.0 + 12.0 * i as f64 / 199.0);
                let cur = t_ppf(p, df).unwrap();
                assert!(cur > prev, "df={df} p={p}: {prev} then {cur}");
                prev = cur;
            }
        }
    }
}
