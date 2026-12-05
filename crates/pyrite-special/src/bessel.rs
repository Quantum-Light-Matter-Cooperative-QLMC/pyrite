//! Bessel functions of the first kind and exponentially scaled modified
//! Bessel functions, for integer orders, in double precision.
//!
//! Algorithms (original code implementing the standard published methods, in
//! the Cephes `j0`/`jv` / DLMF 10.2, 10.19, 10.41 families):
//!
//! - `|x| <= 4`: power series in `x^2/4` with Neumaier compensated summation.
//! - `4 < |x| <= 40`: Chebyshev series of `J_0`/`J_1` on `[4, 40]` (degree 64;
//!   coefficients fitted at 60-digit precision from the defining series).
//! - `|x| > 40`: Hankel asymptotic expansion in `1/x`, truncated at its least
//!   term (error `~ exp(-2|x|)`, below machine precision for `|x| > 40`).
//! - `J_n` for `n <= |x|`: forward three-term recurrence from `J_0`, `J_1`
//!   (stable while `J` dominates `Y`); for `n > |x|`: Miller's backward
//!   recurrence started at `n + 60`, normalized with the identity
//!   `J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1`.
//! - `I_n(x) e^{-|x|}` (`ive`): the same structure in scaled form — for
//!   `x >= 30` and `4 n^2 <= x` the Hankel expansion of `I_n` directly,
//!   otherwise Miller's backward recurrence from `sqrt(n^2 + 40 x)` in
//!   scaled form, anchored at the directly computed `ive(0, x)`.
//!
//! Checked against SciPy 1.18.1 over the caller ranges (`jv`: integer orders
//! `|n| <= 124`, `0 <= x <= 2.6e3` plus `x` up to `1e9`; `ive`: `|n| <= 64`,
//! `0 <= x <= 1.5e5`) with rtol `1e-12`, atol `1e-14`; near zeros of `J` at
//! large `x` the phase rounding of `x - pi/4` bounds the relative error
//! while the absolute error stays below `1e-11`.
//! See `tests/test_native_special_functions.py`.

// Keep the full-precision decimal coefficient literals for direct comparison
// with the 60-digit fits they were rounded from.
#![allow(clippy::excessive_precision)]

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

// Chebyshev coefficients of J_0 on [4, 40] (degree 64), fitted at 60-digit
// precision from the defining power series.
static J0_CHEB: [f64; 65] = [
    -0.01725219598741589,
    0.07119297603305588,
    -0.041036316785272385,
    0.07584643143604235,
    -0.05747454405723654,
    0.07380117966103954,
    -0.07128794471830509,
    0.04485490620404681,
    -0.057696542425117035,
    -0.018750021733978012,
    0.001579283745282275,
    -0.06709192456800796,
    0.06316868941897315,
    -0.011132311409336385,
    0.02064821400833958,
    0.06806087340386036,
    -0.06841543598668351,
    -0.05052014374157652,
    0.047543316047177014,
    0.02080091130113093,
    -0.018983283032786517,
    -0.005859588225297382,
    0.005250585568488296,
    0.0012353153337205545,
    -0.0010936603843819139,
    -0.00020516002097638463,
    0.00018012190971537282,
    2.7765893366930114e-05,
    -2.423240931379731e-05,
    -3.1375923542582013e-06,
    2.7265350392628633e-06,
    3.015615513459072e-07,
    -2.6123857900512837e-07,
    -2.5015057032571058e-08,
    2.1621913863941176e-08,
    1.812380145679159e-09,
    -1.5641072112856031e-09,
    -1.1583387620128299e-10,
    9.986328060911418e-11,
    6.586059993924889e-12,
    -5.67453106696196e-12,
    -3.3556647488221687e-13,
    2.8904306143973323e-13,
    1.541879641690756e-14,
    -1.3281062328046032e-14,
    -6.424971525583573e-16,
    5.535408952459078e-16,
    2.4400670065801528e-17,
    -2.1030899615023954e-17,
    -8.483571103567177e-19,
    7.316119815566018e-19,
    2.711122336988293e-20,
    -2.339673106007412e-20,
    -7.992787677859582e-22,
    6.903316323868304e-22,
    2.1810828336798917e-23,
    -1.8855046318169107e-23,
    -5.525807764686221e-25,
    4.781717787930577e-25,
    1.3034318556642185e-26,
    -1.129123121051056e-26,
    -2.869939846401979e-28,
    2.489974154222238e-28,
    5.798677805058477e-30,
    -5.13411077226195e-30,
];

// Chebyshev coefficients of J_1 on [4, 40] (degree 64).
static J1_CHEB: [f64; 65] = [
    -0.02157934670761024,
    0.07372976046664763,
    -0.03524836274488094,
    0.06461057895880933,
    -0.009966218932866823,
    0.03906633715559308,
    0.031034436434377366,
    -0.008458959323276978,
    0.06592158570419154,
    -0.059744774812269905,
    0.047171563970213534,
    -0.057990015095289595,
    -0.03482967716846285,
    0.02623490413000793,
    -0.050909682537504296,
    0.058354348142980614,
    0.06252510646892964,
    -0.06327309361112342,
    -0.032901831709603785,
    0.03181353848323062,
    0.011011203259450401,
    -0.010371534922961643,
    -0.0026611692662434896,
    0.002463229800009747,
    0.0004957476977090385,
    -0.0004531978916753566,
    -7.41412494475855e-05,
    6.715429194683157e-05,
    9.156430653204829e-06,
    -8.235425918315622e-06,
    -9.535891549604859e-07,
    8.530242125605873e-07,
    8.512285523097238e-08,
    -7.582406834653583e-08,
    -6.599020555121503e-09,
    5.8587173616864e-09,
    4.491244558530039e-10,
    -3.977114834560126e-10,
    -2.7081479641159534e-11,
    2.3933479115802856e-11,
    1.4581136658483155e-12,
    -1.2866589595836355e-12,
    -7.05780530595613e-14,
    6.220866046845276e-14,
    3.089529821219264e-15,
    -2.7209775797722747e-15,
    -1.2295594157252238e-16,
    1.0823144037347662e-16,
    4.469779882218919e-18,
    -3.933357573317805e-18,
    -1.4905327416765564e-19,
    1.3115343532998285e-19,
    4.5769915950142734e-21,
    -4.027677461556511e-21,
    -1.2987225972525765e-22,
    1.1431233276447062e-22,
    3.4161356662914095e-24,
    -3.007955437463405e-24,
    -8.354258468466453e-26,
    7.359602542999344e-26,
    1.9046152465959944e-27,
    -1.678823625605476e-27,
    -4.0595706996128386e-29,
    3.507934235282308e-29,
    8.099280921342203e-31,
];

/// Largest order the recurrences accept before returning NaN.
pub const MAX_ORDER: f64 = 1.0e6;

/// `(-1)^m`.
fn sign_pow(m: usize) -> f64 {
    if m.is_multiple_of(2) { 1.0 } else { -1.0 }
}

/// Chebyshev series `sum c_k T_k(t)` with `t = (2x - a - b) / (b - a)`, by
/// Clenshaw's recurrence.
fn clenshaw(coeffs: &[f64], a: f64, b: f64, x: f64) -> f64 {
    let t = (2.0 * x - a - b) / (b - a);
    let n = coeffs.len() - 1;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for k in (1..=n).rev() {
        let b0 = 2.0 * t * b1 - b2 + coeffs[k];
        b2 = b1;
        b1 = b0;
    }
    t * b1 - b2 + coeffs[0]
}

/// Accumulate `term` into `(sum, comp)` with Neumaier compensation.
fn accumulate(sum: &mut f64, comp: &mut f64, term: f64) {
    let s = *sum + term;
    if sum.abs() >= term.abs() {
        *comp += (*sum - s) + term;
    } else {
        *comp += (term - s) + *sum;
    }
    *sum = s;
}

/// `J_n(x)` by the power series in `x^2/4`, compensated. Small `|x|` only.
fn jv_series(n: usize, x: f64) -> f64 {
    let mut term = 1.0;
    for k in 1..=n {
        term *= (x / 2.0) / k as f64;
    }
    let q = x * x / 4.0;
    let (mut sum, mut comp) = (term, 0.0);
    let mut k = 0;
    loop {
        k += 1;
        term *= -q / (k as f64 * (n + k) as f64);
        if term == 0.0 {
            break;
        }
        accumulate(&mut sum, &mut comp, term);
        if k > 2000 {
            break;
        }
    }
    sum + comp
}

/// Hankel asymptotic expansion of `J_nu(x)` for `x > 0`, truncated at the
/// least term: `J_nu ~ sqrt(2/(pi x)) (P cos(chi) - Q sin(chi))` with
/// `chi = x - nu pi/2 - pi/4`.
fn hankel_j(nu: f64, x: f64) -> f64 {
    let mu = 4.0 * nu * nu;
    let chi = x - nu * FRAC_PI_2 - FRAC_PI_4;
    let (mut p, mut q) = (1.0, 0.0);
    let mut a = 1.0;
    let mut prev = f64::INFINITY;
    let mut k = 0;
    loop {
        k += 1;
        let odd = (2 * k - 1) as f64;
        a *= (mu - odd * odd) / (8.0 * k as f64);
        if !a.is_finite() {
            break;
        }
        let term = sign_pow(k / 2) * a / x.powi(k as i32);
        if k.is_multiple_of(2) {
            p += term;
        } else {
            q += term;
        }
        let cur = term.abs();
        if cur < 1e-18 * p.abs().max(q.abs()) || cur >= prev || k > 1000 {
            break;
        }
        prev = cur;
    }
    (2.0 / (PI * x)).sqrt() * (p * chi.cos() - q * chi.sin())
}

/// `J_0(x)` for `x >= 0`.
fn j0_nonneg(x: f64) -> f64 {
    if x <= 4.0 {
        jv_series(0, x)
    } else if x <= 40.0 {
        clenshaw(&J0_CHEB, 4.0, 40.0, x)
    } else {
        hankel_j(0.0, x)
    }
}

/// `J_1(x)` for `x >= 0`.
fn j1_nonneg(x: f64) -> f64 {
    if x <= 4.0 {
        jv_series(1, x)
    } else if x <= 40.0 {
        clenshaw(&J1_CHEB, 4.0, 40.0, x)
    } else {
        hankel_j(1.0, x)
    }
}

/// Forward three-term recurrence for `J_n(x)`, `n <= x`, from `J_0`, `J_1`.
fn forward_j(n: usize, x: f64) -> f64 {
    let (mut a, mut b) = (j0_nonneg(x), j1_nonneg(x));
    for k in 1..n {
        let c = (2.0 * k as f64 / x) * b - a;
        a = b;
        b = c;
    }
    if n == 0 { a } else { b }
}

/// Miller's backward recurrence for `J_n(x)`, `n > x`, normalized with
/// `J_0(x) + 2 sum_{k >= 1} J_{2k}(x) = 1`. Only called for `x > 4`; the
/// rescale guard keeps the downward pass finite (the linear recurrence
/// absorbs it into the final normalization).
fn miller_j(n: usize, x: f64) -> f64 {
    let m = n + 60;
    let mut y = vec![0.0f64; m + 2];
    y[m] = 1.0;
    for k in (1..=m).rev() {
        // Rescale the whole vector: the final value is the ratio y[n]/norm,
        // so a uniform rescale cancels, but a partial one would not.
        if y[k].abs() > 1e250 || y[k + 1].abs() > 1e250 {
            for v in y.iter_mut() {
                *v *= 1e-250;
            }
        }
        y[k - 1] = (2.0 * k as f64 / x) * y[k] - y[k + 1];
    }
    let mut norm = y[0];
    let mut k = 2;
    while k <= m {
        norm += 2.0 * y[k];
        k += 2;
    }
    y[n] / norm
}

/// Bessel function of the first kind `J_v(x)` for integer order `v`
/// (`scipy.special.jv` restricted to integral `v`, the only kind the
/// channeling callers use).
///
/// Returns NaN for non-integral or non-finite `v` and for orders beyond
/// [`MAX_ORDER`]; the Python binding turns those into `ValueError`s.
#[must_use]
pub fn jv(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || !v.is_finite() {
        return f64::NAN;
    }
    if x.is_infinite() {
        // SciPy's jv/ive return NaN at infinite arguments.
        return f64::NAN;
    }
    let n = v.round();
    if n != v || n.abs() > MAX_ORDER {
        return f64::NAN;
    }
    let n_i = n.abs() as i64;
    let odd = n_i % 2 == 1;
    // J_{-n}(x) = (-1)^n J_n(x) and J_n(-x) = (-1)^n J_n(x) apply independently.
    let mut sign = 1.0;
    if v < 0.0 && odd {
        sign = -sign;
    }
    if x < 0.0 && odd {
        sign = -sign;
    }
    let x_abs = x.abs();
    let n = n_i as usize;
    if x_abs == 0.0 {
        return if n == 0 { sign } else { 0.0 };
    }
    let value = if n == 0 {
        j0_nonneg(x_abs)
    } else if x_abs <= 4.0 {
        jv_series(n, x_abs)
    } else if n as f64 <= x_abs {
        forward_j(n, x_abs)
    } else {
        miller_j(n, x_abs)
    };
    sign * value
}

/// `J_0(x)` (`scipy.special.j0`).
#[must_use]
pub fn j0(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        // SciPy's j0 returns NaN at infinite arguments.
        return f64::NAN;
    }
    j0_nonneg(x.abs())
}

/// `I_n(x) e^{-x}` for `x >= 0` by the scaled power series, compensated.
fn ive_series(n: usize, x: f64) -> f64 {
    let mut term = (-x).exp();
    for k in 1..=n {
        term *= (x / 2.0) / k as f64;
    }
    let q = x * x / 4.0;
    let (mut sum, mut comp) = (term, 0.0);
    let mut k = 0;
    loop {
        k += 1;
        term *= q / (k as f64 * (n + k) as f64);
        if term == 0.0 {
            break;
        }
        accumulate(&mut sum, &mut comp, term);
        if k > 2000 {
            break;
        }
    }
    sum + comp
}

/// Hankel asymptotic expansion of `I_nu(x) e^{-x}` for `x > 0`, truncated at
/// the least term: `I_nu e^{-x} ~ (1/sqrt(2 pi x)) sum (-1)^k a_k / x^k`.
fn hankel_ive(nu: f64, x: f64) -> f64 {
    let mu = 4.0 * nu * nu;
    let (mut s, mut a) = (1.0, 1.0);
    let mut prev = f64::INFINITY;
    let mut k = 0;
    loop {
        k += 1;
        let odd = (2 * k - 1) as f64;
        a *= (mu - odd * odd) / (8.0 * k as f64);
        if !a.is_finite() {
            break;
        }
        let term = sign_pow(k) * a / x.powi(k as i32);
        s += term;
        let cur = term.abs();
        if cur < 1e-18 * s.abs() || cur >= prev || k > 1000 {
            break;
        }
        prev = cur;
    }
    s / (2.0 * PI * x).sqrt()
}

/// `ive(0, x)` for `x >= 0`.
fn ive0_nonneg(x: f64) -> f64 {
    if x <= 40.0 {
        ive_series(0, x)
    } else {
        hankel_ive(0.0, x)
    }
}

/// Miller's backward recurrence for `ive(n, x)` in scaled form, anchored at
/// the directly computed `ive(0, x)`. Only called for `x > 4` and
/// `4 n^2 > x`; the start at `sqrt(n^2 + 40 x)` suppresses the `K`
/// contamination by `~ exp(-40)`, and the rescale guard keeps the downward
/// pass finite (the linear recurrence absorbs it into the normalization).
fn miller_i(n: usize, x: f64) -> f64 {
    let m = (((n as f64) * (n as f64) + 40.0 * x).sqrt().ceil() as usize) + 8;
    let mut y = vec![0.0f64; m + 2];
    y[m] = 1.0;
    for k in (1..=m).rev() {
        // Rescale the whole vector: the result is the ratio y[n]/y[0], so a
        // uniform rescale cancels, but a partial one would not.
        if y[k].abs() > 1e250 || y[k + 1].abs() > 1e250 {
            for v in y.iter_mut() {
                *v *= 1e-250;
            }
        }
        y[k - 1] = (2.0 * k as f64 / x) * y[k] + y[k + 1];
    }
    y[n] * ive0_nonneg(x) / y[0]
}

/// Exponentially scaled modified Bessel function `I_v(x) e^{-|x|}`
/// (`scipy.special.ive`) for integer order `v`.
///
/// Returns NaN for non-integral or non-finite `v` and for orders beyond
/// [`MAX_ORDER`]; the Python binding turns those into `ValueError`s.
#[must_use]
pub fn ive(v: f64, x: f64) -> f64 {
    if v.is_nan() || x.is_nan() || !v.is_finite() {
        return f64::NAN;
    }
    if x.is_infinite() {
        // SciPy's jv/ive return NaN at infinite arguments.
        return f64::NAN;
    }
    let n = v.round();
    if n != v || n.abs() > MAX_ORDER {
        return f64::NAN;
    }
    let n = n.abs() as usize;
    let mut sign = 1.0;
    if x < 0.0 && !n.is_multiple_of(2) {
        sign = -1.0;
    }
    let x_abs = x.abs();
    if x_abs == 0.0 {
        return if n == 0 { 1.0 } else { 0.0 };
    }
    let value = if x_abs <= 4.0 {
        ive_series(n, x_abs)
    } else if n == 0 {
        ive0_nonneg(x_abs)
    } else if x_abs >= 30.0 && 4.0 * (n as f64) * (n as f64) <= x_abs {
        hankel_ive(n as f64, x_abs)
    } else {
        miller_i(n, x_abs)
    };
    sign * value
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_arguments() {
        assert_eq!(j0(0.0), 1.0);
        assert_eq!(j0(-0.0), 1.0);
        assert_eq!(jv(0.0, 0.0), 1.0);
        assert_eq!(jv(1.0, 0.0), 0.0);
        assert_eq!(jv(-3.0, 0.0), 0.0);
        assert_eq!(ive(0.0, 0.0), 1.0);
        assert_eq!(ive(2.0, 0.0), 0.0);
        assert_eq!(ive(3.0, -5.0), -ive(3.0, 5.0));
        assert_eq!(jv(3.0, -5.0), -jv(3.0, 5.0));
        assert_eq!(jv(-2.0, 7.0), jv(2.0, 7.0));
        assert_eq!(jv(-3.0, 7.0), -jv(3.0, 7.0));
    }

    #[test]
    fn known_values() {
        assert!((j0(1.0) - 0.765_197_686_557_966_6).abs() < 1e-14);
        assert!((jv(1.0, 1.0) - 0.440_050_585_744_933_5).abs() < 1e-14);
        assert!((jv(2.0, 3.0) - 0.486_091_260_585_891_0).abs() < 1e-13);
        assert!((ive(0.0, 1.0) - 0.465_759_607_593_640_4).abs() < 2e-13);
        assert!((ive(1.0, 1.0) - 0.207_910_415_349_708_4).abs() < 2e-13);
    }

    #[test]
    fn invalid_orders_are_nan() {
        assert!(jv(0.5, 1.0).is_nan());
        assert!(ive(1.5, 1.0).is_nan());
        assert!(jv(f64::NAN, 1.0).is_nan());
        assert!(ive(2.0, f64::NAN).is_nan());
        assert!(jv(MAX_ORDER * 2.0, 1.0).is_nan());
        assert!(jv(2.0, f64::INFINITY).is_nan());
        assert!(ive(2.0, f64::INFINITY).is_nan());
        assert!(j0(f64::INFINITY).is_nan());
    }

    #[test]
    fn miller_start_is_accurate() {
        // miller_i with its sqrt(n^2 + 40x) start against a far-start Miller.
        fn miller_big(n: usize, x: f64) -> f64 {
            let m = n.max(x.ceil() as usize) + 400;
            let mut y = vec![0.0f64; m + 2];
            y[m] = 1.0;
            for k in (1..=m).rev() {
                if y[k].abs() > 1e250 || y[k + 1].abs() > 1e250 {
                    for v in y.iter_mut() {
                        *v *= 1e-250;
                    }
                }
                y[k - 1] = (2.0 * k as f64 / x) * y[k] + y[k + 1];
            }
            y[n] * ive0_nonneg(x) / y[0]
        }
        for &x in &[5.0f64, 39.9, 100.0, 250.0, 1000.0, 5000.0, 144_668.0] {
            for &frac in &[0.3, 0.7, 1.0, 2.0, 8.0] {
                let n = ((frac * x.sqrt()) as usize).max(1);
                if x >= 30.0 && 4.0 * (n as f64) * (n as f64) <= x {
                    continue; // hankel branch
                }
                let got = miller_i(n, x);
                let want = miller_big(n, x);
                let rel = (got - want).abs() / want.abs().max(1e-300);
                assert!(
                    rel < 1e-13,
                    "miller at x={x} n={n}: {got:e} vs {want:e} rel={rel:.2e}"
                );
            }
        }
    }

    #[test]
    fn three_term_recurrence_holds() {
        for &x in &[0.3, 1.7, 4.5, 12.0, 39.9, 41.0, 250.0, 2513.0] {
            for n in 1..40 {
                let lhs = jv((n - 1) as f64, x) + jv((n + 1) as f64, x);
                let rhs = (2.0 * n as f64 / x) * jv(n as f64, x);
                let scale = lhs.abs().max(rhs.abs()).max(1e-300);
                assert!(
                    (lhs - rhs).abs() / scale < 1e-12,
                    "J recurrence at {x}, {n}"
                );
                let lhs = ive((n - 1) as f64, x) - ive((n + 1) as f64, x);
                let rhs = (2.0 * n as f64 / x) * ive(n as f64, x);
                let scale = lhs.abs().max(rhs.abs()).max(1e-300);
                assert!(
                    (lhs - rhs).abs() / scale < 1e-12,
                    "I recurrence at {x}, {n}: {lhs} vs {rhs}"
                );
            }
        }
    }

    #[test]
    fn miller_normalization_identity() {
        // J_0(x) + 2 sum_{k>=1} J_{2k}(x) = 1 past every switch point.
        for &x in &[4.1, 5.0, 20.0, 40.0, 100.0] {
            let mut sum = jv(0.0, x);
            for k in 1..400 {
                sum += 2.0 * jv((2 * k) as f64, x);
            }
            assert!((sum - 1.0).abs() < 1e-10, "identity at {x}: {sum}");
        }
    }

    #[test]
    fn small_and_large_arguments() {
        assert!(jv(5.0, 1e-300).abs() < 1e-300);
        assert!((j0(1e-300) - 1.0).abs() < 1e-15);
        assert!(jv(30.0, 1e-9).abs() < 1e-260);
        assert!(ive(30.0, 1e-9).abs() < 1e-260);
        assert!(j0(1e9).abs() < 1e-3);
        assert!(jv(62.0, 2513.0).abs() < 0.1);
        assert!(ive(31.0, 144_668.0) < 2e-3 && ive(31.0, 144_668.0) > 1e-4);
        assert!(ive(0.0, 700.0) > 0.01 && ive(0.0, 700.0) < 0.02);
        assert_eq!(ive(0.0, 1e6), hankel_ive(0.0, 1e6));
    }
}
