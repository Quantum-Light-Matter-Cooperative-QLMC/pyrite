//! Airy function `Ai(x)` (`scipy.special.airy`'s first output, the only one
//! the channeling entry-state code reads), in double precision.
//!
//! Algorithms (original code implementing the standard published methods,
//! cf. Cephes `airy` / DLMF 9.2, 9.7):
//!
//! - `0 <= x <= 1`: Taylor series `Ai = Ai(0) f + Ai'(0) g` with
//!   `f = sum 3^k (1/3)_k x^{3k}/(3k)!`, `g = sum 3^k (2/3)_k x^{3k+1}/(3k)!`.
//! - `1 < x <= 12`: Chebyshev series of the scaled function
//!   `H(x) = exp(zeta) Ai(x)`, `zeta = 2/3 x^{3/2}`, on `[1, 12]` (degree 128),
//!   then `Ai = exp(-zeta) H(x)`; the scaling keeps the fit relative-accurate
//!   across the `e^{-zeta}` decay.
//! - `x > 12`: asymptotic expansion `Ai ~ exp(-zeta)/(2 sqrt(pi) x^{1/4})
//!   sum (-1)^k u_k zeta^{-k}` with `u_k = Gamma(3k+1/2)/(54^k k! Gamma(k+1/2))`,
//!   truncated at the least term (error `~ exp(-2 zeta)`, machine precision).
//! - `-12 <= x < 0`: Chebyshev series of `Ai` on `[-12, 0]` (degree 64).
//! - `x < -12`: oscillatory asymptotic expansion
//!   `Ai(-t) ~ (sin(zeta+pi/4) P - cos(zeta+pi/4) Q)/(sqrt(pi) t^{1/4})` with
//!   `P = sum (-1)^k u_{2k} zeta^{-2k}`, `Q = sum (-1)^k u_{2k+1} zeta^{-2k-1}`,
//!   truncated at the least term.
//!
//! Checked against SciPy 1.18.1 over the caller range `s in [-80, 24]` (the
//! `airy_wavefunction` check grid) and beyond, with rtol `1e-11`, atol
//! `1e-15` (absolute near the zeros of `Ai`); see
//! `tests/test_native_special_functions.py`.

// Keep the full-precision decimal coefficient literals for direct comparison
// with the 60-digit fits they were rounded from.
#![allow(clippy::excessive_precision)]

use std::f64::consts::PI;

// Chebyshev coefficients of Ai on [-12, 0] (degree 64), fitted at 60-digit
// precision from the Taylor series.
static AI_NEG_CHEB: [f64; 65] = [
    0.11625674895908672,
    0.161673328103282,
    0.17187955364392637,
    0.0593654784131617,
    0.004399846098362994,
    -0.07821051404740616,
    -0.12388367908383274,
    -0.035483138459118824,
    -0.02796284559878203,
    0.147329014570133,
    0.011056045598205593,
    0.01131287778957191,
    -0.09725413064670918,
    -0.06243257003050298,
    0.16216173870068587,
    -0.02366232176697138,
    -0.09219271560700508,
    0.05110848335150085,
    0.018538363912331473,
    -0.025739785246275276,
    0.003529617027657792,
    0.00607186416727982,
    -0.0029699038782676082,
    -0.0004337592794207956,
    0.0007699892726755002,
    -0.000153378666452355,
    -9.35256280725951e-05,
    5.331284562003189e-05,
    -4.919711234437227e-07,
    -7.74760178154533e-06,
    2.1824043919089206e-06,
    4.344936939370659e-07,
    -3.845901085118248e-07,
    4.73508203486859e-08,
    3.114154205890515e-08,
    -1.2722603733613805e-08,
    -8.548266581092726e-11,
    1.2560703108509957e-09,
    -2.857625860424897e-10,
    -4.619189991796849e-11,
    3.489121416961761e-11,
    -3.977914715276086e-12,
    -1.8859426324466917e-12,
    7.107275199480355e-13,
    -1.2955434873339672e-14,
    -4.765812711525631e-14,
    1.0764207573935447e-14,
    9.550386031561085e-16,
    -8.826177855966236e-16,
    1.1655427295811816e-16,
    3.0178917338428174e-17,
    -1.2667528454962084e-17,
    7.2218025259737105e-19,
    5.601172483033501e-19,
    -1.436747422532495e-19,
    -2.4974838943776675e-21,
    7.730871636599186e-21,
    -1.2789672028004779e-21,
    -1.4171103811763323e-22,
    8.500685595181478e-23,
    -8.468233280352151e-24,
    -2.3118756233840062e-24,
    7.660148460832731e-25,
    -2.6779089303870874e-26,
    -2.6260298132319685e-26,
];

// Chebyshev coefficients of H(x) = exp(2/3 x^(3/2)) Ai(x) on [1, 12] (degree 128).
static AI_POS_CHEB: [f64; 129] = [
    0.18913547197351374,
    -0.0492941101960158,
    0.015460278540419141,
    -0.005719107366918161,
    0.002268620193479235,
    -0.0009354969893504955,
    0.0003956375804414835,
    -0.0001704287013252137,
    7.449128977565553e-05,
    -3.2959339777223454e-05,
    1.474063679498952e-05,
    -6.657005621106362e-06,
    3.033519760686859e-06,
    -1.3940272909495926e-06,
    6.457223187234731e-07,
    -3.0136241367149194e-07,
    1.4165600994264946e-07,
    -6.70389069884916e-08,
    3.193116078408147e-08,
    -1.5302179573314364e-08,
    7.375683041403279e-09,
    -3.574586163241035e-09,
    1.7413778098679485e-09,
    -8.524685510522055e-10,
    4.192391754642914e-10,
    -2.070757912641506e-10,
    1.0270051342723103e-10,
    -5.113162370312412e-11,
    2.5549599794023197e-11,
    -1.2810494874762928e-11,
    6.443924365130685e-12,
    -3.2513115505076186e-12,
    1.6451915833182424e-12,
    -8.347475580312979e-13,
    4.246296463371201e-13,
    -2.1653194979445138e-13,
    1.1067111612346275e-13,
    -5.668851975947157e-14,
    2.9097513686362576e-14,
    -1.4964811794179937e-14,
    7.710791345943777e-15,
    -3.980150140280541e-15,
    2.0579549145355595e-15,
    -1.0657948885274578e-15,
    5.528158375642709e-16,
    -2.8716143999981575e-16,
    1.4937647195885443e-16,
    -7.780761075258026e-17,
    4.058081490838298e-17,
    -2.1191160788320245e-17,
    1.1079034469664724e-17,
    -5.7988441753203145e-18,
    3.038461180118409e-18,
    -1.59374984120995e-18,
    8.368032127291172e-19,
    -4.397913858743101e-19,
    2.313527473769548e-19,
    -1.218126433113884e-19,
    6.419272545651506e-20,
    -3.3856472551641284e-20,
    1.7870941230184478e-20,
    -9.440412841795965e-21,
    4.990694633391126e-21,
    -2.6402595507893158e-21,
    1.3977758965551999e-21,
    -7.40498096665848e-22,
    3.925513310927571e-22,
    -2.0823136017293244e-22,
    1.1052600255962114e-22,
    -5.870070123283736e-23,
    3.1194270152387493e-23,
    -1.6586380938750672e-23,
    8.824022022028973e-24,
    -4.696916600571339e-24,
    2.5014043160565975e-24,
    -1.3328259951255332e-24,
    7.105187070337957e-25,
    -3.789520956638944e-25,
    2.0220612398095679e-25,
    -1.0794441312045513e-25,
    5.764966574970826e-26,
    -3.0802024245971017e-26,
    1.6464283348421905e-26,
    -8.804059286282591e-27,
    4.709721776424735e-27,
    -2.5204349139967013e-27,
    1.3493343902042255e-27,
    -7.226427188081694e-28,
    3.871540649286156e-28,
    -2.0748968403386666e-28,
    1.1123927714122965e-28,
    -5.96575425316891e-29,
    3.200477798400414e-29,
    -1.7175261225651298e-29,
    9.219935370939954e-30,
    -4.950914391918049e-30,
    2.6593352409492746e-30,
    -1.428854813909346e-30,
    7.679408242793649e-31,
    -4.128472836744262e-31,
    2.2200900690623037e-31,
    -1.194177228758064e-31,
    6.425125611915679e-32,
    -3.4578551278434484e-32,
    1.8614100612452856e-32,
    -1.00227116455496e-32,
    5.398016626040063e-33,
    -2.9079501134493832e-33,
    1.566900594689604e-33,
    -8.44492433739367e-34,
    4.552479754531012e-34,
    -2.4546885547920837e-34,
    1.323851003486259e-34,
    -7.141253159719466e-35,
    3.853014836832741e-35,
    -2.079295655347056e-35,
    1.1223274649306058e-35,
    -6.059117459046636e-36,
    3.27178521842558e-36,
    -1.7670416352915347e-36,
    9.5455772523317e-37,
    -5.1579589850752174e-37,
    2.788489295220363e-37,
    -1.5093965807546696e-37,
    8.201595553111597e-38,
    -4.5123533219941035e-38,
    2.5842938722795954e-38,
    -1.6642180119360208e-38,
    6.964208148263579e-39,
];

/// `Ai(0) = 1/(3^(2/3) Gamma(2/3))`.
const AI0: f64 = 0.355_028_053_887_817_24;
/// `Ai'(0) = -1/(3^(1/3) Gamma(1/3))`.
const AIP0: f64 = -0.258_819_403_792_806_8;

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

/// `zeta = (2/3) x^(3/2)` for `x >= 0`.
fn zeta_of(x: f64) -> f64 {
    2.0 / 3.0 * x * x.sqrt()
}

/// `u_k = Gamma(3k + 1/2) / (54^k k! Gamma(k + 1/2))` by its recurrence
/// `u_k = u_{k-1} (3k-1/2)(3k-3/2)(3k-5/2) / (54 k (k-1/2))`, `u_0 = 1`.
fn airy_u_step(u: f64, k: usize) -> f64 {
    let kf = k as f64;
    u * (3.0 * kf - 0.5) * (3.0 * kf - 1.5) * (3.0 * kf - 2.5) / (54.0 * kf * (kf - 0.5))
}

/// Taylor series of `Ai(x)` for `0 <= x <= 1`: `Ai = Ai(0) f + Ai'(0) g`
/// with `f = sum 3^k (1/3)_k x^{3k}/(3k)!` and
/// `g = sum 3^k (2/3)_k x^{3k+1}/(3k+1)!` (DLMF 9.2.2-3).
fn airy_taylor(x: f64) -> f64 {
    let x3 = x * x * x;
    let (mut f, mut g) = (1.0, x);
    let (mut tf, mut tg) = (1.0, x);
    let mut k = 0;
    loop {
        k += 1;
        let kf = k as f64;
        tf *= x3 / ((3.0 * kf - 1.0) * (3.0 * kf));
        tg *= x3 / ((3.0 * kf) * (3.0 * kf + 1.0));
        if tf == 0.0 && tg == 0.0 {
            break;
        }
        f += tf;
        g += tg;
        if k > 200 {
            break;
        }
    }
    AI0 * f + AIP0 * g
}

/// Asymptotic expansion of `Ai(x)` for `x >= 12` (least-term truncated).
fn airy_pos_asymp(x: f64) -> f64 {
    let zeta = zeta_of(x);
    let (mut s, mut u) = (1.0, 1.0);
    let mut prev = f64::INFINITY;
    let mut k = 0;
    loop {
        k += 1;
        u = airy_u_step(u, k);
        if !u.is_finite() {
            break;
        }
        let term = if k.is_multiple_of(2) {
            u / zeta.powi(k as i32)
        } else {
            -u / zeta.powi(k as i32)
        };
        s += term;
        let cur = term.abs();
        if cur < 1e-18 * s.abs() || cur >= prev || k > 1000 {
            break;
        }
        prev = cur;
    }
    (-zeta).exp() / (2.0 * PI.sqrt() * x.sqrt().sqrt()) * s
}

/// Oscillatory asymptotic expansion of `Ai(x)` for `x <= -12` (least-term
/// truncated in each of P and Q).
fn airy_neg_asymp(x: f64) -> f64 {
    let t = -x;
    let zeta = zeta_of(t);
    let (mut p, mut q) = (1.0, 0.0);
    let mut u = 1.0;
    let mut prevp = f64::INFINITY;
    let mut prevq = f64::INFINITY;
    let mut k = 0;
    loop {
        k += 1;
        u = airy_u_step(u, k);
        if !u.is_finite() {
            break;
        }
        let zk = zeta.powi(k as i32);
        if k.is_multiple_of(2) {
            let term = if (k / 2).is_multiple_of(2) {
                u / zk
            } else {
                -u / zk
            };
            p += term;
            let cur = term.abs();
            if cur < 1e-18 * p.abs() || cur >= prevp || k > 1000 {
                break;
            }
            prevp = cur;
        } else {
            let term = if ((k - 1) / 2).is_multiple_of(2) {
                u / zk
            } else {
                -u / zk
            };
            q += term;
            let cur = term.abs();
            if cur < 1e-18 * q.abs().max(1e-300) || cur >= prevq || k > 1000 {
                break;
            }
            prevq = cur;
        }
    }
    let chi = zeta + std::f64::consts::FRAC_PI_4;
    (chi.sin() * p - chi.cos() * q) / (PI.sqrt() * t.sqrt().sqrt())
}

/// Airy function `Ai(x)` (`scipy.special.airy` output index 0, the only one
/// the channeling entry-state code reads).
#[must_use]
pub fn airy_ai(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() {
        // SciPy's airy returns NaN at infinite arguments.
        return f64::NAN;
    }
    // Beyond this the amplitude is below 1e-38 and zeta would overflow.
    if x.abs() > 1e150 {
        return 0.0;
    }
    if x >= 12.0 {
        airy_pos_asymp(x)
    } else if x >= 1.0 {
        (-zeta_of(x)).exp() * clenshaw(&AI_POS_CHEB, 1.0, 12.0, x)
    } else if x >= 0.0 {
        airy_taylor(x)
    } else if x >= -12.0 {
        clenshaw(&AI_NEG_CHEB, -12.0, 0.0, x)
    } else {
        airy_neg_asymp(x)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values() {
        assert!((airy_ai(0.0) - AI0).abs() < 1e-17);
        assert!((airy_ai(1.0) - 0.135_292_416_312_881_4).abs() < 1e-14);
        assert!((airy_ai(-1.0) - 0.535_560_883_292_352_1).abs() < 1e-13);
        assert!((airy_ai(-2.338_107_410_459_767) - 0.0).abs() < 1e-12);
        assert!(airy_ai(24.0) > 0.0 && airy_ai(24.0) < 1e-15);
        assert!(airy_ai(1e6) == 0.0);
        assert!(airy_ai(-80.0).abs() < 0.2);
        assert!(airy_ai(f64::NAN).is_nan());
        assert!(airy_ai(f64::INFINITY).is_nan());
        assert_eq!(airy_ai(1e200), 0.0);
        assert_eq!(airy_ai(-1e200), 0.0);
    }

    #[test]
    fn ode_residual_is_small() {
        // Ai''(x) = x Ai(x): central difference on a fine grid, away from
        // the switch points, must reproduce x Ai(x).
        for &x in &[-11.5, -3.0, 0.0, 0.5, 5.5, 11.5, 12.5, 30.0] {
            let h = 1e-4;
            let d2 = (airy_ai(x + h) - 2.0 * airy_ai(x) + airy_ai(x - h)) / (h * h);
            let want = x * airy_ai(x);
            let scale = d2.abs().max(want.abs()).max(1e-2);
            assert!(
                (d2 - want).abs() / scale < 1e-4,
                "ODE at {x}: {d2} vs {want}"
            );
        }
    }

    #[test]
    fn branches_agree_at_switch_points() {
        for &x in &[1.0, 12.0, -12.0] {
            let h = 1e-12;
            let (lo, hi) = (airy_ai(x - h), airy_ai(x + h));
            assert!(
                (lo - hi).abs() < 1e-8 * lo.abs().max(1e-12),
                "branch jump at {x}: {lo} vs {hi}"
            );
        }
    }
}
