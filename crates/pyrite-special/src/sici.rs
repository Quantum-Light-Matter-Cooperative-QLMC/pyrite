// Port of include/xsf/cephes/sici.h (and its polevl/p1evl helpers) from
// SciPy 1.18.1's xsf submodule
// (f7b85f505a94fd398024478d2e747b01dd2d7a6d).
// Cephes Math Library, Copyright 1984, 1987, 1989 by Stephen L. Moshier.
// Translated into C++ by SciPy developers.
// The original Cephes BSD-3-Clause notice is in THIRD-PARTY-NOTICES.md.
//
// BSD 3-Clause License
//
// Copyright (c) 2024, SciPy
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice, this
//    list of conditions and the following disclaimer.
//
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
//
// 3. Neither the name of the copyright holder nor the names of its
//    contributors may be used to endorse or promote products derived from
//    this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
// FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
// DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
// CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
// OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

//! Sine and cosine integrals, `scipy.special.sici`.
//!
//! The installed build splits at `|x| = 4` (power series in `x*x`) and
//! `|x| = 8` (Cephes rational auxiliary fits in `z = 1/x**2`, split at 8),
//! with `+inf` handled up front. Every Horner step the build compiles as a
//! fused multiply-add goes through the `scipy` rounding site; the `p1evl`
//! starts and the combines are plain operations.

// Keep the full-precision decimal representations of the reference coefficients.
#![allow(clippy::excessive_precision)]

use pyrite_reference::{Site, fma};

/// `pi / 2`.
const PIO2: f64 = f64::from_bits(0x3ff921fb54442d18);
/// Euler's constant `gamma`.
const EUL: f64 = f64::from_bits(0x3fe2788cfc6fb619);

// Power series in `z = x*x` for `0 < |x| <= 4`, coefficients in descending
// degree (the series accumulates `Si`/`Ci` directly, not through `p1evl`).
const SN: [f64; 6] = [
    -8.39167827910303864551e-11,
    4.62591714427012825951e-08,
    -9.75759303843632776253e-06,
    9.76945438170435378686e-04,
    -4.13470316229406567587e-02,
    1.00000000000000000000e0,
];
const SD: [f64; 6] = [
    2.03269266195951927632e-12,
    1.27997891179943305339e-09,
    4.41827842801218880757e-07,
    9.96412122043875561964e-05,
    1.42085239326149893879e-02,
    1.00000000000000000000e0,
];
const CN: [f64; 6] = [
    2.02524002389102275837e-11,
    -1.35249504915790758220e-08,
    3.59325051419993093385e-06,
    -4.74007206873407920585e-04,
    2.89159652607555231474e-02,
    -1.00000000000000000000e0,
];
const CD: [f64; 6] = [
    4.07746040061880592424e-12,
    3.06780997581887816924e-09,
    1.23210355685883424390e-06,
    3.17442024775032747771e-04,
    5.10028056236446064586e-02,
    4.00000000000000000000e0,
];

// Cephes rational auxiliary fits in `z = 1/x**2` for `x > 4`, split at 8.
// The numerator `f` is `polevl(z, FN) / (x * p1evl(z, FD))` and `g` is
// `z * polevl(z, GN) / p1evl(z, GD)`; the denominators drop their implicit
// leading one, so they are stored without it.
const FN4: [f64; 7] = [
    4.23612862892216586994e0,
    5.45937717161812843388e0,
    1.62083287701538329132e0,
    1.67006611831323023771e-1,
    6.81020132472518137426e-3,
    1.08936580650328664411e-4,
    5.48900223421373614008e-7,
];
const FD4: [f64; 7] = [
    8.16496634205391016773e0,
    7.30828822505564552187e0,
    1.86792257950184183883e0,
    1.78792052963149907262e-1,
    7.01710668322789753610e-3,
    1.10034357153915731354e-4,
    5.48900252756255700982e-7,
];
const GN4: [f64; 8] = [
    8.71001698973114191777e-2,
    6.11379109952219284151e-1,
    3.97180296392337498885e-1,
    7.48527737628469092119e-2,
    5.38868681462177273157e-3,
    1.61999794598934024525e-4,
    1.97963874140963632189e-6,
    7.82579040744090311069e-9,
];
const GD4: [f64; 7] = [
    1.64402202413355338886e0,
    6.66296701268987968381e-1,
    9.88771761277688796203e-2,
    6.22396345441768420760e-3,
    1.73221081474177119497e-4,
    2.02659182086343991969e-6,
    7.82579218933534490868e-9,
];
const FN8: [f64; 9] = [
    4.55880873470465315206e-1,
    7.13715274100146711374e-1,
    1.60300158222319456320e-1,
    1.16064229408124407915e-2,
    3.49556442447859055605e-4,
    4.86215430826454749482e-6,
    3.20092790091004902806e-8,
    9.41779576128512936592e-11,
    9.70507110881952024631e-14,
];
const FD8: [f64; 8] = [
    9.17463611873684053703e-1,
    1.78685545332074536321e-1,
    1.22253594771971293032e-2,
    3.58696481881851580297e-4,
    4.92435064317881464393e-6,
    3.21956939101046018377e-8,
    9.43720590350276732376e-11,
    9.70507110881952025725e-14,
];
const GN8: [f64; 9] = [
    6.97359953443276214934e-1,
    3.30410979305632063225e-1,
    3.84878767649974295920e-2,
    1.71718239052347903558e-3,
    3.48941165502279436777e-5,
    3.47131167084116673800e-7,
    1.70404452782044526189e-9,
    3.85945925430276600453e-12,
    3.14040098946363334640e-15,
];
// The pinned xsf revision's `GD8[0]` is 1.6854889881101165; the older pinned
// literal in `src/pyrite/montecarlo/spectrum/cxr/_sine_integral.py` rounds to
// a different double, so keep the installed build's value here.
const GD8: [f64; 9] = [
    1.68548898811011649279e0,
    4.87852258695304967486e-1,
    4.67913194259625806320e-2,
    1.90284426674399523638e-3,
    3.68475504442561108162e-5,
    3.57043223443740838771e-7,
    1.72693748966316146741e-9,
    3.87830166023954706752e-12,
    3.14040098946363335242e-15,
];

/// Horner evaluation of `coeff` (descending degree) at `z`, every step fused.
fn polevl(z: f64, coeff: &[f64]) -> f64 {
    coeff[1..]
        .iter()
        .fold(coeff[0], |ans, &c| fma(Site::Scipy, ans, z, c))
}

/// Cephes `p1evl`: the leading coefficient is implicitly one, so the first
/// step is a plain `z + coeff[0]` and the rest are fused Horner steps.
fn p1evl(z: f64, coeff: &[f64]) -> f64 {
    coeff[1..]
        .iter()
        .fold(z + coeff[0], |ans, &c| fma(Site::Scipy, ans, z, c))
}

/// Sine and cosine integrals `Si(x)` and `Ci(x)` (`scipy.special.sici`).
///
/// `Si` is odd and `Ci` even; `Si(0) = 0`, `Ci(0) = -inf`,
/// `Si(+-inf) = +-pi/2`, and `Ci(-inf)` is NaN while `Ci(+inf) = 0`.
#[must_use]
pub fn sici(x: f64) -> (f64, f64) {
    if x.is_nan() {
        // The build's fused negations do not flip a NaN's sign: it propagates
        // the input NaN, quieted, to both outputs.
        let nan = f64::from_bits(x.to_bits() | (1 << 51));
        return (nan, nan);
    }
    let x_abs = if x < 0.0 { -x } else { x };
    if x == 0.0 {
        return (0.0, f64::NEG_INFINITY);
    }
    // The build compares against 1e9 and then against infinity, so only
    // +inf takes this branch; finite arguments above 1e9 use the rational fits.
    if x_abs > 1.0e9 && x_abs == f64::INFINITY {
        let si = if x < 0.0 { -PIO2 } else { PIO2 };
        let ci = if x < 0.0 { f64::NAN } else { 0.0 };
        return (si, ci);
    }
    if x_abs <= 4.0 {
        let z = x_abs * x_abs;
        let mag = (x_abs * polevl(z, &SN)) / polevl(z, &SD);
        let si = if x < 0.0 { -mag } else { mag };
        let ci_part = (z * polevl(z, &CN)) / polevl(z, &CD);
        let ci = (x_abs.ln() + EUL) + ci_part;
        return (si, ci);
    }
    let sin = x_abs.sin();
    let cos = x_abs.cos();
    let z = 1.0 / (x_abs * x_abs);
    let (fn_, fd, gn, gd) = if x_abs >= 8.0 {
        (&FN8[..], &FD8[..], &GN8[..], &GD8[..])
    } else {
        (&FN4[..], &FD4[..], &GN4[..], &GD4[..])
    };
    let f = polevl(z, fn_) / (x_abs * p1evl(z, fd));
    let g = (z * polevl(z, gn)) / p1evl(z, gd);
    // Si = pi/2 - f*cos - g*sin, each step fused as the build compiles it.
    let tail = fma(Site::Scipy, -f, cos, PIO2);
    let si = if x < 0.0 {
        fma(Site::Scipy, g, sin, -tail)
    } else {
        fma(Site::Scipy, -g, sin, tail)
    };
    // Ci = f*sin - g*cos, with the negated product as its own fused operand.
    let ci = fma(Site::Scipy, f, sin, -(g * cos));
    (si, ci)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known answers recorded from the installed `scipy.special.sici`, one
    /// per branch, as raw bits. They hold with the `scipy` site's contraction
    /// setting installed, which is what the reference build uses here.
    const KNOWN: &[(&str, f64, u64, u64)] = &[
        ("zero", 0.0, 0x0000000000000000, 0xfff0000000000000),
        ("tiny", 5e-324, 0x0000000000000001, 0xc0873ee7212e55d5),
        ("small", 0.5, 0x3fdf8f126a7a3cfb, 0xbfc6c1a0f21ca865),
        ("small-edge", 4.0, 0x3ffc21999d582bef, 0xbfc20bb032e12440),
        ("mid", 5.0, 0x3ff8cc84b4816003, 0xbfc852e514056bd1),
        ("mid-edge", 8.0, 0x3ff92fde85506872, 0x3fbf57d3b165b497),
        ("big", 16.0, 0x3ffa19d06841c43c, 0xbf8d14fd414e3afd),
        ("big-huge", 1.0e9, 0x3ff921fb540a98d4, 0x3e02c14a2d06ad71),
        ("huge", 1.7e308, 0x3ff921fb54442d18, 0x800284920d9842a4),
        ("inf", f64::INFINITY, 0x3ff921fb54442d18, 0x0000000000000000),
        ("neg-mid", -5.0, 0xbff8cc84b4816003, 0xbfc852e514056bd1),
        (
            "neg-inf",
            f64::NEG_INFINITY,
            0xbff921fb54442d18,
            0x7ff8000000000000,
        ),
    ];

    /// One sequential test for everything that reads the global rounding mask,
    /// so no concurrent test can flip it mid-assertion.
    #[test]
    fn sici_matches_the_reference_build() {
        let previous = pyrite_reference::mask();
        pyrite_reference::set_mask(Site::Scipy.bit());
        for &(name, x, si_bits, ci_bits) in KNOWN {
            let (si, ci) = sici(x);
            assert_eq!(si.to_bits(), si_bits, "si({name})");
            assert_eq!(ci.to_bits(), ci_bits, "ci({name})");
        }
        for bits in [
            0x7ff8000000000000u64,
            0xfff8000000000000,
            0x7ff8000000000001,
            0xfff8000000000001,
            0x7ff0000000000001,
            0xfff7ffffffffffff,
        ] {
            let x = f64::from_bits(bits);
            let (si, ci) = sici(x);
            assert_eq!(si.to_bits(), bits | (1 << 51));
            assert_eq!(ci.to_bits(), bits | (1 << 51));
        }
        for &x in &[1e-300, 0.5, 3.9, 4.0, 4.1, 7.9, 8.0, 100.0, 1e9, 1e300] {
            let (si_p, ci_p) = sici(x);
            let (si_n, ci_n) = sici(-x);
            assert_eq!(si_p.to_bits(), (-si_n).to_bits(), "Si odd at {x}");
            assert_eq!(ci_p.to_bits(), ci_n.to_bits(), "Ci even at {x}");
        }
        assert_eq!(sici(0.0), (0.0, f64::NEG_INFINITY));
        assert!(sici(f64::NAN).0.is_nan() && sici(f64::NAN).1.is_nan());
        // |x| <= 4 takes the series, 4 < |x| < 8 the 4-set fits, |x| >= 8 the
        // 8-set; only +inf takes the pi/2 branch.
        for &x in &[4.0, 4.0f64.next_up(), 8.0, 1.0e9, 1.1e9, 1e300] {
            let (si, _) = sici(x);
            assert!(si.is_finite(), "x = {x}");
        }
        let (si, ci) = sici(f64::INFINITY);
        assert_eq!(si, PIO2);
        assert_eq!(ci, 0.0);
        pyrite_reference::set_mask(previous);
    }
}
