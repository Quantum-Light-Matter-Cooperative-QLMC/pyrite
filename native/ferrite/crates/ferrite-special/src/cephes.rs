// Port of include/xsf/cephes/{ndtr,ndtri,polevl,const}.h and
// include/xsf/config.h from SciPy 1.18.1's xsf submodule
// (f7b85f505a94fd398024478d2e747b01dd2d7a6d).
// Cephes Math Library, Copyright 1984, 1987, 1988, 1989, 1992, 1995
// by Stephen L. Moshier. Translated into C++ by SciPy developers in 2024.
// The original Cephes BSD-3-Clause notice is in LICENSE-CEPHES.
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

//! Cephes approximations to the normal CDF, its inverse, and error functions.

// Keep the upstream decimal coefficient literals for direct comparison.
#![allow(clippy::excessive_precision)]

use std::f64::consts::FRAC_1_SQRT_2;

const MAXLOG: f64 = 7.097827128933839730962063185871e2;
const SQRT2PI: f64 = 2.506628274631000502415765284811045253007;
const EXP_NEG_TWO: f64 = 0.13533528323661269189;

const NDTR_P: [f64; 9] = [
    2.46196981473530512524e-10,
    5.64189564831068821977e-1,
    7.46321056442269912687e0,
    4.86371970985681366614e1,
    1.96520832956077098242e2,
    5.26445194995477358631e2,
    9.34528527171957607540e2,
    1.02755188689515710272e3,
    5.57535335369399327526e2,
];

const NDTR_Q: [f64; 8] = [
    1.32281951154744992508e1,
    8.67072140885989742329e1,
    3.54937778887819891062e2,
    9.75708501743205489753e2,
    1.82390916687909736289e3,
    2.24633760818710981792e3,
    1.65666309194161350182e3,
    5.57535340817727675546e2,
];

const NDTR_R: [f64; 6] = [
    5.64189583547755073984e-1,
    1.27536670759978104416e0,
    5.01905042251180477414e0,
    6.16021097993053585195e0,
    7.40974269950448939160e0,
    2.97886665372100240670e0,
];

const NDTR_S: [f64; 6] = [
    2.26052863220117276590e0,
    9.39603524938001434673e0,
    1.20489539808096656605e1,
    1.70814450747565897222e1,
    9.60896809063285878198e0,
    3.36907645100081516050e0,
];

const NDTR_T: [f64; 5] = [
    9.60497373987051638749e0,
    9.00260197203842689217e1,
    2.23200534594684319226e3,
    7.00332514112805075473e3,
    5.55923013010394962768e4,
];

const NDTR_U: [f64; 5] = [
    3.35617141647503099647e1,
    5.21357949780152679795e2,
    4.59432382970980127987e3,
    2.26290000613890934246e4,
    4.92673942608635921086e4,
];

const NDTRI_P0: [f64; 5] = [
    -5.99633501014107895267e1,
    9.80010754185999661536e1,
    -5.66762857469070293439e1,
    1.39312609387279679503e1,
    -1.23916583867381258016e0,
];

const NDTRI_Q0: [f64; 8] = [
    1.95448858338141759834e0,
    4.67627912898881538453e0,
    8.63602421390890590575e1,
    -2.25462687854119370527e2,
    2.00260212380060660359e2,
    -8.20372256168333339912e1,
    1.59056225126211695515e1,
    -1.18331621121330003142e0,
];

const NDTRI_P1: [f64; 9] = [
    4.05544892305962419923e0,
    3.15251094599893866154e1,
    5.71628192246421288162e1,
    4.40805073893200834700e1,
    1.46849561928858024014e1,
    2.18663306850790267539e0,
    -1.40256079171354495875e-1,
    -3.50424626827848203418e-2,
    -8.57456785154685413611e-4,
];

const NDTRI_Q1: [f64; 8] = [
    1.57799883256466749731e1,
    4.53907635128879210584e1,
    4.13172038254672030440e1,
    1.50425385692907503408e1,
    2.50464946208309415979e0,
    -1.42182922854787788574e-1,
    -3.80806407691578277194e-2,
    -9.33259480895457427372e-4,
];

const NDTRI_P2: [f64; 9] = [
    3.23774891776946035970e0,
    6.91522889068984211695e0,
    3.93881025292474443415e0,
    1.33303460815807542389e0,
    2.01485389549179081538e-1,
    1.23716634817820021358e-2,
    3.01581553508235416007e-4,
    2.65806974686737550832e-6,
    6.23974539184983293730e-9,
];

const NDTRI_Q2: [f64; 8] = [
    6.02427039364742014255e0,
    3.67983563856160859403e0,
    1.37702099489081330271e0,
    2.16236993594496635890e-1,
    1.34204006088543189037e-2,
    3.28014464682127739104e-4,
    2.89247864745380683936e-6,
    6.79019408009981274425e-9,
];

pub(crate) fn polevl(x: f64, coeff: &[f64]) -> f64 {
    coeff[1..].iter().fold(coeff[0], |ans, &c| ans * x + c)
}

fn p1evl(x: f64, coeff: &[f64]) -> f64 {
    coeff[1..].iter().fold(x + coeff[0], |ans, &c| ans * x + c)
}

/// Complementary error function, `1 - erf(a)`.
#[must_use]
pub fn erfc(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = if a < 0.0 { -a } else { a };
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let z = -a * a;
    if z >= -MAXLOG {
        let z = z.exp();
        let (p, q) = if x < 8.0 {
            (polevl(x, &NDTR_P), p1evl(x, &NDTR_Q))
        } else {
            (polevl(x, &NDTR_R), p1evl(x, &NDTR_S))
        };
        let y = (z * p) / q;
        let y = if a < 0.0 { 2.0 - y } else { y };
        if y != 0.0 {
            return y;
        }
    }
    if a < 0.0 { 2.0 } else { 0.0 }
}

/// Error function, the integral of `2 exp(-t²) / sqrt(pi)` from zero to `x`.
#[must_use]
#[inline]
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    // erfc(6) < exp(-36) / (6 sqrt(pi)) < 2^-54, half the gap
    // from 1 to its predecessor. Only erf can discard this tail.
    if a >= 6.0 {
        return 1.0_f64.copysign(x);
    }
    if a > 1.0 {
        return (1.0 - erfc(a)).copysign(x);
    }
    let z = x * x;
    x * polevl(z, &NDTR_T) / p1evl(z, &NDTR_U)
}

/// Standard-normal cumulative distribution function.
#[must_use]
pub fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * FRAC_1_SQRT_2;
    let z = x.abs();
    if z < 1.0 {
        0.5 * erf(x) + 0.5
    } else {
        let y = 0.5 * erfc(z);
        if x > 0.0 { 1.0 - y } else { y }
    }
}

/// Standard-normal quantile function, with infinities at zero and one.
#[must_use]
pub fn ndtri(y0: f64) -> f64 {
    if y0 == 0.0 {
        return f64::NEG_INFINITY;
    }
    if y0 == 1.0 {
        return f64::INFINITY;
    }
    if y0.is_nan() {
        // Cephes propagates the payload through its lower-tail calculation
        // and negates the result. Quiet the NaN explicitly for stable bits.
        return f64::from_bits((-y0).to_bits() | (1 << 51));
    }
    if !(0.0..=1.0).contains(&y0) {
        return f64::NAN;
    }
    if y0 > EXP_NEG_TWO && y0 <= 1.0 - EXP_NEG_TWO {
        ndtri_center(y0)
    } else {
        ndtri_tail(y0)
    }
}

#[inline]
fn ndtri_center(y0: f64) -> f64 {
    let y = y0 - 0.5;
    let y2 = y * y;
    let x = y * (y2 * polevl(y2, &NDTRI_P0) / p1evl(y2, &NDTRI_Q0)) + y;
    x * SQRT2PI
}

/// Evaluate a batch of open-interval uniforms in place.
pub fn ndtri_open_batch(values: &mut [f64]) {
    // Keep the central polynomial loop branch-free for vectorization. Only
    // tail lanes need logarithms. Bound the scratch to one 512-byte block.
    let (chunks, remainder) = values.as_chunks_mut::<64>();
    for chunk in chunks {
        let inputs = *chunk;
        for (out, &p) in chunk.iter_mut().zip(inputs.iter()) {
            *out = ndtri_center(p);
        }
        // One bit per lane avoids an unpredictable branch for each input.
        let mut tails = 0u64;
        for (i, &p) in inputs.iter().enumerate() {
            tails |= u64::from((p <= EXP_NEG_TWO) | (p > 1.0 - EXP_NEG_TWO)) << i;
        }
        while tails != 0 {
            let i = tails.trailing_zeros() as usize;
            chunk[i] = ndtri_tail(inputs[i]);
            tails &= tails - 1;
        }
    }
    for value in remainder {
        *value = ndtri(*value);
    }
}

fn ndtri_tail(y0: f64) -> f64 {
    let y = y0.min(1.0 - y0);
    let x = (-2.0 * y.ln()).sqrt();
    let x0 = x - x.ln() / x;
    let z = 1.0 / x;
    let x1 = if x < 8.0 {
        z * polevl(z, &NDTRI_P1) / p1evl(z, &NDTRI_Q1)
    } else {
        z * polevl(z, &NDTRI_P2) / p1evl(z, &NDTRI_Q2)
    };
    let x = x0 - x1;
    x.copysign(y0 - 0.5)
}

#[cfg(test)]
mod tests {
    use super::{EXP_NEG_TWO, erf, erfc, ndtr, ndtri, ndtri_open_batch};

    #[test]
    fn batch_matches_scalar_at_tail_and_chunk_boundaries() {
        let upper = 1.0 - EXP_NEG_TWO;
        let edge = f64::EPSILON / 2.0; // Smallest open counter uniform.
        let probes = [
            edge,
            EXP_NEG_TWO.next_down(),
            EXP_NEG_TWO,
            EXP_NEG_TWO.next_up(),
            0.5,
            upper.next_down(),
            upper,
            upper.next_up(),
            1.0 - edge,
        ];
        for len in [0, 1, 63, 64, 65, 137] {
            let mut values: Vec<_> = probes.into_iter().cycle().take(len).collect();
            let expected: Vec<_> = values.iter().copied().map(ndtri).collect();
            ndtri_open_batch(&mut values);
            assert_eq!(values, expected);
        }
    }

    type Case = (fn(f64) -> f64, f64, f64);

    fn ulps(a: f64, b: f64) -> u64 {
        let key = |x: f64| {
            let bits = x.to_bits() as i64;
            if bits < 0 { i64::MIN - bits } else { bits }
        };
        key(a).abs_diff(key(b))
    }

    #[test]
    fn reference_values_hold_within_eight_ulp() {
        // mpmath at 60 digits, rounded to double. Cephes ndtr(-3) is 7 ULP off.
        let cases: [Case; 8] = [
            (erf, 0.5, 0.520_499_877_813_046_5),
            (erf, 1.0, 0.842_700_792_949_714_9),
            (erfc, 2.0, 0.004_677_734_981_047_266),
            (erfc, 10.0, 2.088_487_583_762_545e-45),
            (ndtr, -3.0, 0.001_349_898_031_630_094_6),
            (ndtr, 1.5, 0.933_192_798_731_141_9),
            (ndtri, 0.975, 1.959_963_984_540_053_8),
            (ndtri, 1e-300, -37.047_096_299_361_2),
        ];
        for (f, x, expected) in cases {
            assert!(ulps(f(x), expected) <= 8, "{x}: {} vs {expected}", f(x));
        }
    }

    #[test]
    fn special_values_follow_scipy() {
        assert!(erf(f64::NAN).is_nan());
        assert_eq!(erf(f64::NEG_INFINITY), -1.0);
        assert_eq!(erf(f64::INFINITY), 1.0);
        assert_eq!(ndtri(0.0), f64::NEG_INFINITY);
        assert_eq!(ndtri(1.0), f64::INFINITY);
        assert_eq!(ndtri(0.5), 0.0);
        assert!(ndtri(-0.1).is_nan() && ndtri(1.1).is_nan() && ndtri(f64::NAN).is_nan());
        assert_eq!(ndtr(f64::INFINITY), 1.0);
        assert_eq!(ndtr(f64::NEG_INFINITY), 0.0);
        assert_eq!(erfc(-40.0), 2.0);
        assert_eq!(erf(-0.0).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn erf_saturates_without_truncating_erfc() {
        for x in [5.8_f64, 6.0_f64.next_down(), 6.0, 6.0_f64.next_up()] {
            let tail = erfc(x);
            assert!(tail > 0.0);
            assert_eq!(erf(x), 1.0 - tail);
            assert_eq!(erf(-x), -erf(x));
        }
        assert!(erf(5.8) < 1.0);
        assert_eq!(erf(6.0), 1.0);
    }

    #[test]
    fn quantile_inverts_the_cdf() {
        for i in 1..1000 {
            let p = f64::from(i) / 1000.0;
            let back = ndtr(ndtri(p));
            assert!(
                (back - p).abs() <= 4.0 * f64::EPSILON * p.max(1.0 - p),
                "{p}: {back}"
            );
        }
    }
}
