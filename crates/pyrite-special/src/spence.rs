// Port of SciPy 1.18.1's xsf/cephes/spence.h.
// Cephes Math Library Release 2.1, Copyright 1985, 1987, 1989 by
// Stephen L. Moshier. Translated into C++ by SciPy developers in 2024.
// See the xsf and Cephes BSD-3-Clause notices in THIRD-PARTY-NOTICES.md.

//! Cephes' real dilogarithm.
#![allow(clippy::excessive_precision)]

use std::f64::consts::PI;

use pyrite_reference::{Site, fma};

use crate::cephes::polevl;

const A: [f64; 8] = [
    4.65128586073990045278e-5,
    7.31589045238094711071e-3,
    1.33847639578309018650e-1,
    8.79691311754530315341e-1,
    2.71149851196553469920,
    4.25697156008121755724,
    3.29771340985225106936,
    1.00000000000000000126,
];

const B: [f64; 8] = [
    6.90990488912553276999e-4,
    2.54043763932544379113e-2,
    2.82974860602568089943e-1,
    1.41172597751831069617,
    3.63800533345137075418,
    5.03278880143316990390,
    3.54771340985225096217,
    9.99999999999999998740e-1,
];

const PI_SQUARED_OVER_SIX: f64 = PI * PI / 6.0;

/// Return Spence's integral, Li₂(1 − x), with SciPy's real-domain semantics.
#[must_use]
pub fn spence(mut x: f64) -> f64 {
    if x.is_nan() {
        // The leading -w in the rational fit flips the quieted input NaN.
        return -f64::from_bits(x.to_bits() | f64::NAN.to_bits());
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        // The reflection formula encounters log(0) * log(1).
        return -f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == 0.0 {
        return PI_SQUARED_OVER_SIX;
    }

    let mut invert = x > 2.0;
    if invert {
        x = x.recip();
    }
    let reflect = x < 0.5;
    let w = if x > 1.5 {
        invert = true;
        x.recip() - 1.0
    } else if reflect {
        -x
    } else {
        x - 1.0
    };

    let mut y = -w * polevl(w, &A) / polevl(w, &B);
    if reflect {
        y = fma(Site::Scipy, -x.ln(), (1.0 - x).ln(), PI_SQUARED_OVER_SIX) - y;
    }
    if invert {
        let z = x.ln();
        y = fma(Site::Scipy, -0.5 * z, z, -y);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spence_reference_bits() {
        assert_eq!(spence(0.0).to_bits(), 0x3ffa_51a6_6253_07d3);
        assert_eq!(spence(-0.0).to_bits(), spence(0.0).to_bits());
        assert_eq!(spence(1.0).to_bits(), 0);
        assert_eq!(spence(-1.0).to_bits(), f64::NAN.to_bits());
        assert_eq!(spence(f64::NEG_INFINITY).to_bits(), f64::NAN.to_bits());
        assert_eq!(spence(f64::INFINITY).to_bits(), (-f64::NAN).to_bits());
        assert_eq!(
            spence(f64::from_bits(0x7ff8_0000_0000_1234)).to_bits(),
            0xfff8_0000_0000_1234
        );
    }
}
