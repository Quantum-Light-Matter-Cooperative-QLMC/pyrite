//! Branch-free FP64 `sin` and fused `sinc^2`
//! (`montecarlo/spectrum/cxr/_vector_sin.py`, #1459, #1469).
//!
//! `vector_sin` is the fdlibm `e_rem_pio2`/`k_sin`/`k_cos` reduction in three
//! 33-bit Cody-Waite parts, using only IEEE add, multiply and conversion, so
//! it gives the same bits on every host and never needs SVML. `sinc2_fast`
//! reduces by `pi` and evaluates one degree-19 SLEEF `xsin_u35` polynomial.
//! Both are `inline="always"` Numba kernels compiled without `fastmath`.
//!
//! Every constant is pinned by its exact float64 bit pattern (`f64::from_bits`)
//! with the Python decimal in the doc comment, and asserted by unit tests.

/// `VECTOR_SIN_LIMIT` = 1.0e5: |n| < 2**17, so `n * PIO2_1` is exact.
pub const VECTOR_SIN_LIMIT: f64 = f64::from_bits(0x40F8_6A00_0000_0000);
/// `_PIO2_1` = 1.57079632673412561417e00: first 33 bits of pi/2.
pub const PIO2_1: f64 = f64::from_bits(0x3FF9_21FB_5440_0000);
/// `_PIO2_2` = 6.07710050630396597660e-11: next 33 bits of pi/2.
pub const PIO2_2: f64 = f64::from_bits(0x3DD0_B461_1A60_0000);
/// `_PIO2_3` = 2.02226624871116645580e-21: next 33 bits of pi/2.
pub const PIO2_3: f64 = f64::from_bits(0x3BA3_198A_2E00_0000);
/// `_PIO2_3T` = 8.47842766036889956997e-32: pi/2 - (`PIO2_1` + `PIO2_2` + `PIO2_3`).
pub const PIO2_3T: f64 = f64::from_bits(0x397B_839A_2520_49C1);
/// `_INVPIO2` = 6.36619772367581382433e-01: 2/pi.
pub const INVPIO2: f64 = f64::from_bits(0x3FE4_5F30_6DC9_C883);
/// `_ROUND` = 6755399441055744.0 = 1.5 * 2**52: adding it rounds to an integer.
pub const ROUND: f64 = f64::from_bits(0x4338_0000_0000_0000);
/// `_S1` = -1.66666666666666324348e-01: fdlibm `k_sin` coefficient.
pub const S1: f64 = f64::from_bits(0xBFC5_5555_5555_5549);
/// `_S2` = 8.33333333332248946124e-03: fdlibm `k_sin` coefficient.
pub const S2: f64 = f64::from_bits(0x3F81_1111_1110_F8A6);
/// `_S3` = -1.98412698298579493134e-04: fdlibm `k_sin` coefficient.
pub const S3: f64 = f64::from_bits(0xBF2A_01A0_19C1_61D5);
/// `_S4` = 2.75573137070700676789e-06: fdlibm `k_sin` coefficient.
pub const S4: f64 = f64::from_bits(0x3EC7_1DE3_57B1_FE7D);
/// `_S5` = -2.50507602534068634195e-08: fdlibm `k_sin` coefficient.
pub const S5: f64 = f64::from_bits(0xBE5A_E5E6_8A2B_9CEB);
/// `_S6` = 1.58969099521155010221e-10: fdlibm `k_sin` coefficient.
pub const S6: f64 = f64::from_bits(0x3DE5_D93A_5ACF_D57C);
/// `_C1` = 4.16666666666666019037e-02: fdlibm `k_cos` coefficient.
pub const C1: f64 = f64::from_bits(0x3FA5_5555_5555_554C);
/// `_C2` = -1.38888888888741095749e-03: fdlibm `k_cos` coefficient.
pub const C2: f64 = f64::from_bits(0xBF56_C16C_16C1_5177);
/// `_C3` = 2.48015872894767294178e-05: fdlibm `k_cos` coefficient.
pub const C3: f64 = f64::from_bits(0x3EFA_01A0_19CB_1590);
/// `_C4` = -2.75573143513906633035e-07: fdlibm `k_cos` coefficient.
pub const C4: f64 = f64::from_bits(0xBE92_7E4F_809C_52AD);
/// `_C5` = 2.08757232129817482790e-09: fdlibm `k_cos` coefficient.
pub const C5: f64 = f64::from_bits(0x3E21_EE9E_BDB4_B1C4);
/// `_C6` = -1.13596475577881948265e-11: fdlibm `k_cos` coefficient.
pub const C6: f64 = f64::from_bits(0xBDA8_FAE9_BE88_38D4);
/// `_PI_1` = 2.0 * `_PIO2_1`: first 33 bits of pi (exact doubling).
pub const PI_1: f64 = 2.0 * PIO2_1;
/// `_PI_2` = 2.0 * `_PIO2_2`: next 33 bits of pi (exact doubling).
pub const PI_2: f64 = 2.0 * PIO2_2;
/// `_PI_3` = 2.0 * `_PIO2_3`: next 33 bits of pi (exact doubling).
pub const PI_3: f64 = 2.0 * PIO2_3;
/// `_INVPI` = 3.18309886183790671538e-01: 1/pi.
pub const INVPI: f64 = f64::from_bits(0x3FD4_5F30_6DC9_C883);
/// `_U9` = -7.97255955009037868891952e-18: SLEEF `xsin_u35` coefficient of d^19.
pub const U9: f64 = f64::from_bits(0xBC62_622B_22D5_26BE);
/// `_U8` = 2.81009972710863200091251e-15: SLEEF `xsin_u35` coefficient of d^17.
pub const U8: f64 = f64::from_bits(0x3CE9_4FA6_1879_6592);
/// `_U7` = -7.64712219118158833288484e-13: SLEEF `xsin_u35` coefficient of d^15.
pub const U7: f64 = f64::from_bits(0xBD6A_E7EA_5313_57BF);
/// `_U6` = 1.60590430605664501629054e-10: SLEEF `xsin_u35` coefficient of d^13.
pub const U6: f64 = f64::from_bits(0x3DE6_1246_01C2_3966);
/// `_U5` = -2.50521083763502045810755e-08: SLEEF `xsin_u35` coefficient of d^11.
pub const U5: f64 = f64::from_bits(0xBE5A_E645_67CB_5786);
/// `_U4` = 2.75573192239198747630416e-06: SLEEF `xsin_u35` coefficient of d^9.
pub const U4: f64 = f64::from_bits(0x3EC7_1DE3_A556_8A50);
/// `_U3` = -0.000198412698412696162806809: SLEEF `xsin_u35` coefficient of d^7.
pub const U3: f64 = f64::from_bits(0xBF2A_01A0_1A01_9FC7);
/// `_U2` = 0.00833333333333332974823815: SLEEF `xsin_u35` coefficient of d^5.
pub const U2: f64 = f64::from_bits(0x3F81_1111_1111_110F);
/// `_U1` = -0.166666666666666657414808: SLEEF `xsin_u35` coefficient of d^3.
pub const U1: f64 = f64::from_bits(0xBFC5_5555_5555_5555);

/// Numba's `np.int64(float)` cast: `llvm.fptosi`, whose machine semantics
/// differ by host. On x86-64 it is `cvttsd2si` (truncate toward zero; the
/// "integer indefinite" `i64::MIN` for NaN and out-of-range), on aarch64 it
/// is `fcvtzs` (truncate toward zero; saturating, NaN maps to 0), which is
/// exactly Rust's `as` cast.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fptosi(x: f64) -> i64 {
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if x.is_nan() || x >= TWO_POW_63 || x < -TWO_POW_63 {
        i64::MIN
    } else {
        x as i64
    }
}

/// Numba's `np.int64(float)` cast on aarch64 (`fcvtzs`): see the x86-64 twin.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn fptosi(x: f64) -> i64 {
    x as i64
}

/// `vector_sin`: `sin(x)` for `|x| < VECTOR_SIN_LIMIT`, within 0.79 ulp.
///
/// Numba twin: `cxr/_vector_sin.py::vector_sin` (`@njit(inline="always",
/// cache=True)`, no `fastmath`). Always inlined so the windowed sinc^2 loops
/// that call it vectorize into NEON `*.2d` ops; every operation stays
/// per-element IEEE, so the bits are unchanged. It is
/// [`vector_sin_reduce`] followed by [`vector_sin_kernel`].
#[must_use]
#[inline(always)]
pub fn vector_sin(x: f64) -> f64 {
    let (r, y, q) = vector_sin_reduce(x);
    vector_sin_kernel(r, y, q)
}

/// `vector_sin`'s argument reduction: `(r, y, q)` with `r + y` the argument
/// reduced into `[-pi/4, pi/4]` and `q` its quadrant. The first half of
/// [`vector_sin`], split out so a loop can run the reduction and
/// [`vector_sin_kernel`] as separate passes; the operations are unchanged.
#[must_use]
#[inline(always)]
pub(crate) fn vector_sin_reduce(x: f64) -> (f64, f64, i64) {
    let n = (x * INVPIO2 + ROUND) - ROUND;
    let q = fptosi(n);
    let r0 = x - n * PIO2_1; // exact
    let w = n * PIO2_2; // exact
    let r1 = r0 - w;
    let bb = r1 - r0; // TwoSum: r0 - w == r1 + err exactly
    let err = (r0 - (r1 - bb)) - (w + bb);
    let tail = (err - n * PIO2_3) - n * PIO2_3T;
    let r = r1 + tail; // reduced argument r + y, |r| <= pi/4
    let y = (r1 - r) + tail;
    (r, y, q)
}

/// `vector_sin`'s second half: fdlibm `k_sin` or `k_cos` of the reduced
/// argument `r + y`, chosen by the quadrant `q` (both are evaluated, so the
/// loop stays branch-free) and negated in quadrants 2 and 3.
#[must_use]
#[inline(always)]
pub(crate) fn vector_sin_kernel(r: f64, y: f64, q: i64) -> f64 {
    let z = r * r;
    let v = z * r;
    let ps = S2 + z * (S3 + z * (S4 + z * (S5 + z * S6)));
    let sin_r = r - ((z * (0.5 * y - v * ps) - y) - v * S1);
    let pc = z * (C1 + z * (C2 + z * (C3 + z * (C4 + z * (C5 + z * C6)))));
    let hz = 0.5 * z;
    let wc = 1.0 - hz;
    let cos_r = wc + (((1.0 - wc) - hz) + (z * pc - r * y));
    let s = if (q & 1) != 0 { cos_r } else { sin_r };
    if (q & 2) != 0 { -s } else { s }
}

/// `sinc2_fast`: `(sin(y) / y)**2` for `0 < |y| < VECTOR_SIN_LIMIT`.
///
/// Numba twin: `cxr/_vector_sin.py::sinc2_fast` (`@njit(inline="always",
/// cache=True)`, no `fastmath`; `reassoc`/`nsz` would fold the `_ROUND` step
/// away and must stay off).
#[must_use]
pub fn sinc2_fast(y: f64) -> f64 {
    let n = (y * INVPI + ROUND) - ROUND;
    let d = ((y - n * PI_1) - n * PI_2) - n * PI_3;
    let s = d * d;
    let mut u = U9;
    u = u * s + U8;
    u = u * s + U7;
    u = u * s + U6;
    u = u * s + U5;
    u = u * s + U4;
    u = u * s + U3;
    u = u * s + U2;
    u = u * s + U1;
    let r = (d + s * (u * d)) / y;
    r * r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_hold_the_python_bits() {
        assert_eq!(VECTOR_SIN_LIMIT.to_bits(), 0x40F8_6A00_0000_0000);
        assert_eq!(PIO2_1.to_bits(), 0x3FF9_21FB_5440_0000);
        assert_eq!(PIO2_2.to_bits(), 0x3DD0_B461_1A60_0000);
        assert_eq!(PIO2_3.to_bits(), 0x3BA3_198A_2E00_0000);
        assert_eq!(PIO2_3T.to_bits(), 0x397B_839A_2520_49C1);
        assert_eq!(INVPIO2.to_bits(), 0x3FE4_5F30_6DC9_C883);
        assert_eq!(ROUND.to_bits(), 0x4338_0000_0000_0000);
        assert_eq!(S1.to_bits(), 0xBFC5_5555_5555_5549);
        assert_eq!(S2.to_bits(), 0x3F81_1111_1110_F8A6);
        assert_eq!(S3.to_bits(), 0xBF2A_01A0_19C1_61D5);
        assert_eq!(S4.to_bits(), 0x3EC7_1DE3_57B1_FE7D);
        assert_eq!(S5.to_bits(), 0xBE5A_E5E6_8A2B_9CEB);
        assert_eq!(S6.to_bits(), 0x3DE5_D93A_5ACF_D57C);
        assert_eq!(C1.to_bits(), 0x3FA5_5555_5555_554C);
        assert_eq!(C2.to_bits(), 0xBF56_C16C_16C1_5177);
        assert_eq!(C3.to_bits(), 0x3EFA_01A0_19CB_1590);
        assert_eq!(C4.to_bits(), 0xBE92_7E4F_809C_52AD);
        assert_eq!(C5.to_bits(), 0x3E21_EE9E_BDB4_B1C4);
        assert_eq!(C6.to_bits(), 0xBDA8_FAE9_BE88_38D4);
        assert_eq!(PI_1.to_bits(), 0x4009_21FB_5440_0000);
        assert_eq!(PI_2.to_bits(), 0x3DE0_B461_1A60_0000);
        assert_eq!(PI_3.to_bits(), 0x3BB3_198A_2E00_0000);
        assert_eq!(INVPI.to_bits(), 0x3FD4_5F30_6DC9_C883);
        assert_eq!(U9.to_bits(), 0xBC62_622B_22D5_26BE);
        assert_eq!(U8.to_bits(), 0x3CE9_4FA6_1879_6592);
        assert_eq!(U7.to_bits(), 0xBD6A_E7EA_5313_57BF);
        assert_eq!(U6.to_bits(), 0x3DE6_1246_01C2_3966);
        assert_eq!(U5.to_bits(), 0xBE5A_E645_67CB_5786);
        assert_eq!(U4.to_bits(), 0x3EC7_1DE3_A556_8A50);
        assert_eq!(U3.to_bits(), 0xBF2A_01A0_1A01_9FC7);
        assert_eq!(U2.to_bits(), 0x3F81_1111_1111_110F);
        assert_eq!(U1.to_bits(), 0xBFC5_5555_5555_5555);
    }

    #[test]
    fn fptosi_matches_the_host_fptosi() {
        assert_eq!(fptosi(0.0), 0);
        assert_eq!(fptosi(-0.0), 0);
        assert_eq!(fptosi(2.9), 2);
        assert_eq!(fptosi(-2.9), -2);
        assert_eq!(fptosi(6.4e4), 64000);
        // NaN and out-of-range follow the host's `llvm.fptosi` lowering.
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(fptosi(f64::NAN), i64::MIN);
            assert_eq!(fptosi(f64::INFINITY), i64::MIN);
            assert_eq!(fptosi(f64::NEG_INFINITY), i64::MIN);
            assert_eq!(fptosi(1.0e300), i64::MIN);
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            assert_eq!(fptosi(f64::NAN), 0);
            assert_eq!(fptosi(f64::INFINITY), i64::MAX);
            assert_eq!(fptosi(f64::NEG_INFINITY), i64::MIN);
            assert_eq!(fptosi(1.0e300), i64::MAX);
        }
    }

    #[test]
    fn vector_sin_hits_every_quadrant() {
        // sin(pi/2) == 1 and sin(pi) == 0 within a few ulp.
        assert!((vector_sin(core::f64::consts::FRAC_PI_2) - 1.0).abs() < 1e-15);
        assert!(vector_sin(core::f64::consts::PI).abs() < 1e-15);
        assert_eq!(vector_sin(0.0).to_bits(), 0.0_f64.to_bits());
        // -0.0 also returns +0.0: r = r1 + tail turns -0.0 + 0.0 into +0.0.
        assert_eq!(vector_sin(-0.0).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn sinc2_fast_is_one_near_zero() {
        let y = 1.0e-8;
        assert!((sinc2_fast(y) - 1.0).abs() < 1e-15);
        assert!((sinc2_fast(-y) - 1.0).abs() < 1e-15);
    }
}
