#![forbid(unsafe_code)]

//! Rounding choices for the installed Python reference libraries.
//!
//! To exercise Rust tests with an all-plain starting mask on any platform,
//! build them with `RUSTFLAGS="--cfg pyrite_reference_plain_default"`.
//! The override applies only to builds with test support enabled.

use core::sync::atomic::{AtomicU64, Ordering};
#[cfg(any(test, feature = "test-util"))]
use std::sync::Mutex;

/// A reference operation whose rounding varies with the library build.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub enum Site {
    /// NumPy's ziggurat normal wedge.
    NumpyRandom,
    /// SciPy's xsf Cephes special functions.
    Scipy,
    /// SciPy's Brent root finder.
    ScipyBrent,
    /// SciPy's one-dimensional correlation.
    NdimageCorrelate,
    /// NumPy's linear interpolation.
    NumpyInterp,
    /// BLAS three-element dot product and norm.
    BlasDot,
    /// BLAS matrix-vector multiplication.
    BlasGemv,
    /// BLAS matrix-matrix multiplication.
    BlasGemm,
    /// NumPy's complex128 multiplication.
    NumpyComplexMul,
    /// NumPy's ordering of opposite-signed zeros in min and max.
    NumpySignedZero,
    /// LLVM contraction in Numba's fast-math window kernel.
    NumbaFastmath,
    /// FMA contraction in SciPy's FITPACK spline fitting and evaluation.
    ScipyFitpack,
    /// NumPy's float64 `log` (libm on the calibrated build).
    NumpyLog,
    /// NumPy's float64 `exp` (libm on the calibrated build).
    NumpyExp,
    /// FMA contraction in SciPy's C++ B-spline collocation recurrence.
    ScipySplineCollocation,
    /// FMA contraction in BLAS's short-vector DGER and DTBSV updates.
    BlasSplineBand,
    /// FMA contraction in SciPy's power-basis polynomial evaluation.
    ScipyPpoly,
    /// LAPACK DGTSV's tridiagonal elimination and solve.
    LapackSplineTridiagonal,
    /// OpenBLAS GETRF/GETRS for the nonsymmetric three-node spline.
    BlasSplineDense,
    /// OpenBLAS POTRF/POTRS for the symmetric three-node spline.
    BlasSplineCholesky,
    /// LAPACK DLARTG's norm for a Givens rotation.
    LapackSplineGivens,
    /// SciPy's packed QR row rotations.
    ScipySplineQr,
    /// SciPy's packed QR backward substitution.
    ScipySplineBack,
    /// SciPy's scalar B-spline coefficient and basis accumulation.
    ScipyBsplineEvaluate,
    /// NumPy scalar float64 exponentiation by two.
    NumpyScalarSquare,
    /// NumPy's complex128 absolute value on a contiguous array.
    NumpyComplexAbs,
    /// NumPy's operand reversal when a complex multiply reuses its right-hand array.
    NumpyComplexRhsElision,
    /// FMA contraction in SciPy's half-prominence contour height.
    ScipyPeakWidth,
    /// FMA contraction in NumPy's complex128 division (Smith's method).
    NumpyComplexDiv,
    /// NumPy's complex128 `exp` as libm's `cexp` composition.
    NumpyComplexExp,
    /// FMA contraction in NumPy's complex128 `expm1` real part.
    NumpyComplexExpm1,
}

impl Site {
    /// The mask bit corresponding to this operation.
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self as u32
    }
}

/// Stable Python names and their corresponding sites.
pub const SITES: &[(&str, Site)] = &[
    ("numpy_random", Site::NumpyRandom),
    ("scipy", Site::Scipy),
    ("scipy_brent", Site::ScipyBrent),
    ("ndimage_correlate", Site::NdimageCorrelate),
    ("numpy_interp", Site::NumpyInterp),
    ("blas_dot", Site::BlasDot),
    ("blas_gemv", Site::BlasGemv),
    ("blas_gemm", Site::BlasGemm),
    ("numpy_complex_mul", Site::NumpyComplexMul),
    ("numpy_signed_zero", Site::NumpySignedZero),
    ("numba_fastmath", Site::NumbaFastmath),
    ("scipy_fitpack", Site::ScipyFitpack),
    ("numpy_log", Site::NumpyLog),
    ("numpy_exp", Site::NumpyExp),
    ("scipy_spline_collocation", Site::ScipySplineCollocation),
    ("blas_spline_band", Site::BlasSplineBand),
    ("scipy_ppoly", Site::ScipyPpoly),
    ("lapack_spline_tridiagonal", Site::LapackSplineTridiagonal),
    ("blas_spline_dense", Site::BlasSplineDense),
    ("blas_spline_cholesky", Site::BlasSplineCholesky),
    ("lapack_spline_givens", Site::LapackSplineGivens),
    ("scipy_spline_qr", Site::ScipySplineQr),
    ("scipy_spline_back", Site::ScipySplineBack),
    ("scipy_bspline_evaluate", Site::ScipyBsplineEvaluate),
    ("numpy_scalar_square", Site::NumpyScalarSquare),
    ("numpy_complex_abs", Site::NumpyComplexAbs),
    ("numpy_complex_rhs_elision", Site::NumpyComplexRhsElision),
    ("scipy_peak_width", Site::ScipyPeakWidth),
    ("numpy_complex_div", Site::NumpyComplexDiv),
    ("numpy_complex_exp", Site::NumpyComplexExp),
    ("numpy_complex_expm1", Site::NumpyComplexExpm1),
];

// The last site's discriminant must stay below 64, since the mask is one `u64`.
const _: () = assert!((Site::NumpyComplexExpm1 as u32) < 64);
const ALL_BITS: u64 = (Site::NumpyComplexExpm1.bit() << 1) - 1;
#[allow(unexpected_cfgs, reason = "opt-in RUSTFLAGS override for test builds")]
const PLAIN_TEST_DEFAULT: bool = cfg!(all(
    any(test, feature = "test-util"),
    pyrite_reference_plain_default
));
const DEFAULT_MASK: u64 =
    if !PLAIN_TEST_DEFAULT && cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        ALL_BITS & !(Site::ScipyPpoly.bit() | Site::BlasSplineCholesky.bit())
    } else {
        0
    };
static MASK: AtomicU64 = AtomicU64::new(DEFAULT_MASK);

/// Read the current reference rounding mask.
#[inline]
pub fn mask() -> u64 {
    MASK.load(Ordering::Relaxed)
}

/// Replace the rounding mask, ignoring bits without a reference site.
pub fn set_mask(mask: u64) {
    MASK.store(mask & ALL_BITS, Ordering::Relaxed);
}

#[cfg(any(test, feature = "test-util"))]
static MASK_LOCK: Mutex<()> = Mutex::new(());

/// Run a test closure with the given reference mask, restoring the prior mask
/// even if the closure panics. Available to dependent tests via `test-util`.
///
/// All tests that access the mask must use this helper for their entire access,
/// including any worker threads. Calls must not be nested.
#[cfg(any(test, feature = "test-util"))]
pub fn with_mask<T>(bits: u64, f: impl FnOnce() -> T) -> T {
    struct RestoreMask(u64);

    impl Drop for RestoreMask {
        fn drop(&mut self) {
            set_mask(self.0);
        }
    }

    let _lock = MASK_LOCK.lock().unwrap_or_else(|error| error.into_inner());
    let _restore = RestoreMask(mask());
    set_mask(bits);
    f()
}

#[inline]
fn enabled(site: Site) -> bool {
    mask() & site.bit() != 0
}

/// Evaluate a multiply-add with the rounding selected for the site.
#[inline]
pub fn fma(site: Site, a: f64, b: f64, c: f64) -> f64 {
    if enabled(site) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// NumPy minimum: propagate NaNs and select the second operand on ties,
/// with negative zero preferred when the signed-zero site is enabled.
#[inline]
pub fn minimum(a: f64, b: f64) -> f64 {
    if a < b || a.is_nan() {
        a
    } else if a == b && enabled(Site::NumpySignedZero) {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else {
        b
    }
}

/// NumPy maximum: propagate NaNs and select the second operand on ties,
/// with positive zero preferred when the signed-zero site is enabled.
#[inline]
pub fn maximum(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() {
        a
    } else if a == b && enabled(Site::NumpySignedZero) {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else {
        b
    }
}

/// NumPy's float64 `log` on the calibrated build.
///
/// NumPy dispatches `log` to its own SIMD loop where the platform provides
/// one and to libm otherwise; the Rust twins always evaluate libm's `log`.
/// The `numpy_log` site therefore records, via its probe, whether libm
/// reproduces NumPy on the installed build: with the bit set this is libm's
/// `log`, with it clear a NaN no NumPy result can match, so the site verifies
/// exactly when the two agree. Call sites that reach `numpy_log` route to
/// the twin only while the site is verified.
#[inline]
pub fn numpy_log(x: f64) -> f64 {
    if enabled(Site::NumpyLog) {
        x.ln()
    } else {
        f64::NAN
    }
}

/// NumPy's float64 `exp` on the calibrated build; see [`numpy_log`].
#[inline]
pub fn numpy_exp(x: f64) -> f64 {
    if enabled(Site::NumpyExp) {
        x.exp()
    } else {
        f64::NAN
    }
}

/// libm's `sin`, alone in a frame of its own.
///
/// NumPy's float64 `sin`/`cos` ufuncs and its complex `exp` call libm's `sin`
/// and `cos` separately. LLVM's code generator merges a `sin` and a `cos` of
/// one argument in one block into a single `sincos` call; on Darwin that is
/// `__sincos_stret`, whose sine differs from libm's `sin` for about 1.4 % of
/// arguments in `[0, 1)` (none at or above 1, and never the cosine). Calling
/// through these non-inlined frames keeps the two apart, so twins of NumPy
/// code take the same values. Twins of Numba kernels must not use them where
/// Numba's own LLVM merges the pair.
#[inline(never)]
#[must_use]
pub fn libm_sin(x: f64) -> f64 {
    x.sin()
}

/// libm's `cos`, alone in a frame of its own; see [`libm_sin`].
#[inline(never)]
#[must_use]
pub fn libm_cos(x: f64) -> f64 {
    x.cos()
}

/// NumPy float64 scalar `x ** 2` at a not-a-knot endpoint. The scalar
/// power can call libm, whose result can differ from a single multiplication.
#[inline]
pub fn numpy_scalar_square(x: f64) -> f64 {
    if enabled(Site::NumpyScalarSquare) {
        // Keep LLVM from replacing the calibrated libm call with x * x.
        x.powf(std::hint::black_box(2.0))
    } else {
        x * x
    }
}

/// NumPy's contiguous complex128 absolute value. The SIMD loop uses a scaled
/// square root with a fused multiply-add. The scalar loop uses libm `hypot`.
#[inline]
pub fn numpy_complex_abs(real: f64, imag: f64) -> f64 {
    if !enabled(Site::NumpyComplexAbs) {
        return real.hypot(imag);
    }
    let (real, imag) = (real.abs(), imag.abs());
    if real.is_infinite() || imag.is_infinite() {
        return f64::INFINITY;
    }
    if real.is_nan() || imag.is_nan() {
        return f64::NAN;
    }
    let larger = real.max(imag);
    if larger == 0.0 {
        return 0.0;
    }
    let ratio = real.min(imag) / larger;
    ratio.mul_add(ratio, 1.0).sqrt() * larger
}

/// NumPy's complex128 product `a * b`, with `[re, im]` parts. NumPy's SIMD
/// and scalar loops both fuse each part's first product into the sum.
#[inline]
#[must_use]
pub fn numpy_complex_mul([ar, ai]: [f64; 2], [br, bi]: [f64; 2]) -> [f64; 2] {
    [
        fma(Site::NumpyComplexMul, ar, br, -(ai * bi)),
        fma(Site::NumpyComplexMul, ar, bi, ai * br),
    ]
}

/// NumPy's complex128 quotient `n / d` by Smith's method, as its division
/// loop computes it. A zero divisor divides each part by `|d.re|`, giving a
/// complex infinity or NaN. With the site enabled, each of the six
/// multiply-adds rounds once.
#[inline]
#[must_use]
pub fn numpy_complex_div([nr, ni]: [f64; 2], [dr, di]: [f64; 2]) -> [f64; 2] {
    let site = Site::NumpyComplexDiv;
    let (dr_abs, di_abs) = (dr.abs(), di.abs());
    if dr_abs >= di_abs {
        if dr_abs == 0.0 && di_abs == 0.0 {
            return [nr / dr_abs, ni / dr_abs];
        }
        let rat = di / dr;
        let scl = 1.0 / fma(site, di, rat, dr);
        [fma(site, ni, rat, nr) * scl, fma(site, -nr, rat, ni) * scl]
    } else {
        let rat = dr / di;
        let scl = 1.0 / fma(site, dr, rat, di);
        [fma(site, nr, rat, ni) * scl, fma(site, ni, rat, -nr) * scl]
    }
}

/// Whether [`numpy_complex_exp`] models NumPy at `[x, y]`: both parts finite
/// and `x < 709`. Above that, libm's `cexp` scales `exp(x)` to delay its
/// overflow, and it treats infinities and NaNs case by case; callers keep
/// NumPy outside this domain.
#[inline]
#[must_use]
pub fn numpy_complex_exp_modeled([x, y]: [f64; 2]) -> bool {
    x < 709.0 && x.is_finite() && y.is_finite()
}

/// NumPy's complex128 `exp` inside [`numpy_complex_exp_modeled`]'s domain.
///
/// NumPy calls libm's `cexp`, which on the calibrated build is the C99
/// composition `exp(x) * (cos y, sin y)` with libm's separate `cos` and `sin`
/// (see [`libm_sin`]), plus its exact `x == 0` branch and its `y == 0`
/// branch, whose imaginary part is a positive zero for either signed zero
/// `y`. With the site disabled this returns NaNs, which no NumPy result can
/// match, so the site verifies exactly when the composition reproduces NumPy.
#[inline]
#[must_use]
pub fn numpy_complex_exp([x, y]: [f64; 2]) -> [f64; 2] {
    if !enabled(Site::NumpyComplexExp) {
        return [f64::NAN; 2];
    }
    if y == 0.0 {
        return [x.exp(), 0.0];
    }
    if x == 0.0 {
        return [libm_cos(y), libm_sin(y)];
    }
    let scale = x.exp();
    [scale * libm_cos(y), scale * libm_sin(y)]
}

/// NumPy's complex128 `expm1`: `(expm1(x) cos y - 2 sin²(y/2), exp(x) sin y)`
/// with libm's separate `sin` and `cos`. With the site enabled the real
/// part's leading product is fused into its difference.
#[inline]
#[must_use]
pub fn numpy_complex_expm1([x, y]: [f64; 2]) -> [f64; 2] {
    let a = libm_sin(y / 2.0);
    [
        fma(
            Site::NumpyComplexExpm1,
            x.exp_m1(),
            libm_cos(y),
            -(2.0 * a * a),
        ),
        x.exp() * libm_sin(y),
    ]
}

/// Whether NumPy evaluates `stored * temporary` in reversed operand order.
/// Its release-build temporary elision threshold is 256 KiB, or 16384
/// contiguous complex128 values. Reversal can change the fused product.
#[inline]
pub fn numpy_complex_rhs_elision(len: usize) -> bool {
    len >= 16_384 && enabled(Site::NumpyComplexRhsElision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn site_bits_cover_the_mask_once() {
        let mut bits = 0;
        for &(_, site) in SITES {
            assert_eq!(bits & site.bit(), 0);
            bits |= site.bit();
        }
        assert_eq!(bits, ALL_BITS);
    }

    #[test]
    fn set_mask_keeps_only_bits_with_a_site() {
        with_mask(u64::MAX, || assert_eq!(mask(), ALL_BITS));
        let above = (1u64 << 31) | (1u64 << 63);
        with_mask(ALL_BITS | above, || assert_eq!(mask(), ALL_BITS));
    }

    #[test]
    fn mask_controls_fusion_and_zero_ties() {
        let a = 1.0 + f64::EPSILON;
        let b = 1.0 - f64::EPSILON;
        with_mask(0, || {
            assert_eq!(fma(Site::Scipy, a, b, -1.0), 0.0);
            assert_eq!(minimum(-0.0, 0.0).to_bits(), 0.0f64.to_bits());
            assert_eq!(maximum(0.0, -0.0).to_bits(), (-0.0f64).to_bits());
        });
        with_mask(Site::Scipy.bit() | Site::NumpySignedZero.bit(), || {
            // Only fused rounding preserves the residual after cancellation.
            assert_eq!(fma(Site::Scipy, a, b, -1.0), -f64::EPSILON * f64::EPSILON);
            assert_eq!(fma(Site::BlasDot, a, b, -1.0), 0.0);
            assert_eq!(minimum(-0.0, 0.0).to_bits(), (-0.0f64).to_bits());
            assert_eq!(maximum(0.0, -0.0).to_bits(), 0.0f64.to_bits());
            assert!(minimum(f64::NAN, 1.0).is_nan());
            assert!(maximum(1.0, f64::NAN).is_nan());
        });
    }

    #[test]
    fn with_mask_restores_after_panic_and_recovers_from_poison() {
        let temporary = DEFAULT_MASK ^ ALL_BITS;
        let result = std::panic::catch_unwind(|| with_mask(temporary, || panic!("test panic")));
        assert!(result.is_err());

        {
            let _lock = MASK_LOCK.lock().unwrap_err().into_inner();
            assert_eq!(mask(), DEFAULT_MASK);
        }
        assert_eq!(with_mask(temporary, mask), temporary);
        let _lock = MASK_LOCK.lock().unwrap_err().into_inner();
        assert_eq!(mask(), DEFAULT_MASK);
    }

    #[test]
    fn numpy_log_exp_follow_the_site_bits() {
        let x = 1234.5678;
        with_mask(Site::NumpyLog.bit() | Site::NumpyExp.bit(), || {
            assert_eq!(numpy_log(x), x.ln());
            assert_eq!(numpy_exp(x), x.exp());
        });
        with_mask(0, || {
            assert!(numpy_log(x).is_nan());
            assert!(numpy_exp(x).is_nan());
        });
        with_mask(Site::NumpyLog.bit(), || {
            assert_eq!(numpy_log(x), x.ln());
            assert!(numpy_exp(x).is_nan());
        });
    }
}
