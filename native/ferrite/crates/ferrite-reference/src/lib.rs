#![forbid(unsafe_code)]
//! Rounding helpers for the installed wheel's NumPy-compatible kernels.
//!
//! Based on `crates/pyrite-reference` at Ferrite
//! `56dc57a7607bb6fc78db136081ed79a12fab8113`.

/// Evaluate scalar sine in a separate frame so LLVM cannot combine it with
/// cosine into a `sincos` call. On Darwin, the combined call can round sine
/// differently from the separate libm call used by NumPy.
#[inline(never)]
#[must_use]
pub fn libm_sin(x: f64) -> f64 {
    x.sin()
}

/// Evaluate scalar cosine in a separate frame, as with [`libm_sin`].
#[inline(never)]
#[must_use]
pub fn libm_cos(x: f64) -> f64 {
    x.cos()
}

/// Evaluate one NumPy scalar interpolation step with the rounding used on
/// the qualified platforms. The caller supplies the slope and endpoint offset.
#[inline]
#[must_use]
pub fn numpy_interp_step(slope: f64, offset: f64, value: f64) -> f64 {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        slope.mul_add(offset, value)
    } else {
        slope * offset + value
    }
}

#[cfg(test)]
mod tests {
    use super::numpy_interp_step;

    #[test]
    fn numpy_interp_step_preserves_platform_rounding() {
        let delta = f64::from_bits(0x3e40_0000_0000_0000); // 2^-27
        let result = numpy_interp_step(1.0 + delta, 1.0 - delta, -1.0);
        let expected = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            -(delta * delta)
        } else {
            0.0
        };
        assert_eq!(result.to_bits(), expected.to_bits());
    }
}
