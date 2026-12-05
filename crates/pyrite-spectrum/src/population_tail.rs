//! Fused host kernel for the measured line-axis `stop` search
//! (`montecarlo/spectrum/_population_tail.py`, #1270).
//!
//! `tail_products_kernel` writes the compacted `mass * tail bound` products of
//! one block's kept lines in one pass, with `mass = weight * width` and
//! `stop - energy` in the arrays' own dtype (float32 or float64) and the bound
//! and product in float64, exactly as the NumPy expression does.
//!
//! Validation: line-grid-resonance-bandwidth

use crate::SpectrumError;

/// `np.pi` = 3.141592653589793, pinned by its exact bit pattern.
const PI: f64 = f64::from_bits(0x4009_21FB_5444_2D18);
/// `np.pi**2` = 9.869604401089358 inside the kernel: Numba lowers
/// `float ** int_literal(2)` to `1.0 * (pi * pi)` (`static_power_impl`), i.e.
/// the plain f64 product, pinned by its exact bit pattern.
pub const PI_SQUARED: f64 = PI * PI;

/// The array dtype of `_tail_products_kernel`: float32 or float64, with the
/// operations the Numba kernel performs in that dtype.
pub trait TailFloat: Copy {
    /// `a * b` in the array dtype.
    fn mul(self, rhs: Self) -> Self;
    /// `a - b` in the array dtype.
    fn sub(self, rhs: Self) -> Self;
    /// `np.float64(x)`: widen to float64.
    fn to_f64(self) -> f64;
    /// `np.isfinite(x)` in the array dtype.
    fn is_finite(self) -> bool;
}

impl TailFloat for f32 {
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

impl TailFloat for f64 {
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    fn sub(self, rhs: Self) -> Self {
        self - rhs
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn is_finite(self) -> bool {
        self.is_finite()
    }
}

/// `_tail_products_kernel`: fills `out[:count]` with `mass * bound` of the
/// kept lines and returns `count`.
///
/// Numba twin: `spectrum/_population_tail.py::_tail_products_kernel`
/// (`@njit(cache=True, nogil=True)`; no `prange`). `energy`, `weight` and
/// `width` share the array dtype `T` and `stop` is already cast to it (the
/// Python wrapper passes `energy.dtype.type(stop)`); `out` is float64 and must
/// hold at least `energy.len()` entries.
///
/// Validation: line-grid-resonance-bandwidth
pub fn tail_products_kernel<T: TailFloat>(
    energy: &[T],
    weight: &[T],
    width: &[T],
    stop: T,
    out: &mut [f64],
) -> Result<usize, SpectrumError> {
    if weight.len() != energy.len() || width.len() != energy.len() {
        return Err(SpectrumError::LineArrayLengths);
    }
    if out.len() < energy.len() {
        return Err(SpectrumError::OutTooShort);
    }
    let pi_squared = PI_SQUARED;
    let mut count = 0;
    for index in 0..energy.len() {
        let mass = weight[index].mul(width[index]);
        if !(mass.is_finite() && mass.to_f64() > 0.0) {
            continue;
        }
        let distance = stop.sub(energy[index]).to_f64();
        let mut bound = 1.0;
        if distance > 0.0 {
            bound = width[index].to_f64() / (pi_squared * distance);
            if bound > 1.0 {
                bound = 1.0;
            }
        }
        out[count] = mass.to_f64() * bound;
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_squared_holds_the_numpy_bits() {
        assert_eq!(PI_SQUARED.to_bits(), 0x4023_BD3C_C9BE_45DE);
    }

    #[test]
    fn kernel_keeps_only_finite_positive_mass_and_clamps_the_bound() {
        let energy = [10.0_f64, 10.5, 11.0, 9.0];
        let weight = [1.0, 0.0, -2.0, f64::NAN];
        let width = [2.0, 3.0, 4.0, 5.0];
        let mut out = [0.0; 4];
        let count = tail_products_kernel(&energy, &weight, &width, 10.25, &mut out).unwrap();
        // Only index 0 is kept: mass = 2, distance = 0.25, bound = 2 / (pi^2 * 0.25) < 1.
        assert_eq!(count, 1);
        let bound = 2.0 / (PI_SQUARED * 0.25);
        assert_eq!(out[0], 2.0 * bound);
        // distance <= 0 keeps bound = 1.0.
        let energy2 = [11.0_f64];
        let weight2 = [3.0_f64];
        let width2 = [0.5_f64];
        let mut out2 = [0.0; 1];
        let count2 = tail_products_kernel(&energy2, &weight2, &width2, 10.0, &mut out2).unwrap();
        assert_eq!(count2, 1);
        assert_eq!(out2[0], 1.5);
        // bound > 1 clamps to 1.0.
        let energy3 = [10.0_f64];
        let weight3 = [1.0_f64];
        let width3 = [100.0_f64];
        let mut out3 = [0.0; 1];
        let count3 = tail_products_kernel(&energy3, &weight3, &width3, 9.999, &mut out3).unwrap();
        assert_eq!(count3, 1);
        assert_eq!(out3[0], 100.0);
    }

    #[test]
    fn float32_path_rounds_in_f32_first() {
        let energy = [10.0_f32, 10.5];
        let weight = [1.0_f32, 2.0];
        let width = [0.25_f32, 0.5];
        let stop = 10.25_f32;
        let mut out = [0.0; 2];
        let count = tail_products_kernel(&energy, &weight, &width, stop, &mut out).unwrap();
        assert_eq!(count, 2);
        let distance = f64::from(stop - energy[0]);
        assert_eq!(
            out[0],
            f64::from(weight[0] * width[0]) * (f64::from(width[0]) / (PI_SQUARED * distance))
        );
        assert_eq!(
            tail_products_kernel(&energy, &weight, &width, stop, &mut [0.0])
                .unwrap_err()
                .message(),
            SpectrumError::OutTooShort.message()
        );
    }
}
