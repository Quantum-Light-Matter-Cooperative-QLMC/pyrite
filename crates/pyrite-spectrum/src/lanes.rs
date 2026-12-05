//! Fixed-width column lanes for 2-D broadcast kernels.

use crate::recoil::{BcastArg, BcastGrid};

/// The lane width of the 2-D row path of the fused block kernels: each row's
/// columns are processed in fixed `[f64; LANES]` lanes.
pub(crate) const LANES: usize = 4;

/// True when the 2-D lane path can run: `grid` is 2-D with at least one
/// column, and every argument's last-axis (column) stride is 0 or 1 — which
/// every broadcast argument of a 2-D grid satisfies, since a `BcastArg`'s
/// own strides are row-major — so each row of every argument is one
/// broadcast value or contiguous values.
pub(crate) fn lane_rows(args: &[BcastArg<'_>], grid: &BcastGrid) -> bool {
    grid.ndim() == 2
        && grid.shape()[1] > 0
        && args
            .iter()
            .all(|a| a.axis_strides().len() == 2 && matches!(a.axis_strides()[1], 0 | 1))
}

/// The `[f64; LANES]` values of one argument at row base `base` and column
/// `col`: four contiguous values when the argument's column stride is 1, one
/// broadcast value in every lane when it is 0 (the only cases [`lane_rows`]
/// allows). Only called with `col + LANES <= n_g`, so the four loads stay
/// inside the row.
#[inline(always)]
pub(crate) fn lanes_at(data: &[f64], base: usize, col_stride: usize, col: usize) -> [f64; LANES] {
    if col_stride == 1 {
        let o = base + col;
        [data[o], data[o + 1], data[o + 2], data[o + 3]]
    } else {
        [data[base]; LANES]
    }
}

/// Load a group of columns from each argument in a lane-compatible row.
#[inline(always)]
pub(crate) fn load_lanes<const N: usize>(
    args: &[BcastArg<'_>; N],
    row: usize,
    col: usize,
) -> [[f64; LANES]; N] {
    std::array::from_fn(|k| {
        let arg = &args[k];
        let strides = arg.axis_strides();
        lanes_at(arg.data(), row * strides[0], strides[1], col)
    })
}

/// Elementwise `a + b` on the lanes: per lane the same `a[i] + b[i]`.
#[inline(always)]
pub(crate) fn lane_add(a: [f64; LANES], b: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| a[i] + b[i])
}

/// Elementwise `a - b` on the lanes: per lane the same `a[i] - b[i]`.
#[inline(always)]
pub(crate) fn lane_sub(a: [f64; LANES], b: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Elementwise `a * b` on the lanes: per lane the same `a[i] * b[i]`.
#[inline(always)]
pub(crate) fn lane_mul(a: [f64; LANES], b: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| a[i] * b[i])
}

/// Elementwise `a / b` on the lanes: per lane the same `a[i] / b[i]`.
#[inline(always)]
pub(crate) fn lane_div(a: [f64; LANES], b: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| a[i] / b[i])
}

/// Elementwise `s * a` on the lanes, with `s` the left operand per lane, as in
/// the scalar expression `s * a`.
#[inline(always)]
pub(crate) fn lane_mul_left(s: f64, a: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| s * a[i])
}

/// Elementwise `s - a` on the lanes, with `s` the left operand per lane, as in
/// the scalar expression `s - a`.
#[inline(always)]
pub(crate) fn lane_sub_left(s: f64, a: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| s - a[i])
}

/// Elementwise `-a` on the lanes.
#[inline(always)]
pub(crate) fn lane_neg(a: [f64; LANES]) -> [f64; LANES] {
    std::array::from_fn(|i| -a[i])
}

/// Elementwise `sqrt` on the lanes: per lane the same IEEE-exact `a[i].sqrt()`.
#[inline(always)]
pub(crate) fn lane_sqrt(a: [f64; LANES]) -> [f64; LANES] {
    a.map(f64::sqrt)
}

/// Fixtures shared by the lane parity tests.
#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A comparison key preserving all non-NaN bits and collapsing NaNs.
    pub(crate) trait Key {
        /// Exact bits except for NaN signs and payloads, which are unspecified.
        fn key(&self) -> u64;
    }

    impl Key for f64 {
        fn key(&self) -> u64 {
            if self.is_nan() {
                u64::MAX
            } else {
                self.to_bits()
            }
        }
    }

    /// Compare every non-NaN bit and every NaN position in an output.
    pub(crate) fn assert_same_bits(lane: &[f64], element: &[f64]) {
        assert_eq!(lane.len(), element.len());
        for (i, (got, want)) in lane.iter().zip(element).enumerate() {
            assert_eq!(got.key(), want.key(), "flat index {i}");
        }
    }

    /// Values that exercise signed zero, zero denominators, NaNs and infinities.
    pub(crate) fn special(i: usize) -> f64 {
        const VALUES: [f64; 13] = [
            1.0,
            1.0,
            1.0,
            0.0,
            -0.0,
            f64::NAN,
            -f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.5,
            -2.5,
            1.0e-300,
            1.0e300,
        ];
        VALUES[i % VALUES.len()]
    }

    /// Rotate the layouts so each argument can be a block, column, row or
    /// scalar. A leading grid axis of 1 forces the per-element dispatcher
    /// with the same flat values as the 2-D grid.
    pub(crate) fn broadcast_args(
        grid: &BcastGrid,
        count: usize,
        shift: usize,
        value: impl Fn(usize, usize) -> f64,
    ) -> Vec<BcastArg<'static>> {
        let &[.., rows, cols] = grid.shape() else {
            panic!("test grid needs rows and columns");
        };
        (0..count)
            .map(|k| {
                let shape: &[usize] = match (k + shift) % 4 {
                    0 => &[rows, cols],
                    1 => &[rows, 1],
                    2 => &[1, cols],
                    _ => &[],
                };
                let data: Vec<_> = (0..shape.iter().product()).map(|i| value(k, i)).collect();
                BcastArg::new(grid.shape(), shape, data).unwrap()
            })
            .collect()
    }
}
