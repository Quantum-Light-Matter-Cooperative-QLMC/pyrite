//! The per-line window plan of the CXR `sinc^2` route
//! (`montecarlo/spectrum/cxr/_node_window.py::row_window_plan`), in one pass.
//!
//! Every expression keeps the NumPy operation order; integer arithmetic wraps
//! like NumPy's int64 ufuncs, and the float64 to int64 casts reproduce
//! NumPy's `astype` on this platform (C's truncating conversion). The loop
//! writes only its own output elements, so the plan is bit-identical for any
//! thread count.
//!
//! Validation: node-support-window-tail

use rayon::prelude::*;

use crate::node_window::{MODE_CONV, MODE_DIRECT, MODE_FAR};
use crate::parallel::run_parallel;

/// `2.0**52`, the radius cap of `_node_window._radius`.
const RADIUS_CAP: f64 = 4_503_599_627_370_496.0;

/// The `NodeTail` scalars the plan reads.
#[derive(Clone, Copy, Debug)]
pub struct WindowTail {
    /// `tail.E0`: the first grid energy.
    pub e0: f64,
    /// `tail.step`: the uniform grid step.
    pub step: f64,
    /// `tail.x_c`: the exact-window half width in units of `1/a`.
    pub x_c: f64,
    /// `tail.n`: the grid size.
    pub n: i64,
    /// `tail.pad`: the deposit padding.
    pub pad: i64,
    /// `tail.length`: the padded deposit length.
    pub length: i64,
    /// `tail.resolved_only`: widen unresolved lines to the full grid.
    pub resolved_only: bool,
}

/// The seven outputs of [`row_window_plan`], one entry per line.
#[derive(Debug)]
pub struct WindowPlan {
    /// The nearest grid node of each line centre.
    pub node: Vec<i64>,
    /// The first grid index of the exact window.
    pub lo: Vec<i64>,
    /// The last grid index of the exact window.
    pub hi: Vec<i64>,
    /// `MODE_CONV`, `MODE_DIRECT` or `MODE_FAR`.
    pub mode: Vec<i64>,
    /// `0.5 / (a * a)`.
    pub mu2: Vec<f64>,
    /// `2 * eps * mu2`.
    pub mu3: Vec<f64>,
    /// `3 * eps * eps * mu2`.
    pub mu4: Vec<f64>,
}

/// NumPy's float64 to int64 `astype` on x86-64: `cvttsd2si`, which yields
/// `i64::MIN` for NaN and out-of-range values.
#[cfg(target_arch = "x86_64")]
fn numpy_cast_i64(x: f64) -> i64 {
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if x.is_nan() || x >= TWO_POW_63 || x < -TWO_POW_63 {
        i64::MIN
    } else {
        x as i64
    }
}

/// NumPy's float64 to int64 `astype` elsewhere (aarch64 `fcvtzs`): a
/// saturating conversion with NaN to 0, which is Rust's `as`.
#[cfg(not(target_arch = "x86_64"))]
fn numpy_cast_i64(x: f64) -> i64 {
    x as i64
}

/// One line's `(node, lo, hi, mode, mu2, mu3, mu4)`.
fn plan_line(e_r: f64, a: f64, tail: &WindowTail) -> (i64, i64, i64, i64, f64, f64, f64) {
    let n = tail.n;
    let node = numpy_cast_i64(((e_r - tail.e0) / tail.step).round_ties_even());
    let eps = e_r - (tail.e0 + node as f64 * tail.step);
    let reach = eps.abs() + tail.x_c / a;
    let ceil = (reach / tail.step).ceil();
    // `np.minimum` propagates NaN.
    let capped = if ceil.is_nan() || ceil < RADIUS_CAP {
        ceil
    } else {
        RADIUS_CAP
    };
    let radius = numpy_cast_i64(capped);
    let mut lo = node.wrapping_sub(radius).max(0);
    let mut hi = node.wrapping_add(radius).min(n.wrapping_sub(1));
    let ext = node.wrapping_add(tail.pad);
    let conv = ext >= 0 && ext < tail.length;
    let reaches = node.wrapping_sub(radius) <= n.wrapping_sub(1) && node.wrapping_add(radius) >= 0;
    let mut mode = if conv {
        MODE_CONV
    } else if reaches {
        MODE_DIRECT
    } else {
        MODE_FAR
    };
    if tail.resolved_only && a * tail.step > std::f64::consts::FRAC_PI_4 {
        lo = 0;
        hi = n.wrapping_sub(1);
        mode = MODE_DIRECT;
    }
    if hi.wrapping_sub(lo).wrapping_add(1) as f64 >= 0.25 * n as f64 {
        lo = 0;
        hi = n.wrapping_sub(1);
        mode = MODE_DIRECT;
    }
    let mu2 = 0.5 / (a * a);
    (
        node,
        lo,
        hi,
        mode,
        mu2,
        2.0 * eps * mu2,
        3.0 * eps * eps * mu2,
    )
}

/// `row_window_plan`: the window plan of every line, `e_r` and `a` of one
/// length (`None` otherwise).
///
/// NumPy twin: `cxr/_node_window.py::row_window_plan` with `_radius` and
/// `_window_layout`. Every iteration writes only its own output entries, so
/// the result is bit-identical for any `threads`.
///
/// Validation: node-support-window-tail
#[must_use]
pub fn row_window_plan(
    e_r: &[f64],
    a: &[f64],
    tail: &WindowTail,
    threads: usize,
) -> Option<WindowPlan> {
    let n = e_r.len();
    if a.len() != n {
        return None;
    }
    let mut plan = WindowPlan {
        node: vec![0; n],
        lo: vec![0; n],
        hi: vec![0; n],
        mode: vec![0; n],
        mu2: vec![0.0; n],
        mu3: vec![0.0; n],
        mu4: vec![0.0; n],
    };
    let outputs = (
        plan.node.par_iter_mut(),
        plan.lo.par_iter_mut(),
        plan.hi.par_iter_mut(),
        plan.mode.par_iter_mut(),
        plan.mu2.par_iter_mut(),
        plan.mu3.par_iter_mut(),
        plan.mu4.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs
            .into_par_iter()
            .enumerate()
            .for_each(|(j, (node, lo, hi, mode, mu2, mu3, mu4))| {
                (*node, *lo, *hi, *mode, *mu2, *mu3, *mu4) = plan_line(e_r[j], a[j], tail);
            });
    });
    Some(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tail(resolved_only: bool) -> WindowTail {
        WindowTail {
            e0: 1000.0,
            step: 47.5,
            x_c: 30.0,
            n: 400,
            pad: 400,
            length: 1200,
            resolved_only,
        }
    }

    #[test]
    fn plan_modes_cover_direct_conv_far_and_broad() {
        let t = tail(false);
        // A narrow line in the grid (conv), a far line beyond the padding
        // (far), a broad line (direct, full grid) and a NaN centre.
        let e_r = [5000.25, 1.0e9, 9000.0, f64::NAN];
        let a = [0.5, 0.5, 1.0e-6, 0.5];
        let plan = row_window_plan(&e_r, &a, &t, 3).unwrap();
        assert_eq!(plan.mode[0], MODE_CONV);
        assert_eq!(plan.mode[1], MODE_FAR);
        assert_eq!(
            (plan.lo[2], plan.hi[2], plan.mode[2]),
            (0, 399, MODE_DIRECT)
        );
        assert_eq!(plan.mu2[0].to_bits(), (0.5 / (0.5f64 * 0.5)).to_bits());
        let one = row_window_plan(&e_r, &a, &t, 1).unwrap();
        assert_eq!(one.node, plan.node);
        assert_eq!(one.lo, plan.lo);
        assert!(row_window_plan(&e_r, &a[..3], &t, 1).is_none());
    }

    #[test]
    fn resolved_only_widens_unresolved_lines() {
        let e_r = [5000.0];
        let a = [0.02];
        let narrow = row_window_plan(&e_r, &a, &tail(false), 1).unwrap();
        let widened = row_window_plan(&e_r, &a, &tail(true), 1).unwrap();
        assert!(narrow.hi[0] - narrow.lo[0] < 399);
        assert_eq!((widened.lo[0], widened.hi[0]), (0, 399));
        assert_eq!(widened.mode[0], MODE_DIRECT);
    }
}
