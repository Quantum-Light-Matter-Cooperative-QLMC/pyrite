//! CXR row planner from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Sources: crates/pyrite-spectrum/src/window_plan.rs and crates/pyrite-py/src/spectrum_host.rs.
//! Validation: node-support-window-tail

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const MODE_CONV: i64 = 0;
const MODE_DIRECT: i64 = 1;
const MODE_FAR: i64 = 2;

/// `2.0**52`, the radius cap of `_node_window._radius`.
const RADIUS_CAP: f64 = 4_503_599_627_370_496.0;

/// The `NodeTail` scalars the plan reads.
struct WindowTail {
    /// `tail.E0`: the first grid energy.
    e0: f64,
    /// `tail.step`: the uniform grid step.
    step: f64,
    /// `tail.x_c`: the exact-window half width in units of `1/a`.
    x_c: f64,
    /// `tail.n`: the grid size.
    n: i64,
    /// `tail.pad`: the deposit padding.
    pad: i64,
    /// `tail.length`: the padded deposit length.
    length: i64,
    /// `tail.resolved_only`: widen unresolved lines to the full grid.
    resolved_only: bool,
}

/// The seven outputs of [`row_window_plan`], one entry per line.
struct WindowPlan {
    /// The nearest grid node of each line centre.
    node: Vec<i64>,
    /// The first grid index of the exact window.
    lo: Vec<i64>,
    /// The last grid index of the exact window.
    hi: Vec<i64>,
    /// `MODE_CONV`, `MODE_DIRECT` or `MODE_FAR`.
    mode: Vec<i64>,
    /// `0.5 / (a * a)`.
    mu2: Vec<f64>,
    /// `2 * eps * mu2`.
    mu3: Vec<f64>,
    /// `3 * eps * eps * mu2`.
    mu4: Vec<f64>,
}

/// NumPy's float64 to int64 `astype` on x86-64: `cvttsd2si`, which yields
/// `i64::MIN` for NaN and out-of-range values.
#[cfg(target_arch = "x86_64")]
fn numpy_cast_i64(x: f64) -> i64 {
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if !(-TWO_POW_63..TWO_POW_63).contains(&x) {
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

fn row_window_plan(e_r: &[f64], a: &[f64], tail: &WindowTail) -> WindowPlan {
    let n = e_r.len();
    let mut plan = WindowPlan {
        node: Vec::with_capacity(n),
        lo: Vec::with_capacity(n),
        hi: Vec::with_capacity(n),
        mode: Vec::with_capacity(n),
        mu2: Vec::with_capacity(n),
        mu3: Vec::with_capacity(n),
        mu4: Vec::with_capacity(n),
    };
    for (&energy, &width) in e_r.iter().zip(a) {
        let (node, lo, hi, mode, mu2, mu3, mu4) = plan_line(energy, width, tail);
        plan.node.push(node);
        plan.lo.push(lo);
        plan.hi.push(hi);
        plan.mode.push(mode);
        plan.mu2.push(mu2);
        plan.mu3.push(mu3);
        plan.mu4.push(mu4);
    }
    plan
}

type WindowPlanArrays<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// Per-line node, clipped bounds, mode and three tail moments on a uniform grid.
///
/// The current CPU caller supplies equal-length C-contiguous float64 vectors.
/// Borrow them under the GIL and hand the seven completed buffers to NumPy.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_host_window_plan<'py>(
    py: Python<'py>,
    e_r: PyReadonlyArray1<'_, f64>,
    a: PyReadonlyArray1<'_, f64>,
    e0: f64,
    step: f64,
    x_c: f64,
    n: i64,
    pad: i64,
    length: i64,
    resolved_only: bool,
) -> PyResult<WindowPlanArrays<'py>> {
    let e_r = contiguous("E_r", &e_r)?;
    let a = contiguous("a_width", &a)?;
    if e_r.len() != a.len() {
        return Err(PyValueError::new_err(
            "E_r and a_width must have one length",
        ));
    }
    let tail = WindowTail {
        e0,
        step,
        x_c,
        n,
        pad,
        length,
        resolved_only,
    };
    let plan = row_window_plan(e_r, a, &tail);
    Ok((
        plan.node.into_pyarray(py),
        plan.lo.into_pyarray(py),
        plan.hi.into_pyarray(py),
        plan.mode.into_pyarray(py),
        plan.mu2.into_pyarray(py),
        plan.mu3.into_pyarray(py),
        plan.mu4.into_pyarray(py),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_plan_distinguishes_modes_and_widens_unresolved_rows() {
        let mut tail = WindowTail {
            e0: 1000.0,
            step: 1.0,
            x_c: 2.0,
            n: 64,
            pad: 64,
            length: 192,
            resolved_only: false,
        };
        let e_r = [1001.5, 800.0, 1030.0];
        let a = [1.0, 1.0, 0.1];
        let plan = row_window_plan(&e_r, &a, &tail);
        assert_eq!(plan.node, [2, -200, 30]);
        assert_eq!(plan.lo[0], 0);
        assert_eq!(plan.hi[0], 5);
        assert_eq!(plan.mode, [MODE_CONV, MODE_FAR, MODE_DIRECT]);
        assert_eq!(plan.mu2[0], 0.5);
        assert_eq!(plan.mu3[0], -0.5);
        assert_eq!(plan.mu4[0], 0.375);

        tail.resolved_only = true;
        let plan = row_window_plan(&e_r, &a, &tail);
        assert_eq!((plan.lo[0], plan.hi[0], plan.mode[0]), (0, 63, MODE_DIRECT));
    }
}
