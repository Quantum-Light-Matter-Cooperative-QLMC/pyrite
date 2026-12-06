//! CPU segment escape means adapted from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (`crates/pyrite-spectrum/src/escape.rs`, `crates/pyrite-py/src/spectrum_host.rs`).
//! Validation: segment-escape-average

use numpy::{
    IntoPyArray, PyArray2, PyArrayDescrMethods, PyArrayDyn, PyReadonlyArray, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::{Array2, ArrayD, ArrayView1, Dimension, Zip},
};
use pyo3::{exceptions::PyValueError, prelude::*};

const SERIES_SWITCH: f64 = 1e-4;

fn mean_transmission(start: f64, end: f64) -> f64 {
    let lo = if start < end || start.is_nan() {
        start
    } else {
        end
    };
    let d = (end - start).abs();
    let ratio = if d > SERIES_SWITCH {
        -(-d).exp_m1() / d
    } else {
        1.0 - 0.5 * d + d * d / 6.0
    };
    (-lo).exp() * ratio
}

fn require_native_array<D: Dimension>(
    name: &str,
    array: &PyReadonlyArray<'_, f64, D>,
) -> PyResult<()> {
    if !array.is_aligned() || array.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    Ok(())
}

/// Evaluate the segment mean at each pair of matching float64 entries.
#[pyfunction]
pub(crate) fn spectrum_host_mean_transmission<'py>(
    py: Python<'py>,
    tau_start: PyReadonlyArrayDyn<'py, f64>,
    tau_end: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    require_native_array("tau_start", &tau_start)?;
    require_native_array("tau_end", &tau_end)?;
    let start = tau_start.as_array();
    let end = tau_end.as_array();
    if start.shape() != end.shape() {
        return Err(PyValueError::new_err(
            "tau_start and tau_end must have matching shapes",
        ));
    }
    let mut out = ArrayD::zeros(start.raw_dim());
    Zip::from(&mut out)
        .and(start)
        .and(end)
        .for_each(|slot, &start, &end| *slot = mean_transmission(start, end));
    Ok(out.into_pyarray(py))
}

// Evaluate the archived eight-lane pairwise reduction over products directly.
// This keeps the reduction order of NumPy's contiguous last-axis sum without
// allocating the product array.
fn pairwise_dot(path: ArrayView1<'_, f64>, mu: ArrayView1<'_, f64>) -> f64 {
    let n = path.len();
    let product = |i| path[i] * mu[i];
    if n < 8 {
        return (0..n).map(product).fold(0.0, |a, b| a + b);
    }
    if n > 128 {
        let middle = n / 2 / 8 * 8;
        let (left, right) = path.split_at(numpy::ndarray::Axis(0), middle);
        let (mu_left, mu_right) = mu.split_at(numpy::ndarray::Axis(0), middle);
        return pairwise_dot(left, mu_left) + pairwise_dot(right, mu_right);
    }

    let mut sums: [f64; 8] = std::array::from_fn(product);
    let end = n / 8 * 8;
    for block in (8..end).step_by(8) {
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum += product(block + lane);
        }
    }
    let head =
        ((sums[0] + sums[1]) + (sums[2] + sums[3])) + ((sums[4] + sums[5]) + (sums[6] + sums[7]));
    (end..n).map(product).fold(head, |a, b| a + b)
}

/// Reduce fraction-weighted means over padded pieces and ordered layers.
/// The serial kernel borrows strided inputs under the GIL and writes only the result.
#[pyfunction]
pub(crate) fn spectrum_host_piece_mean_transmission<'py>(
    py: Python<'py>,
    fraction: PyReadonlyArray2<'py, f64>,
    path_start: PyReadonlyArray3<'py, f64>,
    path_end: PyReadonlyArray3<'py, f64>,
    mu: PyReadonlyArray3<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    require_native_array("fraction", &fraction)?;
    require_native_array("path_start", &path_start)?;
    require_native_array("path_end", &path_end)?;
    require_native_array("mu", &mu)?;
    let (fraction, start, end, mu) = (
        fraction.as_array(),
        path_start.as_array(),
        path_end.as_array(),
        mu.as_array(),
    );
    let (rows, pieces) = fraction.dim();
    let (mu_rows, columns, layers) = mu.dim();
    if pieces == 0
        || rows != mu_rows
        || start.dim() != (rows, pieces, layers)
        || end.dim() != start.dim()
    {
        return Err(PyValueError::new_err(
            "incompatible piece transmission shapes",
        ));
    }
    let out = Array2::from_shape_fn((rows, columns), |(row, col)| {
        let start = start.index_axis(numpy::ndarray::Axis(0), row);
        let end = end.index_axis(numpy::ndarray::Axis(0), row);
        let mu_row = mu.index_axis(numpy::ndarray::Axis(0), row);
        let mu_col = mu_row.row(col);
        let term = |piece| {
            let a = pairwise_dot(start.row(piece), mu_col);
            let b = pairwise_dot(end.row(piece), mu_col);
            fraction[[row, piece]] * mean_transmission(a, b)
        };
        (1..pieces).map(term).fold(term(0), |a, b| a + b)
    });
    Ok(out.into_pyarray(py))
}
