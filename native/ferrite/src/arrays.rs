use numpy::{Element, PyReadonlyArray, PyUntypedArrayMethods, ndarray::Dimension};
use pyo3::{PyResult, exceptions::PyValueError};

pub(crate) fn contiguous<'a, T: Element, D: Dimension>(
    name: &str,
    array: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    let error = || PyValueError::new_err(format!("{name} must be C-contiguous"));
    if !array.is_c_contiguous() {
        return Err(error());
    }
    array.as_slice().map_err(|_| error())
}

/// Compute the common shape for borrowed NumPy views and check its allocation size.
pub(crate) fn broadcast_shape(
    args: &[numpy::ndarray::ArrayViewD<'_, f64>],
    label: &str,
) -> PyResult<Vec<usize>> {
    let rank = args.iter().map(|arg| arg.ndim()).max().unwrap_or(0);
    let mut shape = vec![1; rank];
    for arg in args {
        for (out, &extent) in shape.iter_mut().rev().zip(arg.shape().iter().rev()) {
            if *out == 1 {
                *out = extent;
            } else if extent != 1 && extent != *out {
                return Err(PyValueError::new_err(format!(
                    "{label} inputs cannot broadcast together"
                )));
            }
        }
    }
    let bytes = shape
        .iter()
        .filter(|&&extent| extent != 0)
        .try_fold(size_of::<f64>(), |bytes, &extent| bytes.checked_mul(extent));
    if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return Err(PyValueError::new_err(format!(
            "{label} broadcast grid is too large"
        )));
    }
    Ok(shape)
}

/// Match NumPy's sum over a contiguous float64 axis.
/// Adapted from numpy/_core/src/umath/loops_utils.h.src, NumPy Developers (BSD-3-Clause).
/// See LICENSE-NUMPY.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    if values.len() < 8 {
        return values.iter().copied().fold(-0.0, |sum, x| sum + x);
    }
    if values.len() <= BLOCK {
        let mut accum = [0.0; 8];
        accum.copy_from_slice(&values[..8]);
        let chunks = values[8..].chunks_exact(8);
        let remainder = chunks.remainder();
        for chunk in chunks {
            for (sum, &x) in accum.iter_mut().zip(chunk) {
                *sum += x;
            }
        }
        let sum = ((accum[0] + accum[1]) + (accum[2] + accum[3]))
            + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
        return remainder.iter().copied().fold(sum, |sum, x| sum + x);
    }
    let mid = (values.len() / 2) & !7;
    pairwise_sum(&values[..mid]) + pairwise_sum(&values[mid..])
}
