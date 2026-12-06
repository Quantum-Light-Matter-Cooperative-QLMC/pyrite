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
