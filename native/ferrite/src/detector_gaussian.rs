use ferrite_detectors::gaussian::{GaussianError, filter_rows};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::arrays::contiguous;

/// Filter a C-contiguous float64 spectrum or batch, using sigma in bins.
#[pyfunction]
pub(crate) fn detector_gaussian_filter<'py>(
    py: Python<'py>,
    values: PyReadonlyArrayDyn<'py, f64>,
    sigma: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = values.shape();
    let Some(&cols) = shape.last() else {
        return Err(PyValueError::new_err("spectrum must have a last axis"));
    };
    let input = contiguous("values", &values)?;
    // Borrow the input under the GIL and transfer the output buffer to NumPy.
    filter_rows(input, cols, sigma)
        .map_err(|error| match error {
            GaussianError::InvalidInput(message) => PyValueError::new_err(message),
            GaussianError::Allocation(message) => PyMemoryError::new_err(message),
        })?
        .into_pyarray(py)
        .reshape(shape)
}
