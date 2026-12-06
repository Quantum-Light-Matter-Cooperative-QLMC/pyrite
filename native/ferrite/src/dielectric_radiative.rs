use ferrite_transport::dielectric_radiative::dielectric_cell_moments;
use numpy::{
    IntoPyArray, PyArray2, PyArrayDescrMethods, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

/// Evaluate rows of [left, right, chi_left, chi_right, scale_ev] serially.
#[pyfunction]
pub(crate) fn dielectric_cell_moments_batch<'py>(
    py: Python<'py>,
    cells: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if cells.shape()[1] != 5 {
        return Err(PyValueError::new_err("cells must have five columns"));
    }
    if !cells.is_aligned() || cells.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(
            "cells must be aligned and native-endian",
        ));
    }
    let count = cells.shape()[0];
    let mut out = Vec::with_capacity(count * 2);
    for row in contiguous("cells", &cells)?.chunks_exact(5) {
        let (rate, first) = dielectric_cell_moments(row[0], row[1], row[2], row[3], row[4]);
        out.extend([rate, first]);
    }
    Array2::from_shape_vec((count, 2), out)
        .map(|out| out.into_pyarray(py))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}
