use ferrite_detectors::graded::{outside_mass, response_kernel};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::arrays::contiguous;

#[pyfunction]
pub(crate) fn detector_graded_kernel<'py>(
    py: Python<'py>,
    energy: PyReadonlyArray1<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
    sigma: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let energy = contiguous("energy", &energy)?;
    let widths = contiguous("widths", &widths)?;
    if energy.len() < 2 || widths.len() != energy.len() {
        return Err(PyValueError::new_err(
            "energy and widths must be matching grids",
        ));
    }
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(PyValueError::new_err("sigma must be finite and positive"));
    }
    response_kernel(energy, widths, sigma)
        .map_err(PyMemoryError::new_err)?
        .into_pyarray(py)
        .reshape([energy.len(), energy.len()])
}

type WindowMass<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
pub(crate) fn detector_graded_outside_mass<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
    below: PyReadonlyArray1<'py, f64>,
    above: PyReadonlyArray1<'py, f64>,
) -> PyResult<WindowMass<'py>> {
    let cols = values.shape()[1];
    let values = contiguous("values", &values)?;
    let widths = contiguous("widths", &widths)?;
    let below = contiguous("below", &below)?;
    let above = contiguous("above", &above)?;
    if cols == 0 || widths.len() != cols || below.len() != cols || above.len() != cols {
        return Err(PyValueError::new_err(
            "widths and probabilities must match the spectrum axis",
        ));
    }
    let (low, high) = outside_mass(values, widths, below, above);
    Ok((low.into_pyarray(py), high.into_pyarray(py)))
}
