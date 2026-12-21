use crate::arrays::contiguous;
use ferrite_detectors::si_sensor::{poisson_expected, uniform_width};
use ferrite_detectors::timepix::split_fractions;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

/// Expected counts for one spectrum. Python owns the acquisition RNG.
#[pyfunction]
pub(crate) fn si_poisson_expected<'py>(
    py: Python<'py>,
    grid: PyReadonlyArrayDyn<'py, f64>,
    density: PyReadonlyArrayDyn<'py, f64>,
    time_s: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if grid.ndim() != 1 || grid.len() < 2 {
        return Err(PyValueError::new_err(
            "energy grid must be 1-D with at least two nodes",
        ));
    }
    // Borrow the contiguous float64 inputs while holding the GIL.
    let nodes = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("energy grid must be contiguous and aligned"))?;
    let width = uniform_width(nodes).map_err(PyValueError::new_err)?;
    if density.shape() != grid.shape() {
        return Err(PyValueError::new_err(
            "detected density shape must match energy grid",
        ));
    }
    let density = density
        .as_slice()
        .map_err(|_| PyValueError::new_err("detected density must be contiguous and aligned"))?;

    Ok(poisson_expected(nodes, density, time_s, width).into_pyarray(py))
}

/// Split Gaussian clouds without changing Python's seeded draw order.
#[pyfunction(signature = (x_um, y_um, sigma_um, pitch_um, half=1))]
pub(crate) fn timepix_split_fractions<'py>(
    py: Python<'py>,
    x_um: PyReadonlyArray1<'py, f64>,
    y_um: PyReadonlyArray1<'py, f64>,
    sigma_um: f64,
    pitch_um: f64,
    half: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = contiguous("x_um", &x_um)?;
    let y = contiguous("y_um", &y_um)?;
    if x.len() != y.len() {
        return Err(PyValueError::new_err(
            "hit coordinates must have equal length",
        ));
    }
    if half != 1 {
        return Err(PyValueError::new_err("expected a 3x3 neighborhood"));
    }
    if !sigma_um.is_finite() || sigma_um <= 0.0 {
        return Err(PyValueError::new_err(
            "sigma_um must be finite and positive",
        ));
    }
    if !pitch_um.is_finite() || pitch_um <= 0.0 {
        return Err(PyValueError::new_err(
            "pitch_um must be finite and positive",
        ));
    }
    split_fractions(x, y, sigma_um, pitch_um)
        .map_err(PyMemoryError::new_err)?
        .into_pyarray(py)
        .reshape([x.len(), 9])
}
