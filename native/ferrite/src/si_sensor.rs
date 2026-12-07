use ferrite_detectors::si_sensor::{poisson_expected, uniform_width};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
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
