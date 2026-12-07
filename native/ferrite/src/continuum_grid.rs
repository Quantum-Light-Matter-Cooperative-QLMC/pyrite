use ferrite_core::continuum_grid::{GridError, deterministic_geometric_nodes};
use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
pub(crate) fn continuum_geometric_nodes<'py>(
    py: Python<'py>,
    floor: f64,
    stop: f64,
    ratio: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = py
        .detach(|| deterministic_geometric_nodes(floor, stop, ratio))
        .map_err(|error| match error {
            GridError::InvalidInputs => {
                PyValueError::new_err("expected finite inputs with 0 < floor < stop and ratio > 1")
            }
            GridError::NonadvancingRatio => {
                PyValueError::new_err("ratio does not advance the grid")
            }
        })?;
    Ok(nodes.into_pyarray(py))
}
