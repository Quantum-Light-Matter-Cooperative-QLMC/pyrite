//! Deterministic geometric baseline from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Source: crates/pyrite-core/src/continuum_grid.rs and crates/pyrite-py/src/grids.rs.

use numpy::{IntoPyArray, PyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

/// Match the basic floating-point operations and their grouping in
/// pyrite._continuum_grid._deterministic_geometric_nodes.
fn deterministic_geometric_nodes(floor: f64, stop: f64, ratio: f64) -> Option<Vec<f64>> {
    let mut nodes = vec![floor];
    let mut value = floor;
    loop {
        let next = value * ratio;
        if next >= stop {
            break;
        }
        if next <= value {
            return None;
        }
        nodes.push(next);
        value = next;
    }
    if nodes.len() > 1 && stop <= value * (1.0 + 0.5 * (ratio - 1.0)) {
        nodes.pop();
    }
    nodes.push(stop);
    Some(nodes)
}

#[pyfunction]
pub(crate) fn continuum_geometric_nodes<'py>(
    py: Python<'py>,
    floor: f64,
    stop: f64,
    ratio: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !(floor.is_finite()
        && stop.is_finite()
        && ratio.is_finite()
        && 0.0 < floor
        && floor < stop
        && ratio > 1.0)
    {
        return Err(PyValueError::new_err(
            "expected finite inputs with 0 < floor < stop and ratio > 1",
        ));
    }
    let nodes = py
        .detach(|| deterministic_geometric_nodes(floor, stop, ratio))
        .ok_or_else(|| PyValueError::new_err("ratio does not advance the grid"))?;
    Ok(nodes.into_pyarray(py))
}
