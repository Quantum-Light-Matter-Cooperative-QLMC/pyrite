use ferrite_detectors::tabulated::{tabulated_call, tabulated_covers};
use numpy::{
    IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::ArrayD,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn shaped_array<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: &[usize],
    values: Vec<T>,
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    ArrayD::from_shape_vec(shape, values)
        .map(|array| array.into_pyarray(py))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Interpolate on the validated, ascending TabulatedEfficiency samples.
#[pyfunction]
pub(crate) fn detectors_tabulated_call<'py>(
    py: Python<'py>,
    energy_e_v: PyReadonlyArrayDyn<'py, f64>,
    nodes: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = energy_e_v.shape();
    let queries = contiguous("energy_eV", &energy_e_v)?;
    let nodes = contiguous("nodes", &nodes)?;
    let values = contiguous("values", &values)?;
    if nodes.len() < 2 || nodes.len() != values.len() {
        return Err(PyValueError::new_err(
            "expected two or more equal-length curve samples",
        ));
    }
    let result = queries
        .iter()
        .map(|&query| tabulated_call(query, nodes, values))
        .collect();
    shaped_array(py, shape, result)
}

/// Return the inclusive TabulatedEfficiency coverage mask.
#[pyfunction]
pub(crate) fn detectors_tabulated_covers<'py>(
    py: Python<'py>,
    energy_e_v: PyReadonlyArrayDyn<'py, f64>,
    low: f64,
    high: f64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let shape = energy_e_v.shape();
    let queries = contiguous("energy_eV", &energy_e_v)?;
    let result = queries
        .iter()
        .map(|&query| tabulated_covers(query, low, high))
        .collect();
    shaped_array(py, shape, result)
}
