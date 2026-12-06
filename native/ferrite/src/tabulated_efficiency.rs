//! CPU qualification port of Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-detectors/src/tabulated.rs and crates/pyrite-py/src/detectors.rs).
//! The bindings borrow contiguous inputs and reuse PyRITE's validated curve data.

use numpy::{
    IntoPyArray, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
    ndarray::ArrayD,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn interpolate(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    if query.is_nan() {
        return query;
    }
    let upper = nodes.partition_point(|&node| node <= query);
    if upper == 0 {
        return 0.0;
    }
    let lower = upper - 1;
    if nodes[lower] == query {
        return values[lower];
    }
    if upper == nodes.len() {
        return 0.0;
    }
    let slope = (values[upper] - values[lower]) / (nodes[upper] - nodes[lower]);
    let mut value = slope * (query - nodes[lower]) + values[lower];
    if value.is_nan() {
        value = slope * (query - nodes[upper]) + values[upper];
        if value.is_nan() && values[lower] == values[upper] {
            value = values[lower];
        }
    }
    value
}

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
        .map(|&query| interpolate(query, nodes, values))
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
        .map(|&query| query >= low && query <= high)
        .collect();
    shaped_array(py, shape, result)
}

#[cfg(test)]
mod tests {
    use super::interpolate;

    #[test]
    fn curve_bands_and_edges() {
        let nodes = [1.0, 2.0, 4.0, 8.0];
        let values: [f64; 4] = [0.1, -0.0, 0.25, 1.0];
        for (&node, &value) in nodes.iter().zip(values.iter()) {
            assert_eq!(
                interpolate(node, &nodes, &values).to_bits(),
                value.to_bits()
            );
        }
        assert_eq!(interpolate(0.5, &nodes, &values), 0.0);
        assert_eq!(interpolate(9.0, &nodes, &values), 0.0);
        assert_eq!(interpolate(3.0, &nodes, &values), 0.125);
        assert!(interpolate(f64::NAN, &nodes, &values).is_nan());
    }
}
