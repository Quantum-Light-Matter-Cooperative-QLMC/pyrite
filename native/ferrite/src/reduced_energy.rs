use ferrite_materials::reduced_energy::sub_nodes;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
#[pyo3(signature = (nodes, values, inserted, born=None))]
pub(crate) fn bremslib_sub_nodes<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    inserted: PyReadonlyArray1<'py, f64>,
    born: Option<[PyReadonlyArray1<'py, f64>; 2]>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let born = match &born {
        Some([head, queries]) => Some((head.as_slice()?, queries.as_slice()?)),
        None => None,
    };
    let result = sub_nodes(
        nodes.as_slice()?,
        values.as_slice()?,
        born,
        inserted.as_slice()?,
    )
    .map_err(PyValueError::new_err)?;
    Ok(result.into_pyarray(py))
}
