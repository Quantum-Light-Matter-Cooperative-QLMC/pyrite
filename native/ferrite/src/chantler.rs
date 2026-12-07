//! Private binding for paired anomalous dispersion on the reflection table.
use ferrite_materials::chantler::chantler_f1f2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type Dispersion<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

#[pyfunction]
pub(crate) fn materials_chantler_f1f2<'py>(
    py: Python<'py>,
    energies: PyReadonlyArray1<'py, f64>,
    nodes: PyReadonlyArray1<'py, f64>,
    f1: PyReadonlyArray1<'py, f64>,
    f2: PyReadonlyArray1<'py, f64>,
) -> PyResult<Dispersion<'py>> {
    // The GIL keeps the NumPy borrows local to this call.
    let (f1, f2) = chantler_f1f2(
        contiguous("energies", &energies)?,
        contiguous("nodes", &nodes)?,
        contiguous("f1", &f1)?,
        contiguous("f2", &f2)?,
    )
    .map_err(|error| PyValueError::new_err(error.message()))?;
    Ok((f1.into_pyarray(py), f2.into_pyarray(py)))
}
