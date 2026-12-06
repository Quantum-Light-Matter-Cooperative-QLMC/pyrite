use ferrite_transport::moment_lookup::table_moments_batch;
use numpy::{
    Element, IntoPyArray, PyArray2, PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn native_slice<'a, T: Element>(
    name: &str,
    input: &'a PyReadonlyArray1<'_, T>,
) -> PyResult<&'a [T]> {
    if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    contiguous(name, input)
}

/// Borrow the packed table and query arrays under the GIL.
#[pyfunction]
pub(crate) fn radiative_table_moments_batch<'py>(
    py: Python<'py>,
    plasma: PyReadonlyArray1<'py, f64>,
    n_layers: usize,
    layers: PyReadonlyArray1<'py, i64>,
    energies_ev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let energies_ev = native_slice("energies_ev", &energies_ev)?;
    let out = table_moments_batch(
        native_slice("plasma", &plasma)?,
        n_layers,
        native_slice("layers", &layers)?,
        energies_ev,
    )
    .map_err(PyValueError::new_err)?;
    Array2::from_shape_vec((energies_ev.len(), 2), out)
        .map(|out| out.into_pyarray(py))
        .map_err(|err| PyValueError::new_err(err.to_string()))
}
