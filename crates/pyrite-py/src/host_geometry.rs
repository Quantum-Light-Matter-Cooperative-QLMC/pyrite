//! Bindings of `montecarlo/geometry.py`: the host prism-exit loop.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::geometry;

use crate::common::owned;

/// Return type of `geometry_first_prism_exit`: `(distances, faces)`.
type PrismExit<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i8>>);

/// Signed distance of every ray of the `(n, 3)` arrays to its first exit-side
/// prism face (`montecarlo/geometry._first_prism_exit_numba`). Returns
/// `(distances, faces)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn geometry_first_prism_exit<'py>(
    py: Python<'py>,
    r: PyReadonlyArray2<'py, f64>,
    d: PyReadonlyArray2<'py, f64>,
    z_min_ang: f64,
    z_max_ang: f64,
    finite_xy: bool,
    width_ang: f64,
    height_ang: f64,
) -> PyResult<PrismExit<'py>> {
    let rows = r.shape()[0];
    if r.shape()[1] != 3 || d.shape()[1] != 3 {
        return Err(PyValueError::new_err("r and d must have shape (n, 3)"));
    }
    if d.shape()[0] != rows {
        return Err(PyValueError::new_err(
            "r and d must have the same number of rows",
        ));
    }
    let r_flat = owned("r", &r)?;
    let d_flat = owned("d", &d)?;
    let triples = |v: Vec<f64>| -> Vec<[f64; 3]> { v.as_chunks::<3>().0.to_vec() };
    let (distances, faces) = py.detach(|| {
        geometry::first_prism_exit(
            &triples(r_flat),
            &triples(d_flat),
            z_min_ang,
            z_max_ang,
            finite_xy,
            width_ang,
            height_ang,
        )
    });
    Ok((distances.into_pyarray(py), faces.into_pyarray(py)))
}

/// Register the native twin of the Numba kernel in `montecarlo/geometry`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(geometry_first_prism_exit, m)?)?;
    Ok(())
}
