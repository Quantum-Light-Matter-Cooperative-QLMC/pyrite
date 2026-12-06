//! Checked host binding from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-py/src/host_geometry.rs).

use ferrite_transport::geometry;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type PrismExit<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i8>>);

/// Qualify signed exit distances and face codes for aligned, C-order float64 ray batches.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn first_prism_exit<'py>(
    py: Python<'py>,
    r: PyReadonlyArray2<'py, f64>,
    d: PyReadonlyArray2<'py, f64>,
    z_min_ang: f64,
    z_max_ang: f64,
    finite_xy: bool,
    width_ang: f64,
    height_ang: f64,
) -> PyResult<PrismExit<'py>> {
    if r.shape()[1] != 3 || d.shape()[1] != 3 {
        return Err(PyValueError::new_err("r and d must have shape (n, 3)"));
    }
    if r.shape()[0] != d.shape()[0] {
        return Err(PyValueError::new_err(
            "r and d must have the same number of rows",
        ));
    }

    // Borrow row-major triples while attached to Python. The archived boundary
    // detached and allocated two owned copies of each input.
    let (r, _) = contiguous("r", &r)?.as_chunks::<3>();
    let (d, _) = contiguous("d", &d)?.as_chunks::<3>();
    let (distances, faces) =
        geometry::first_prism_exit(r, d, z_min_ang, z_max_ang, finite_xy, width_ang, height_ang);
    Ok((distances.into_pyarray(py), faces.into_pyarray(py)))
}
