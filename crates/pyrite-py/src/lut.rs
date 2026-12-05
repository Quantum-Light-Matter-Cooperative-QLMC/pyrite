//! Bindings of `montecarlo/transport/lut.py`: lookup-table indexing and linear interpolation.

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::lut;

use crate::common::{contiguous, flat};

/// Lower LUT index and interpolation fraction (`lut._lut_index_frac_scalar`).
/// Returns `(i, f)`.
#[pyfunction]
fn lut_lut_index_frac_scalar(
    e_kev: f64,
    log_e_min: f64,
    inv_dlog_e: f64,
    n_energy: i64,
) -> (i64, f64) {
    lut::lut_index_frac_scalar(e_kev, log_e_min, inv_dlog_e, n_energy)
}

/// Linear interpolation of a 1-D table (`lut._lut_lerp_1d`).
#[pyfunction]
fn lut_lut_lerp_1d(table: PyReadonlyArray1<'_, f64>, i: usize, f: f64) -> PyResult<f64> {
    let table = contiguous("table", &table)?;
    if i + 1 >= table.len() {
        return Err(PyValueError::new_err(
            "i must leave room for i + 1 in table",
        ));
    }
    Ok(lut::lut_lerp_1d(table, i, f))
}

/// Linear interpolation of row `row` of a 2-D table (`lut._lut_lerp_2d`).
#[pyfunction]
fn lut_lut_lerp_2d(
    table: PyReadonlyArray2<'_, f64>,
    row: usize,
    i: usize,
    f: f64,
) -> PyResult<f64> {
    let rows = table.shape()[0];
    let row_len = table.shape()[1];
    if row >= rows || i + 1 >= row_len {
        return Err(PyValueError::new_err("row or i out of range for table"));
    }
    Ok(lut::lut_lerp_2d(flat("table", &table)?, row, row_len, i, f))
}

/// Linear interpolation of element `(row, col)` of a 3-D table (`lut._lut_lerp_3d`).
#[pyfunction]
fn lut_lut_lerp_3d(
    table: PyReadonlyArray3<'_, f64>,
    row: usize,
    col: usize,
    i: usize,
    f: f64,
) -> PyResult<f64> {
    let shape = table.shape();
    if row >= shape[0] || col >= shape[1] || i + 1 >= shape[2] {
        return Err(PyValueError::new_err(
            "row, col or i out of range for table",
        ));
    }
    Ok(lut::lut_lerp_3d(
        flat("table", &table)?,
        shape[1],
        shape[2],
        row,
        col,
        i,
        f,
    ))
}

/// Register the native twins of the Numba kernels in `lut`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lut_lut_index_frac_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(lut_lut_lerp_1d, m)?)?;
    m.add_function(wrap_pyfunction!(lut_lut_lerp_2d, m)?)?;
    m.add_function(wrap_pyfunction!(lut_lut_lerp_3d, m)?)?;
    Ok(())
}
