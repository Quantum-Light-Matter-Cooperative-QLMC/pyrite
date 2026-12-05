//! Boundary helpers shared by every binding module, and module-level facts.

use numpy::ndarray::{Array2, Dimension};
use numpy::{
    Element, IntoPyArray, PyArray2, PyReadonlyArray, PyReadonlyArray1, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The bit pattern of a Numba `int64` argument, as `np.uint64(value)` reads it.
pub(crate) const fn bits(value: i64) -> u64 {
    value.cast_unsigned()
}

/// A C-contiguous array of any dimension as a flat slice, or a `ValueError`
/// naming the argument.
///
/// `PyReadonlyArray::as_slice` alone also accepts Fortran-order arrays and
/// then reads their columns as rows, so the C-contiguity flag is checked
/// explicitly first.
pub(crate) fn flat<'a, T: Element, D: Dimension>(
    name: &str,
    array: &'a PyReadonlyArray<'a, T, D>,
) -> PyResult<&'a [T]> {
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous array"
        )));
    }
    array
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a C-contiguous array")))
}

/// A C-contiguous 1-D array as a slice, or a `ValueError` naming the argument.
pub(crate) fn contiguous<'a, T: Element>(
    name: &str,
    array: &'a PyReadonlyArray1<'a, T>,
) -> PyResult<&'a [T]> {
    flat(name, array)
}

/// An owned copy of a C-contiguous array argument, or a `ValueError` naming it.
///
/// Kernels that release the GIL with `py.detach` must not hold a slice into a
/// Python-owned buffer across the release, so every array input is copied
/// into an owned buffer first, while the GIL is still held.
pub(crate) fn owned<T: Element + Clone, D: Dimension>(
    name: &str,
    array: &PyReadonlyArray<'_, T, D>,
) -> PyResult<Vec<T>> {
    Ok(flat(name, array)?.to_vec())
}

/// `ValueError` unless every named column has the first column's length.
pub(crate) fn check_lengths(columns: &[(&str, usize)]) -> PyResult<()> {
    let (first, expected) = columns[0];
    for &(name, len) in &columns[1..] {
        if len != expected {
            return Err(PyValueError::new_err(format!(
                "{name} has length {len}, but {first} has length {expected}"
            )));
        }
    }
    Ok(())
}

/// A row-major `rows x cols` float64 array from `values`.
pub(crate) fn matrix<'py>(
    py: Python<'py>,
    rows: usize,
    cols: usize,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let array = Array2::from_shape_vec((rows, cols), values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// `rows * cols`, or a `ValueError` on overflow.
pub(crate) fn area(rows: usize, cols: usize) -> PyResult<usize> {
    rows.checked_mul(cols)
        .ok_or_else(|| PyValueError::new_err("requested array is too large"))
}

/// Build facts of the extension: crate version, profile and target.
#[pyfunction]
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item(
        "profile",
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
    )?;
    info.set_item("target_arch", std::env::consts::ARCH)?;
    info.set_item("target_os", std::env::consts::OS)?;
    Ok(info)
}

/// Do nothing; measures the bare cost of crossing the boundary.
#[pyfunction]
const fn noop() {}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_info, m)?)?;
    m.add_function(wrap_pyfunction!(noop, m)?)?;
    Ok(())
}
