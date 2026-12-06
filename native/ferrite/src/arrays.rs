use numpy::{Element, PyReadonlyArray, PyUntypedArrayMethods, ndarray::Dimension};
use pyo3::{PyResult, exceptions::PyValueError};

pub(crate) fn contiguous<'a, T: Element, D: Dimension>(
    name: &str,
    array: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    let error = || PyValueError::new_err(format!("{name} must be C-contiguous"));
    if !array.is_c_contiguous() {
        return Err(error());
    }
    array.as_slice().map_err(|_| error())
}
