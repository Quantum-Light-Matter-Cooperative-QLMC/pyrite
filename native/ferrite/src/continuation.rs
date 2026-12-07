//! Bindings of `montecarlo/transport/_continuation_join.py`: the host run and
//! byte copies of staged continuation rounds.

use ferrite_transport::continuation;
use numpy::{PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arrays::contiguous;

// Independently created NumPy arrays can refer to the same external buffer.
fn reject_overlap(
    dst: &PyReadwriteArray1<'_, u8>,
    src_start: usize,
    src_bytes: usize,
) -> PyResult<()> {
    let dst_start = dst.data() as usize;
    if !dst.is_empty()
        && src_bytes != 0
        && dst_start < src_start.saturating_add(src_bytes)
        && src_start < dst_start.saturating_add(dst.len())
    {
        return Err(PyValueError::new_err("dst must not overlap the inputs"));
    }
    Ok(())
}

/// `dst[dst_start[r] : dst_start[r] + length[r]] = src[src_start[r] : src_start[r] + length[r]]`
/// for every run `r` (`_continuation_join._copy_runs`). Writes `dst` in place
/// while holding the GIL; an out-of-range run raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (dst, src, dst_start, src_start, length, *, row_bytes = 1, threads = 1))]
fn continuation_copy_runs(
    mut dst: PyReadwriteArray1<'_, u8>,
    src: PyReadonlyArray1<'_, u8>,
    dst_start: PyReadonlyArray1<'_, i64>,
    src_start: PyReadonlyArray1<'_, i64>,
    length: PyReadonlyArray1<'_, i64>,
    row_bytes: usize,
    threads: usize,
) -> PyResult<()> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if row_bytes == 0 {
        return Err(PyValueError::new_err("row_bytes must be positive"));
    }
    if dst_start.len() != src_start.len() || dst_start.len() != length.len() {
        return Err(PyValueError::new_err(
            "run tables must have the same length",
        ));
    }
    reject_overlap(&dst, src.data() as usize, src.len())?;
    for table in [&dst_start, &src_start, &length] {
        reject_overlap(
            &dst,
            table.data() as usize,
            table.len().saturating_mul(size_of::<i64>()),
        )?;
    }
    let dst = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("dst must be a C-contiguous 1-D array"))?;
    match continuation::copy_runs(
        dst,
        contiguous("src", &src)?,
        contiguous("dst_start", &dst_start)?,
        contiguous("src_start", &src_start)?,
        contiguous("length", &length)?,
        row_bytes,
        threads,
    ) {
        Some(()) => Ok(()),
        None => Err(PyValueError::new_err(
            "invalid copy run or unavailable worker pool",
        )),
    }
}

/// `dst[:] = src` for two flat byte arrays of equal size
/// (`_continuation_join._copy_bytes`). Writes `dst` in place while holding the
/// GIL; a size mismatch raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (dst, src, *, threads = 1))]
fn continuation_copy_bytes(
    mut dst: PyReadwriteArray1<'_, u8>,
    src: PyReadonlyArray1<'_, u8>,
    threads: usize,
) -> PyResult<()> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    if dst.len() != src.len() {
        return Err(PyValueError::new_err("dst and src must have the same size"));
    }
    reject_overlap(&dst, src.data() as usize, src.len())?;
    let dst_slice = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("dst must be a C-contiguous 1-D array"))?;
    let src = contiguous("src", &src)?;
    match continuation::copy_bytes(dst_slice, src, threads) {
        Some(()) => Ok(()),
        None => Err(PyValueError::new_err("copy worker pool is unavailable")),
    }
}

/// Register the native twins of the Numba kernels in `_continuation_join`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(continuation_copy_runs, m)?)?;
    m.add_function(wrap_pyfunction!(continuation_copy_bytes, m)?)?;
    Ok(())
}
