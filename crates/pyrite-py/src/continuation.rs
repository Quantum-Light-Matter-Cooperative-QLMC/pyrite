//! Bindings of `montecarlo/transport/_continuation_join.py`: the host run and
//! byte copies of staged continuation rounds.

use numpy::{PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::continuation;

use crate::common::{check_lengths, contiguous};

/// `dst[dst_start[r] : dst_start[r] + length[r]] = src[src_start[r] : src_start[r] + length[r]]`
/// for every run `r` (`_continuation_join._copy_runs`). Writes `dst` in place
/// while holding the GIL; an out-of-range run raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (dst, src, dst_start, src_start, length, *, threads = 1))]
fn continuation_copy_runs(
    mut dst: PyReadwriteArray1<'_, u8>,
    src: PyReadonlyArray1<'_, u8>,
    dst_start: PyReadonlyArray1<'_, i64>,
    src_start: PyReadonlyArray1<'_, i64>,
    length: PyReadonlyArray1<'_, i64>,
    threads: usize,
) -> PyResult<()> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    let dst_slice = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("dst must be a C-contiguous 1-D array"))?;
    let src = contiguous("src", &src)?;
    let dst_start = contiguous("dst_start", &dst_start)?;
    let src_start = contiguous("src_start", &src_start)?;
    let length = contiguous("length", &length)?;
    check_lengths(&[
        ("dst_start", dst_start.len()),
        ("src_start", src_start.len()),
        ("length", length.len()),
    ])?;
    match continuation::copy_runs(dst_slice, src, dst_start, src_start, length, threads) {
        Some(()) => Ok(()),
        None => Err(PyValueError::new_err("a run falls outside dst or src")),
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
    let dst_slice = dst
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("dst must be a C-contiguous 1-D array"))?;
    let src = contiguous("src", &src)?;
    match continuation::copy_bytes(dst_slice, src, threads) {
        Some(()) => Ok(()),
        None => Err(PyValueError::new_err("dst and src must have the same size")),
    }
}

/// Register the native twins of the Numba kernels in `_continuation_join`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(continuation_copy_runs, m)?)?;
    m.add_function(wrap_pyfunction!(continuation_copy_bytes, m)?)?;
    Ok(())
}
