//! Bindings of `montecarlo/transport/_jit_cutoff_bound.py`: energy-cutoff step bounds.
//!
//! The Numba kernels mutate `bound` in place; each binding here works on a
//! copy and returns `(modified_bound, ok)`.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::cutoff_bound;

use crate::common::{check_lengths, contiguous, owned};

/// True when the midpoint cutoff solve provably cannot truncate this row
/// (`_jit_cutoff_bound.cutoff_solve_idle`).
#[pyfunction]
fn cutoff_cutoff_solve_idle(
    lazy: bool,
    bound: f64,
    e_kev: f64,
    e_cut_kev: f64,
    step_ang: f64,
) -> bool {
    cutoff_bound::cutoff_solve_idle(lazy, bound, e_kev, e_cut_kev, step_ang)
}

/// SBETHE log-stopping bound per layer (`_jit_cutoff_bound.sbethe_cutoff_bound`).
/// Returns `(bound, ok)`.
#[pyfunction]
fn cutoff_sbethe_cutoff_bound<'py>(
    py: Python<'py>,
    bound: PyReadonlyArray1<'py, f64>,
    enabled: bool,
    counts: PyReadonlyArray1<'py, i64>,
    log_stopping: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool)> {
    let bound_in = contiguous("bound", &bound)?;
    let counts = owned("counts", &counts)?;
    check_lengths(&[("bound", bound_in.len()), ("counts", counts.len())])?;
    let row_len = log_stopping.shape()[1];
    if counts.iter().any(|&c| c < 0 || c as usize > row_len) {
        return Err(PyValueError::new_err(
            "counts must be non-negative and within the log_stopping row",
        ));
    }
    let log_stopping = owned("log_stopping", &log_stopping)?;
    let mut out = bound_in.to_vec();
    let ok = py.detach(|| {
        cutoff_bound::sbethe_cutoff_bound(&mut out, enabled, &counts, &log_stopping, row_len)
    });
    Ok((out.into_pyarray(py), ok))
}

/// LUT stopping row-maximum bound per layer (`_jit_cutoff_bound.lut_cutoff_bound`).
/// Returns `(bound, ok)`.
#[pyfunction]
fn cutoff_lut_cutoff_bound<'py>(
    py: Python<'py>,
    bound: PyReadonlyArray1<'py, f64>,
    lut_deds: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool)> {
    let bound_in = contiguous("bound", &bound)?;
    if bound_in.len() != lut_deds.shape()[0] {
        return Err(PyValueError::new_err(
            "bound must have one entry per lut_deds row",
        ));
    }
    let row_len = lut_deds.shape()[1];
    let lut_deds = owned("lut_deds", &lut_deds)?;
    let mut out = bound_in.to_vec();
    let ok = py.detach(|| cutoff_bound::lut_cutoff_bound(&mut out, &lut_deds, row_len));
    Ok((out.into_pyarray(py), ok))
}

/// Add the table soft radiative stopping bound (`_jit_cutoff_bound.add_soft_moment_bound`).
/// Returns `(bound, ok)`.
#[pyfunction]
fn cutoff_add_soft_moment_bound<'py>(
    py: Python<'py>,
    ok: bool,
    bound: PyReadonlyArray1<'py, f64>,
    nel: PyReadonlyArray1<'py, i64>,
    plasma: PyReadonlyArray1<'py, f64>,
    cutoff_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool)> {
    let bound_in = contiguous("bound", &bound)?;
    let nel = owned("nel", &nel)?;
    check_lengths(&[("bound", bound_in.len()), ("nel", nel.len())])?;
    let plasma = owned("plasma", &plasma)?;
    let cutoff_kev = owned("cutoff_kev", &cutoff_kev)?;
    let mut out = bound_in.to_vec();
    let ok =
        py.detach(|| cutoff_bound::add_soft_moment_bound(ok, &mut out, &nel, &plasma, &cutoff_kev));
    Ok((out.into_pyarray(py), ok))
}

/// Apply the rounding margin (`_jit_cutoff_bound.widen_cutoff_bound`).
/// Returns `(bound, ok)`.
#[pyfunction]
fn cutoff_widen_cutoff_bound<'py>(
    py: Python<'py>,
    ok: bool,
    bound: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, bool)> {
    let bound_in = contiguous("bound", &bound)?;
    let mut out = bound_in.to_vec();
    let ok = py.detach(|| cutoff_bound::widen_cutoff_bound(ok, &mut out));
    Ok((out.into_pyarray(py), ok))
}

/// Register the native twins of the Numba kernels in `_jit_cutoff_bound`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cutoff_cutoff_solve_idle, m)?)?;
    m.add_function(wrap_pyfunction!(cutoff_sbethe_cutoff_bound, m)?)?;
    m.add_function(wrap_pyfunction!(cutoff_lut_cutoff_bound, m)?)?;
    m.add_function(wrap_pyfunction!(cutoff_add_soft_moment_bound, m)?)?;
    m.add_function(wrap_pyfunction!(cutoff_widen_cutoff_bound, m)?)?;
    Ok(())
}
