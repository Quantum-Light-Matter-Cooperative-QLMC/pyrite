//! Private cutoff-bound bindings from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (`crates/pyrite-py/src/cutoff_bound.rs`).

use ferrite_transport::cutoff_bound;
use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDescrMethods, PyReadonlyArray, PyReadonlyArray1,
    PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Dimension,
};
use pyo3::{
    exceptions::{PyValueError, PyZeroDivisionError},
    prelude::*,
};

use crate::arrays::contiguous;

type BoundResult<'py> = (Bound<'py, PyArray1<f64>>, bool);

fn native_slice<'a, T: Element, D: Dimension>(
    name: &str,
    input: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    contiguous(name, input)
}

#[pyfunction]
fn cutoff_solve_idle(
    lazy: bool,
    bound: f64,
    e_kev: f64,
    e_cut_kev: f64,
    step_ang: f64,
) -> PyResult<bool> {
    if lazy && e_kev > e_cut_kev && bound == 0.0 {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    Ok(cutoff_bound::cutoff_solve_idle(
        lazy, bound, e_kev, e_cut_kev, step_ang,
    ))
}

// Borrow the input tables under the GIL. Copy the destination, including its
// untouched tail, so both success and partial failure return the Numba state.
#[pyfunction]
fn cutoff_sbethe_bound<'py>(
    py: Python<'py>,
    bound: PyReadonlyArray1<'py, f64>,
    enabled: bool,
    counts: PyReadonlyArray1<'py, i64>,
    log_stopping: PyReadonlyArray2<'py, f64>,
) -> PyResult<BoundResult<'py>> {
    let mut out = native_slice("bound", &bound)?.to_vec();
    let [rows, cols] = log_stopping.shape() else {
        unreachable!()
    };
    if out.len() != *rows || out.len() != counts.len() {
        return Err(PyValueError::new_err("incompatible SBETHE row counts"));
    }
    let ok = cutoff_bound::sbethe_cutoff_bound(
        &mut out,
        enabled,
        native_slice("counts", &counts)?,
        native_slice("log_stopping", &log_stopping)?,
        *cols,
    );
    Ok((out.into_pyarray(py), ok))
}

#[pyfunction]
fn cutoff_lut_bound<'py>(
    py: Python<'py>,
    bound: PyReadonlyArray1<'py, f64>,
    lut_deds: PyReadonlyArray2<'py, f64>,
) -> PyResult<BoundResult<'py>> {
    let mut out = native_slice("bound", &bound)?.to_vec();
    let [rows, cols] = lut_deds.shape() else {
        unreachable!()
    };
    if out.len() != *rows {
        return Err(PyValueError::new_err("incompatible LUT row count"));
    }
    let ok = cutoff_bound::lut_cutoff_bound(&mut out, native_slice("lut_deds", &lut_deds)?, *cols);
    Ok((out.into_pyarray(py), ok))
}

#[pyfunction]
fn cutoff_add_soft_moment_bound<'py>(
    py: Python<'py>,
    ok: bool,
    bound: PyReadonlyArray1<'py, f64>,
    nel: PyReadonlyArray1<'py, i64>,
    plasma: PyReadonlyArray1<'py, f64>,
    cutoff_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<BoundResult<'py>> {
    let mut out = native_slice("bound", &bound)?.to_vec();
    if out.len() != nel.len() {
        return Err(PyValueError::new_err(
            "incompatible soft-moment layer count",
        ));
    }
    let ok = cutoff_bound::add_soft_moment_bound(
        ok,
        &mut out,
        native_slice("nel", &nel)?,
        native_slice("plasma", &plasma)?,
        native_slice("cutoff_kev", &cutoff_kev)?,
    );
    Ok((out.into_pyarray(py), ok))
}

#[pyfunction]
fn cutoff_widen_bound<'py>(
    py: Python<'py>,
    ok: bool,
    bound: PyReadonlyArray1<'py, f64>,
) -> PyResult<BoundResult<'py>> {
    let mut out = native_slice("bound", &bound)?.to_vec();
    let ok = cutoff_bound::widen_cutoff_bound(ok, &mut out);
    Ok((out.into_pyarray(py), ok))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(cutoff_solve_idle, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_sbethe_bound, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_lut_bound, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_add_soft_moment_bound, module)?)?;
    module.add_function(wrap_pyfunction!(cutoff_widen_bound, module)?)?;
    Ok(())
}
