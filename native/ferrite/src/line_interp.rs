//! Batched CXR line-table interpolation and gather from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58, adapted from
//! crates/pyrite-spectrum/src/line_interp.rs and crates/pyrite-py/src/spectrum.rs.
//!
//! Borrow C-order inputs under the GIL and give NumPy ownership of the output
//! buffers. Both gather bindings keep the inputs borrowed under the GIL
//! until the caller or its Rayon pool has finished reading them.

use ferrite_spectrum::line_interp::{Bracket, BracketView};
use numpy::{
    Element, IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arrays::contiguous;

fn invalid(message: &str) -> PyErr {
    PyValueError::new_err(message.to_owned())
}

pub(crate) fn shaped<'py, T: Element>(
    py: Python<'py>,
    values: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    values.into_pyarray(py).reshape(shape)
}

type BracketArrays<'py> = (
    Bound<'py, PyArrayDyn<i64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<bool>>,
    Bound<'py, PyArrayDyn<bool>>,
);

#[pyfunction]
/// Bracket resonance energies on a finite, positive, ascending energy grid.
pub(crate) fn line_bracket<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<BracketArrays<'py>> {
    bracket::<false, false>(py, energy, grid)
}

#[pyfunction]
/// Bracket resonance energies with one log denominator per energy interval.
pub(crate) fn line_bracket_spans<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<BracketArrays<'py>> {
    bracket::<true, false>(py, energy, grid)
}

#[pyfunction]
#[pyo3(signature = (energy, grid, *, spans = false))]
/// Bracket resonance energies with exact bucketed search on eligible grids.
pub(crate) fn line_bracket_bucketed<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
    spans: bool,
) -> PyResult<BracketArrays<'py>> {
    if spans {
        bracket::<true, true>(py, energy, grid)
    } else {
        bracket::<false, true>(py, energy, grid)
    }
}

fn bracket<'py, const PRECOMPUTE: bool, const BUCKETED: bool>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<BracketArrays<'py>> {
    let shape = energy.shape();
    if !(1..=2).contains(&shape.len()) {
        return Err(invalid("energy must be a 1-D or 2-D array"));
    }
    let x = contiguous("energy", &energy)?;
    let grid = contiguous("grid", &grid)?;
    let output = if BUCKETED {
        ferrite_spectrum::line_interp::line_bracket_bucketed::<PRECOMPUTE>(x, grid)
    } else {
        ferrite_spectrum::line_interp::line_bracket::<PRECOMPUTE>(x, grid)
    };
    let Bracket {
        idx,
        frac,
        log_frac,
        below,
        above,
    } = output.map_err(invalid)?;
    Ok((
        shaped(py, idx, shape)?,
        shaped(py, frac, shape)?,
        shaped(py, log_frac, shape)?,
        shaped(py, below, shape)?,
        shaped(py, above, shape)?,
    ))
}

type Gather<'py> = [Bound<'py, PyArrayDyn<f64>>; 5];

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn line_gather<'py>(
    py: Python<'py>,
    idx: PyReadonlyArrayDyn<'py, i64>,
    frac: PyReadonlyArrayDyn<'py, f64>,
    log_frac: PyReadonlyArrayDyn<'py, f64>,
    below: PyReadonlyArrayDyn<'py, bool>,
    above: PyReadonlyArrayDyn<'py, bool>,
    chi_re: PyReadonlyArray2<'py, f64>,
    chi_im: PyReadonlyArray2<'py, f64>,
    u_re: PyReadonlyArray2<'py, f64>,
    u_im: PyReadonlyArray2<'py, f64>,
    log_mu: PyReadonlyArray2<'py, f64>,
    table_row: PyReadonlyArray1<'py, i32>,
) -> PyResult<Gather<'py>> {
    gather_impl(
        py, idx, frac, log_frac, below, above, chi_re, chi_im, u_re, u_im, log_mu, table_row, 1,
    )
}

#[pyfunction]
#[pyo3(signature = (idx, frac, log_frac, below, above, chi_re, chi_im, u_re, u_im, log_mu, table_row, *, threads))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn line_gather_parallel<'py>(
    py: Python<'py>,
    idx: PyReadonlyArrayDyn<'py, i64>,
    frac: PyReadonlyArrayDyn<'py, f64>,
    log_frac: PyReadonlyArrayDyn<'py, f64>,
    below: PyReadonlyArrayDyn<'py, bool>,
    above: PyReadonlyArrayDyn<'py, bool>,
    chi_re: PyReadonlyArray2<'py, f64>,
    chi_im: PyReadonlyArray2<'py, f64>,
    u_re: PyReadonlyArray2<'py, f64>,
    u_im: PyReadonlyArray2<'py, f64>,
    log_mu: PyReadonlyArray2<'py, f64>,
    table_row: PyReadonlyArray1<'py, i32>,
    threads: usize,
) -> PyResult<Gather<'py>> {
    gather_impl(
        py, idx, frac, log_frac, below, above, chi_re, chi_im, u_re, u_im, log_mu, table_row,
        threads,
    )
}

#[allow(clippy::too_many_arguments)]
fn gather_impl<'py>(
    py: Python<'py>,
    idx: PyReadonlyArrayDyn<'py, i64>,
    frac: PyReadonlyArrayDyn<'py, f64>,
    log_frac: PyReadonlyArrayDyn<'py, f64>,
    below: PyReadonlyArrayDyn<'py, bool>,
    above: PyReadonlyArrayDyn<'py, bool>,
    chi_re: PyReadonlyArray2<'py, f64>,
    chi_im: PyReadonlyArray2<'py, f64>,
    u_re: PyReadonlyArray2<'py, f64>,
    u_im: PyReadonlyArray2<'py, f64>,
    log_mu: PyReadonlyArray2<'py, f64>,
    table_row: PyReadonlyArray1<'py, i32>,
    threads: usize,
) -> PyResult<Gather<'py>> {
    let shape = idx.shape();
    let (&[cols] | &[_, cols]) = shape else {
        return Err(invalid("idx must be a 1-D or 2-D array"));
    };
    if [frac.shape(), log_frac.shape(), below.shape(), above.shape()]
        .iter()
        .any(|other| *other != shape)
    {
        return Err(invalid(
            "all bracket arrays must have the same shape as idx",
        ));
    }
    let [n_rows, n_tab] = [chi_re.shape()[0], chi_re.shape()[1]];
    if n_tab < 2
        || [chi_im.shape(), u_re.shape(), u_im.shape()]
            .iter()
            .any(|other| *other != [n_rows, n_tab])
        || log_mu.shape()[1] != n_tab
    {
        return Err(invalid("incompatible coupling or log_mu table shape"));
    }

    let table_row = contiguous("table_row", &table_row)?;
    if table_row.len() != cols {
        return Err(invalid(
            "table_row must name one valid table row per column",
        ));
    }
    let bracket = BracketView {
        idx: contiguous("idx", &idx)?,
        frac: contiguous("frac", &frac)?,
        log_frac: contiguous("log_frac", &log_frac)?,
        below: contiguous("below", &below)?,
        above: contiguous("above", &above)?,
    };
    let couplings = [
        contiguous("chi_re", &chi_re)?,
        contiguous("chi_im", &chi_im)?,
        contiguous("u_re", &u_re)?,
        contiguous("u_im", &u_im)?,
    ];
    let log_mu = contiguous("log_mu", &log_mu)?;

    let [chi_re, chi_im, u_re, u_im, mu] = ferrite_spectrum::line_interp::line_gather_with_threads(
        bracket, couplings, log_mu, table_row, n_tab, threads,
    )
    .map_err(invalid)?;
    Ok([
        shaped(py, chi_re, shape)?,
        shaped(py, chi_im, shape)?,
        shaped(py, u_re, shape)?,
        shaped(py, u_im, shape)?,
        shaped(py, mu, shape)?,
    ])
}
