//! Batched CXR line-table interpolation and gather from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58, adapted from
//! crates/pyrite-spectrum/src/line_interp.rs and crates/pyrite-py/src/spectrum.rs.
//!
//! Borrow C-order inputs under the GIL and give NumPy ownership of the output
//! buffers. The pilot runs serially, within the caller's CPU budget.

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

fn shaped<'py, T: Element>(
    py: Python<'py>,
    values: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    values.into_pyarray(py).reshape(shape)
}

type Bracket<'py> = (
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
) -> PyResult<Bracket<'py>> {
    bracket::<false>(py, energy, grid)
}

#[pyfunction]
/// Bracket resonance energies with one log denominator per energy interval.
pub(crate) fn line_bracket_spans<'py>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bracket<'py>> {
    bracket::<true>(py, energy, grid)
}

fn bracket<'py, const PRECOMPUTE: bool>(
    py: Python<'py>,
    energy: PyReadonlyArrayDyn<'py, f64>,
    grid: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bracket<'py>> {
    let shape = energy.shape();
    if !(1..=2).contains(&shape.len()) {
        return Err(invalid("energy must be a 1-D or 2-D array"));
    }
    let x = contiguous("energy", &energy)?;
    let grid = contiguous("grid", &grid)?;
    if grid.len() < 2 {
        return Err(invalid("grid must hold at least two nodes"));
    }
    let log_span = if PRECOMPUTE && !x.is_empty() {
        grid.windows(2)
            .map(|ends| ((ends[1] - ends[0]) / ends[0]).ln_1p())
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };

    let (mut idx, mut frac, mut log_frac, mut below, mut above) = (
        Vec::with_capacity(x.len()),
        Vec::with_capacity(x.len()),
        Vec::with_capacity(x.len()),
        Vec::with_capacity(x.len()),
        Vec::with_capacity(x.len()),
    );
    let last = grid.len() - 1;
    for &e in x {
        // NumPy's left lower bound sorts NaN queries after finite nodes.
        let hi = if e.is_nan() {
            last
        } else {
            grid.partition_point(|&v| v < e).clamp(1, last)
        };
        let x0 = grid[hi - 1];
        let x1 = grid[hi];
        let width = x1 - x0;
        idx.push(hi as i64);
        frac.push((e - x0) / width);
        let bounded = if e.is_nan() { e } else { e.max(x0).min(x1) };
        let log_width = if PRECOMPUTE {
            log_span[hi - 1]
        } else {
            (width / x0).ln_1p()
        };
        log_frac.push(((bounded - x0) / x0).ln_1p() / log_width);
        below.push(e <= grid[0]);
        above.push(e >= grid[last]);
    }
    Ok((
        shaped(py, idx, shape)?,
        shaped(py, frac, shape)?,
        shaped(py, log_frac, shape)?,
        shaped(py, below, shape)?,
        shaped(py, above, shape)?,
    ))
}

#[inline]
fn blend(table: &[f64], hi: usize, fraction: f64, below: bool, above: bool) -> f64 {
    if above {
        table[table.len() - 1]
    } else if below {
        table[0]
    } else {
        let f0 = table[hi - 1];
        f0 + fraction * (table[hi] - f0)
    }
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
    if table_row.len() != cols
        || table_row
            .iter()
            .any(|&row| row < 0 || row as usize >= n_rows)
    {
        return Err(invalid(
            "table_row must name one valid table row per column",
        ));
    }
    let idx = contiguous("idx", &idx)?;
    if idx.iter().any(|&hi| hi < 1 || hi as usize >= n_tab) {
        return Err(invalid("a bracket index falls outside [1, n_tab - 1]"));
    }
    let frac = contiguous("frac", &frac)?;
    let log_frac = contiguous("log_frac", &log_frac)?;
    let below = contiguous("below", &below)?;
    let above = contiguous("above", &above)?;
    let couplings = [
        contiguous("chi_re", &chi_re)?,
        contiguous("chi_im", &chi_im)?,
        contiguous("u_re", &u_re)?,
        contiguous("u_im", &u_im)?,
    ];
    let log_mu = contiguous("log_mu", &log_mu)?;

    let mut values: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(idx.len()));
    let mut mu = Vec::with_capacity(idx.len());
    for (i, &hi) in idx.iter().enumerate() {
        let base = table_row[i % cols] as usize * n_tab;
        let hi = hi as usize;
        for (out, table) in values.iter_mut().zip(couplings) {
            out.push(blend(
                &table[base..base + n_tab],
                hi,
                frac[i],
                below[i],
                above[i],
            ));
        }
        let mut attenuation = 0.0;
        for table in log_mu.chunks_exact(n_tab) {
            attenuation += blend(table, hi, log_frac[i], below[i], above[i]).exp();
        }
        mu.push(attenuation);
    }
    let [chi_re, chi_im, u_re, u_im] = values;
    Ok([
        shaped(py, chi_re, shape)?,
        shaped(py, chi_im, shape)?,
        shaped(py, u_re, shape)?,
        shaped(py, u_im, shape)?,
        shaped(py, mu, shape)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::blend;

    #[test]
    fn blend_uses_table_endpoints_for_out_of_range_queries() {
        let table = [-0.0_f64, 4.0, 8.0];

        assert_eq!(
            blend(&table, 1, f64::NEG_INFINITY, true, false).to_bits(),
            table[0].to_bits()
        );
        assert_eq!(blend(&table, 2, f64::INFINITY, false, true), table[2]);
    }

    #[test]
    fn blend_interpolates_the_selected_interval() {
        let table = [1.0, 4.0, 8.0];

        assert_eq!(blend(&table, 2, 0.25, false, false), 5.0);
        assert!(blend(&table, 2, f64::NAN, false, false).is_nan());
    }
}
