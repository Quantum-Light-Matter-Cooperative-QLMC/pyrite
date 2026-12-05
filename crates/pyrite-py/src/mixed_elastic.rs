//! Mixed (class II) elastic scattering bindings
//! (`montecarlo/transport/mixed_elastic.py`).

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::mixed_elastic as kernels;

use crate::common::{contiguous, flat};

fn invalid_table() -> PyErr {
    PyValueError::new_err("invalid mixed-elastic table dimensions, range, or index")
}

/// A non-negative Python int as `usize`, or a `ValueError`.
fn index(name: &str, value: i64) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} must be non-negative")))
}

/// The `tables` tuple `(hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)`
/// as slices, with matching lengths.
fn tables<'a>(
    hard_fraction: &'a PyReadonlyArray1<'_, f64>,
    t1_lo: &'a PyReadonlyArray1<'_, f64>,
    t1_hi: &'a PyReadonlyArray1<'_, f64>,
    t2_lo: &'a PyReadonlyArray1<'_, f64>,
    t2_cross: &'a PyReadonlyArray1<'_, f64>,
    t2_hi: &'a PyReadonlyArray1<'_, f64>,
) -> PyResult<[&'a [f64]; 6]> {
    let columns = [
        ("hard_fraction", contiguous("hard_fraction", hard_fraction)?),
        ("t1_lo", contiguous("t1_lo", t1_lo)?),
        ("t1_hi", contiguous("t1_hi", t1_hi)?),
        ("t2_lo", contiguous("t2_lo", t2_lo)?),
        ("t2_cross", contiguous("t2_cross", t2_cross)?),
        ("t2_hi", contiguous("t2_hi", t2_hi)?),
    ];
    let width = columns[0].1.len();
    for (name, column) in columns {
        if column.len() != width {
            return Err(PyValueError::new_err(format!(
                "{name} has length {}, but hard_fraction has length {width}",
                column.len()
            )));
        }
    }
    Ok([
        columns[0].1,
        columns[1].1,
        columns[2].1,
        columns[3].1,
        columns[4].1,
        columns[5].1,
    ])
}

/// Layer tables: the row-major `start`/`length` arrays and `L`/`n_el`.
/// `n_el` must be the tables' second dimension.
fn layer<'a>(
    start: &'a PyReadonlyArray2<'_, i64>,
    length: &'a PyReadonlyArray2<'_, i64>,
    l: i64,
    n_el: i64,
) -> PyResult<(&'a [i64], &'a [i64], usize, usize)> {
    if start.shape() != length.shape() {
        return Err(PyValueError::new_err(
            "start and length must have the same shape",
        ));
    }
    let n_el = index("n_el", n_el)?;
    if n_el != start.shape()[1] {
        return Err(PyValueError::new_err(
            "n_el must be the second dimension of start and length",
        ));
    }
    Ok((
        flat("start", start)?,
        flat("length", length)?,
        index("L", l)?,
        n_el,
    ))
}

/// Macroscopic hard elastic cross section [1/cm] of one element
/// (`mixed_elastic._mixed_hard_rate_scalar`).
///
/// Validation: mixed-elastic-split
#[pyfunction]
fn mixed_elastic_mixed_hard_rate_scalar(
    e_kev: f64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    start: i64,
    length: i64,
) -> PyResult<f64> {
    kernels::mixed_hard_rate_scalar(
        e_kev,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        contiguous("hard_fraction", &hard_fraction)?,
        index("start", start)?,
        index("length", length)?,
    )
    .ok_or_else(invalid_table)
}

/// Upper bound [1/cm] of one element's hard rate on `[E_low, E_high]`
/// (`mixed_elastic._hard_rate_bound_scalar`).
///
/// Validation: mixed-elastic-split
#[pyfunction]
fn mixed_elastic_hard_rate_bound_scalar(
    e_low: f64,
    e_high: f64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    start: i64,
    length: i64,
) -> PyResult<f64> {
    kernels::hard_rate_bound_scalar(
        e_low,
        e_high,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        contiguous("hard_fraction", &hard_fraction)?,
        index("start", start)?,
        index("length", length)?,
    )
    .ok_or_else(invalid_table)
}

/// Upper bound [1/cm] of a layer's hard elastic rate (`mixed_elastic._layer_hard_rate_bound`).
///
/// Validation: mixed-elastic-split
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_elastic_layer_hard_rate_bound(
    e_low: f64,
    e_high: f64,
    l: i64,
    n_el: i64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    start: PyReadonlyArray2<'_, i64>,
    length: PyReadonlyArray2<'_, i64>,
) -> PyResult<f64> {
    let (start, length, l, n_el) = layer(&start, &length, l, n_el)?;
    kernels::layer_hard_rate_bound(
        e_low,
        e_high,
        l,
        n_el,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        contiguous("hard_fraction", &hard_fraction)?,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Upper bound of a rate linear between the knots of `log_grid`
/// (`mixed_elastic._grid_rate_bound`).
///
/// Validation: mixed-elastic-hinge
#[pyfunction]
fn mixed_elastic_grid_rate_bound(
    rate: PyReadonlyArray1<'_, f64>,
    log_grid: PyReadonlyArray1<'_, f64>,
    n: i64,
    log_low: f64,
    log_high: f64,
) -> PyResult<f64> {
    kernels::grid_rate_bound(
        contiguous("rate", &rate)?,
        contiguous("log_grid", &log_grid)?,
        index("n", n)?,
        log_low,
        log_high,
    )
    .ok_or_else(invalid_table)
}

/// Element whose true hard rate at `e_kev` holds `target`; -1 rejects
/// (`mixed_elastic._mixed_hard_element`).
///
/// Validation: mixed-elastic-split
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_elastic_mixed_hard_element(
    target: f64,
    e_kev: f64,
    l: i64,
    n_el: i64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    start: PyReadonlyArray2<'_, i64>,
    length: PyReadonlyArray2<'_, i64>,
) -> PyResult<i64> {
    let (start, length, l, n_el) = layer(&start, &length, l, n_el)?;
    kernels::mixed_hard_element(
        target,
        e_kev,
        l,
        n_el,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        contiguous("hard_fraction", &hard_fraction)?,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Step length [Angstrom] and what ends it (`mixed_elastic._plan_mixed_step`).
/// Returns `(length, end)`.
///
/// Validation: mixed-elastic-hinge
#[pyfunction]
fn mixed_elastic_plan_mixed_step(
    elastic: f64,
    inelastic: f64,
    radiative: f64,
    bounds: PyReadonlyArray1<'_, f64>,
    limit: f64,
) -> PyResult<(f64, i64)> {
    kernels::plan_mixed_step(
        elastic,
        inelastic,
        radiative,
        contiguous("bounds", &bounds)?,
        limit,
    )
    .ok_or_else(invalid_table)
}

/// Map a uniform onto the hard part of the angular quantile
/// (`mixed_elastic._mixed_hard_quantile_scalar`).
///
/// Validation: mixed-elastic-split
#[pyfunction]
fn mixed_elastic_mixed_hard_quantile_scalar(
    u: f64,
    e_kev: f64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    start: i64,
    length: i64,
) -> PyResult<f64> {
    kernels::mixed_hard_quantile_scalar(
        u,
        e_kev,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("hard_fraction", &hard_fraction)?,
        index("start", start)?,
        index("length", length)?,
    )
    .ok_or_else(invalid_table)
}

/// Inverse soft transport mean free paths `(1/lam1, 1/lam2)` [1/cm] of one
/// element (`mixed_elastic._mixed_soft_rates_scalar`).
///
/// Validation: mixed-elastic-soft-moments
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_elastic_mixed_soft_rates_scalar(
    e_kev: f64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    t1_lo: PyReadonlyArray1<'_, f64>,
    t1_hi: PyReadonlyArray1<'_, f64>,
    t2_lo: PyReadonlyArray1<'_, f64>,
    t2_cross: PyReadonlyArray1<'_, f64>,
    t2_hi: PyReadonlyArray1<'_, f64>,
    start: i64,
    length: i64,
) -> PyResult<(f64, f64)> {
    kernels::mixed_soft_rates_scalar(
        e_kev,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        contiguous("t1_lo", &t1_lo)?,
        contiguous("t1_hi", &t1_hi)?,
        contiguous("t2_lo", &t2_lo)?,
        contiguous("t2_cross", &t2_cross)?,
        contiguous("t2_hi", &t2_hi)?,
        index("start", start)?,
        index("length", length)?,
    )
    .ok_or_else(invalid_table)
}

/// `(<mu>, <mu^2>)` of the soft deflection over a step (`mixed_elastic._hinge_moments`).
///
/// Validation: mixed-elastic-hinge
#[pyfunction]
fn mixed_elastic_hinge_moments(step_cm: f64, soft1_per_cm: f64, soft2_per_cm: f64) -> (f64, f64) {
    kernels::hinge_moments(step_cm, soft1_per_cm, soft2_per_cm)
}

/// Two-box artificial soft deflection (`mixed_elastic._sample_hinge_mu`).
///
/// Validation: mixed-elastic-hinge
#[pyfunction]
fn mixed_elastic_sample_hinge_mu(first: f64, second: f64, u: f64) -> f64 {
    kernels::sample_hinge_mu(first, second, u)
}

/// Soft inverse transport paths of a layer [1/cm] (`mixed_elastic._layer_soft_rates`).
/// Returns `(soft_1, soft_2)`.
///
/// Validation: mixed-elastic-soft-moments
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_elastic_layer_soft_rates(
    e_kev: f64,
    l: i64,
    n_el: i64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    start: PyReadonlyArray2<'_, i64>,
    length: PyReadonlyArray2<'_, i64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    t1_lo: PyReadonlyArray1<'_, f64>,
    t1_hi: PyReadonlyArray1<'_, f64>,
    t2_lo: PyReadonlyArray1<'_, f64>,
    t2_cross: PyReadonlyArray1<'_, f64>,
    t2_hi: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let (start, length, l, n_el) = layer(&start, &length, l, n_el)?;
    let tables = tables(&hard_fraction, &t1_lo, &t1_hi, &t2_lo, &t2_cross, &t2_hi)?;
    kernels::layer_soft_rates(
        e_kev,
        l,
        n_el,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        start,
        length,
        tables,
    )
    .ok_or_else(invalid_table)
}

/// Direction after the hinge (`mixed_elastic._hinge_direction`). Returns `(x, y, z)`.
///
/// Validation: mixed-elastic-hinge
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn mixed_elastic_hinge_direction(
    dx: f64,
    dy: f64,
    dz: f64,
    step_ang: f64,
    e_kev: f64,
    l: i64,
    n_el: i64,
    log_e_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    start: PyReadonlyArray2<'_, i64>,
    length: PyReadonlyArray2<'_, i64>,
    hard_fraction: PyReadonlyArray1<'_, f64>,
    t1_lo: PyReadonlyArray1<'_, f64>,
    t1_hi: PyReadonlyArray1<'_, f64>,
    t2_lo: PyReadonlyArray1<'_, f64>,
    t2_cross: PyReadonlyArray1<'_, f64>,
    t2_hi: PyReadonlyArray1<'_, f64>,
    key: u64,
    draw: u64,
) -> PyResult<(f64, f64, f64)> {
    let (start, length, l, n_el) = layer(&start, &length, l, n_el)?;
    let tables = tables(&hard_fraction, &t1_lo, &t1_hi, &t2_lo, &t2_cross, &t2_hi)?;
    kernels::hinge_direction(
        dx,
        dy,
        dz,
        step_ang,
        e_kev,
        l,
        n_el,
        contiguous("log_e_flat", &log_e_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        start,
        length,
        tables,
        key,
        draw,
    )
    .ok_or_else(invalid_table)
}

/// Register the native twins of the Numba kernels in `mixed_elastic`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mixed_elastic_mixed_hard_rate_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_hard_rate_bound_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_layer_hard_rate_bound, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_grid_rate_bound, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_mixed_hard_element, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_plan_mixed_step, m)?)?;
    m.add_function(wrap_pyfunction!(
        mixed_elastic_mixed_hard_quantile_scalar,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_mixed_soft_rates_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_hinge_moments, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_sample_hinge_mu, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_layer_soft_rates, m)?)?;
    m.add_function(wrap_pyfunction!(mixed_elastic_hinge_direction, m)?)?;
    Ok(())
}
