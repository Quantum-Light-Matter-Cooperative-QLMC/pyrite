//! Elastic scattering bindings (`montecarlo/transport/scattering.py`).

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray1, PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::scattering::{self, ElsepaAngles};

use crate::common::{check_lengths, contiguous, flat, owned};

fn invalid_table() -> PyErr {
    PyValueError::new_err("invalid scattering table dimensions, range, or guide window")
}

fn matrix_row<'a, T: numpy::Element>(
    name: &str,
    array: &'a PyReadonlyArray2<'a, T>,
    row: usize,
) -> PyResult<&'a [T]> {
    let rows = array.shape()[0];
    let width = array.shape()[1];
    if row >= rows {
        return Err(invalid_table());
    }
    let start = row * width;
    Ok(&flat(name, array)?[start..start + width])
}

/// Browning total elastic cross sections (`scattering._sigma_browning_cm2`).
#[pyfunction]
fn scattering_sigma_browning_cm2<'py>(
    py: Python<'py>,
    z: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energy = owned("energy_kev", &energy_kev)?;
    Ok(py
        .detach(|| scattering::sigma_browning_cm2(z, &energy))
        .into_pyarray(py))
}

/// Joy/Bishop screening parameters (`scattering._alpha_sr_joy_numba`).
#[pyfunction]
fn scattering_alpha_sr_joy_numba<'py>(
    py: Python<'py>,
    z: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energy = owned("energy_kev", &energy_kev)?;
    Ok(py
        .detach(|| scattering::alpha_sr_joy_numba(z, &energy))
        .into_pyarray(py))
}

/// Browning total elastic cross section (`scattering._sigma_browning_cm2_scalar`).
#[pyfunction]
fn scattering_sigma_browning_cm2_scalar(
    numerator: f64,
    denom1: f64,
    denom2: f64,
    energy_kev: f64,
) -> f64 {
    scattering::sigma_browning_cm2_scalar(numerator, denom1, denom2, energy_kev)
}

/// Joy/Bishop screening parameter (`scattering._alpha_sr_joy_scalar`).
#[pyfunction]
fn scattering_alpha_sr_joy_scalar(numerator: f64, energy_kev: f64) -> f64 {
    scattering::alpha_sr_joy_scalar(numerator, energy_kev)
}

/// Browning elastic rate for Mott (`scattering._scatter_rates_mott_scalar`).
#[pyfunction]
fn scattering_scatter_rates_mott_scalar(
    energy_kev: f64,
    numerator: f64,
    denom1: f64,
    denom2: f64,
) -> f64 {
    scattering::scatter_rates_mott_scalar(energy_kev, numerator, denom1, denom2)
}

/// Screened Rutherford elastic rate (`scattering._scatter_rates_sr_scalar`).
#[pyfunction]
fn scattering_scatter_rates_sr_scalar(
    energy_kev: f64,
    rate_numerator: f64,
    joy_numerator: f64,
) -> f64 {
    scattering::scatter_rates_sr_scalar(energy_kev, rate_numerator, joy_numerator)
}

/// Screened Rutherford inversion (`scattering._sample_cos_theta_from_alpha`).
#[pyfunction]
fn scattering_sample_cos_theta_from_alpha(alpha: f64, uniform: f64) -> f64 {
    scattering::sample_cos_theta_from_alpha(alpha, uniform)
}

/// Joy/Bishop polar cosine (`scattering._sample_cos_theta_joy_scalar`).
#[pyfunction]
fn scattering_sample_cos_theta_joy_scalar(z: f64, energy_kev: f64, uniform: f64) -> f64 {
    scattering::sample_cos_theta_joy_scalar(z, energy_kev, uniform)
}

/// Screened Rutherford polar cosines (`scattering._sample_cos_theta_sr_numba`).
#[pyfunction]
fn scattering_sample_cos_theta_sr_numba<'py>(
    py: Python<'py>,
    z: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
    uniforms: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energy = owned("energy_kev", &energy_kev)?;
    let uniforms = owned("uniforms", &uniforms)?;
    check_lengths(&[("energy_kev", energy.len()), ("uniforms", uniforms.len())])?;
    let cosines = py
        .detach(|| scattering::sample_cos_theta_sr_numba(z, &energy, &uniforms))
        .ok_or_else(invalid_table)?;
    Ok(cosines.into_pyarray(py))
}

/// Flattened Mott table interpolation (`scattering._interp_mott_log_alpha_scalar`).
#[pyfunction]
fn scattering_interp_mott_log_alpha_scalar(
    log_energy_ev: f64,
    log_energy_flat: PyReadonlyArray1<'_, f64>,
    log_alpha_flat: PyReadonlyArray1<'_, f64>,
    start: usize,
    length: usize,
) -> PyResult<f64> {
    scattering::interp_mott_log_alpha_scalar(
        log_energy_ev,
        contiguous("log_energy_flat", &log_energy_flat)?,
        contiguous("log_alpha_flat", &log_alpha_flat)?,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Mott polar cosines (`scattering._sample_cos_theta_mott_scalar`).
/// Pass the uniform draws explicitly, in a float64 array shaped like `energy_kev`.
#[pyfunction]
fn scattering_sample_cos_theta_mott_scalar<'py>(
    py: Python<'py>,
    energy_kev: PyReadonlyArrayDyn<'py, f64>,
    uniforms: PyReadonlyArrayDyn<'py, f64>,
    log_energy: PyReadonlyArray1<'py, f64>,
    log_alpha: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = energy_kev.shape();
    if shape != uniforms.shape() {
        return Err(PyValueError::new_err(
            "uniforms must have the energy_kev shape",
        ));
    }
    let energy = owned("energy_kev", &energy_kev)?;
    let uniforms = owned("uniforms", &uniforms)?;
    let log_energy = owned("log_energy", &log_energy)?;
    let log_alpha = owned("log_alpha", &log_alpha)?;
    let cosines = py
        .detach(|| {
            scattering::sample_cos_theta_mott_scalar(&energy, &uniforms, &log_energy, &log_alpha)
        })
        .ok_or_else(invalid_table)?;
    let result = ArrayD::from_shape_vec(IxDyn(shape), cosines).map_err(|_| invalid_table())?;
    Ok(result.into_pyarray(py))
}

/// Clamped ELSEPA energy bracket (`scattering._elsepa_bracket`).
///
/// Validation: elsepa-elastic-sampling
#[pyfunction]
fn scattering_elsepa_bracket(
    log_energy: f64,
    log_energy_flat: PyReadonlyArray1<'_, f64>,
    start: usize,
    length: usize,
) -> PyResult<(usize, f64)> {
    scattering::elsepa_bracket(
        log_energy,
        contiguous("log_energy_flat", &log_energy_flat)?,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// ELSEPA macroscopic cross section (`scattering._elsepa_rate_scalar`).
///
/// Validation: elsepa-elastic-sampling
#[pyfunction]
fn scattering_elsepa_rate_scalar(
    energy_kev: f64,
    log_energy_flat: PyReadonlyArray1<'_, f64>,
    log_rate_flat: PyReadonlyArray1<'_, f64>,
    start: usize,
    length: usize,
) -> PyResult<f64> {
    scattering::elsepa_rate_scalar(
        energy_kev,
        contiguous("log_energy_flat", &log_energy_flat)?,
        contiguous("log_rate_flat", &log_rate_flat)?,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Guided ELSEPA panel search (`scattering._elsepa_panel`).
///
/// Validation: elsepa-elastic-sampling
#[pyfunction]
fn scattering_elsepa_panel(
    cdf: PyReadonlyArray2<'_, f64>,
    guide: PyReadonlyArray2<'_, i32>,
    row: usize,
    xi: f64,
) -> PyResult<usize> {
    scattering::elsepa_panel(
        matrix_row("cdf", &cdf, row)?,
        matrix_row("guide", &guide, row)?,
        xi,
    )
    .ok_or_else(invalid_table)
}

/// Invert one ELSEPA angular density row (`scattering._elsepa_invert_row`).
///
/// Validation: elsepa-elastic-sampling
#[pyfunction]
fn scattering_elsepa_invert_row(
    cdf: PyReadonlyArray2<'_, f64>,
    pdf: PyReadonlyArray2<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    guide: PyReadonlyArray2<'_, i32>,
    row: usize,
    xi: f64,
) -> PyResult<f64> {
    scattering::elsepa_invert_row(
        matrix_row("cdf", &cdf, row)?,
        matrix_row("pdf", &pdf, row)?,
        contiguous("mu", &mu)?,
        matrix_row("guide", &guide, row)?,
        xi,
    )
    .ok_or_else(invalid_table)
}

/// Interpolate ELSEPA angular quantiles (`scattering._sample_cos_theta_elsepa`).
///
/// Validation: elsepa-elastic-sampling
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn scattering_sample_cos_theta_elsepa(
    energy_kev: f64,
    xi: f64,
    log_energy_flat: PyReadonlyArray1<'_, f64>,
    cdf: PyReadonlyArray2<'_, f64>,
    pdf: PyReadonlyArray2<'_, f64>,
    mu: PyReadonlyArray1<'_, f64>,
    guide: PyReadonlyArray2<'_, i32>,
    start: usize,
    length: usize,
) -> PyResult<f64> {
    let mu = contiguous("mu", &mu)?;
    let shape = cdf.shape();
    if shape[1] != mu.len() || pdf.shape() != shape || guide.shape()[0] != shape[0] {
        return Err(invalid_table());
    }

    let angles = ElsepaAngles {
        cdf: flat("cdf", &cdf)?,
        pdf: flat("pdf", &pdf)?,
        mu,
        guide: flat("guide", &guide)?,
        guide_width: guide.shape()[1],
    };
    scattering::sample_cos_theta_elsepa(
        energy_kev,
        xi,
        contiguous("log_energy_flat", &log_energy_flat)?,
        &angles,
        start,
        length,
    )
    .ok_or_else(invalid_table)
}

/// Register the native twins of the Numba kernels in `scattering`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(scattering_sigma_browning_cm2, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_sigma_browning_cm2_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_alpha_sr_joy_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_alpha_sr_joy_numba, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_scatter_rates_mott_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_scatter_rates_sr_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_sample_cos_theta_sr_numba, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_sample_cos_theta_from_alpha, m)?)?;
    m.add_function(wrap_pyfunction!(
        scattering_interp_mott_log_alpha_scalar,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(scattering_sample_cos_theta_joy_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(
        scattering_sample_cos_theta_mott_scalar,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(scattering_elsepa_bracket, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_elsepa_rate_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_elsepa_panel, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_elsepa_invert_row, m)?)?;
    m.add_function(wrap_pyfunction!(scattering_sample_cos_theta_elsepa, m)?)?;
    Ok(())
}
