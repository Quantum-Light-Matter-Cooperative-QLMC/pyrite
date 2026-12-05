//! Hard-inelastic (shell soft/hard) kernel bindings
//! (`montecarlo/transport/hard_inelastic.py`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::hard_inelastic as kernels;

use crate::common::{contiguous, flat, owned};

fn invalid_table() -> PyErr {
    PyValueError::new_err("invalid hard-inelastic table dimensions, range, or index")
}

/// A non-negative Python int as `usize`, or a `ValueError`.
fn index(name: &str, value: i64) -> PyResult<usize> {
    usize::try_from(value)
        .map_err(|_| PyValueError::new_err(format!("{name} must be non-negative")))
}

/// Per-electron hard-event stream key (`hard_inelastic._hard_stream_key_scalar`).
#[pyfunction]
const fn hard_inelastic_hard_stream_key_scalar(stream_key: u64) -> u64 {
    kernels::hard_stream_key_scalar(stream_key)
}

/// Host twin of the hard stream keys over `[start, start + n)`
/// (`hard_inelastic.hard_stream_keys`).
#[pyfunction]
#[pyo3(signature = (seed, n, *, start = 0))]
fn hard_inelastic_hard_stream_keys<'py>(
    py: Python<'py>,
    seed: u64,
    n: u64,
    start: u64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let keys = py
        .detach(|| kernels::hard_stream_keys(seed, n, start))
        .ok_or_else(|| PyValueError::new_err("start + n exceeds uint64"))?;
    Ok(keys.into_pyarray(py))
}

/// Host twin of the hard stream keys over explicit stream keys
/// (`hard_inelastic.hard_keys_from_stream_keys`).
#[pyfunction]
fn hard_inelastic_hard_keys_from_stream_keys<'py>(
    py: Python<'py>,
    keys: PyReadonlyArray1<'py, u64>,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    let keys = owned("keys", &keys)?;
    Ok(py
        .detach(|| kernels::hard_keys_from_stream_keys(&keys))
        .into_pyarray(py))
}

/// Lower node and fraction of `log_e` on a sorted grid (`hard_inelastic._log_grid_frac`).
/// Returns `(lo, frac)`.
#[pyfunction]
fn hard_inelastic_log_grid_frac(
    log_grid: PyReadonlyArray1<'_, f64>,
    n: i64,
    log_e: f64,
) -> PyResult<(usize, f64)> {
    kernels::log_grid_frac(contiguous("log_grid", &log_grid)?, index("n", n)?, log_e)
        .ok_or_else(invalid_table)
}

/// Unnormalized triangle CDF (`hard_inelastic._triangle_cdf`).
#[pyfunction]
fn hard_inelastic_triangle_cdf(peak_end: f64, lower: f64, w: f64) -> f64 {
    kernels::triangle_cdf(peak_end, lower, w)
}

/// Moller ``J_0^(-)`` antiderivative (`hard_inelastic._moller_j0`).
#[pyfunction]
fn hard_inelastic_moller_j0(energy_ev: f64, prime_ev: f64, w: f64) -> f64 {
    kernels::moller_j0(energy_ev, prime_ev, w)
}

/// Bhabha ``J_0^(+)`` antiderivative (`hard_inelastic._bhabha_j0`).
///
/// Validation: bhabha-close
#[pyfunction]
fn hard_inelastic_bhabha_j0(energy_ev: f64, w: f64) -> f64 {
    kernels::bhabha_j0(energy_ev, w)
}

/// ``(branch in 0..2, positron)`` of a branch code (`hard_inelastic._split_branch`).
///
/// Validation: bhabha-close
#[pyfunction]
fn hard_inelastic_split_branch(branch: i64) -> (i64, bool) {
    kernels::split_branch(branch)
}

/// ``(lower, upper, peak_end)`` of a channel's hard loss interval
/// (`hard_inelastic._hard_loss_bounds`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
#[pyfunction]
fn hard_inelastic_hard_loss_bounds(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
) -> (f64, f64, f64) {
    kernels::hard_loss_bounds(energy_ev, ionization_ev, resonance_ev, branch, cutoff_ev)
}

/// ``(J(w), J'(w))`` of a hard loss law (`hard_inelastic._hard_cdf_density`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
#[pyfunction]
fn hard_inelastic_hard_cdf_density(
    kind: i64,
    energy_ev: f64,
    prime_ev: f64,
    peak_end: f64,
    lower: f64,
    w: f64,
) -> (f64, f64) {
    kernels::hard_cdf_density(kind, energy_ev, prime_ev, peak_end, lower, w)
}

/// Safeguarded Newton inversion of a channel's hard loss CDF
/// (`hard_inelastic._sample_hard_transfer_eV`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
///
/// Validation: shell-soft-hard-transport
#[pyfunction]
fn hard_inelastic_sample_hard_transfer_ev(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
    u: f64,
) -> f64 {
    kernels::sample_hard_transfer_ev(energy_ev, ionization_ev, resonance_ev, branch, cutoff_ev, u)
}

/// Bisection inversion of a channel's hard loss CDF
/// (`hard_inelastic._sample_hard_transfer_eV_bisection`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
///
/// Validation: shell-soft-hard-transport
#[pyfunction]
fn hard_inelastic_sample_hard_transfer_ev_bisection(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
    u: f64,
) -> f64 {
    kernels::sample_hard_transfer_ev_bisection(
        energy_ev,
        ionization_ev,
        resonance_ev,
        branch,
        cutoff_ev,
        u,
    )
}

/// Scalar `q_min` [eV²] of a transfer (`hard_inelastic._qmin_ev_scalar`).
#[pyfunction]
fn hard_inelastic_qmin_ev_scalar(energy_ev: f64, transfer_ev: f64) -> f64 {
    kernels::qmin_ev_scalar(energy_ev, transfer_ev)
}

/// Primary polar cosine after a hard collision (`hard_inelastic._hard_primary_cosine`).
///
/// Validation: penelope-shell-hard-recoil
///
/// Validation: shell-soft-hard-transport
#[pyfunction]
fn hard_inelastic_hard_primary_cosine(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u: f64,
) -> f64 {
    kernels::hard_primary_cosine(
        energy_ev,
        ionization_ev,
        resonance_ev,
        branch,
        transfer_ev,
        u,
    )
}

/// Secondary polar cosine of a hard collision (`hard_inelastic._hard_secondary_cosine`).
///
/// Validation: penelope-shell-secondary-direction, shell-secondary-transport
#[pyfunction]
fn hard_inelastic_hard_secondary_cosine(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u: f64,
) -> f64 {
    kernels::hard_secondary_cosine(
        energy_ev,
        ionization_ev,
        resonance_ev,
        branch,
        transfer_ev,
        u,
    )
}

/// Laboratory direction of a hard collision's secondary
/// (`hard_inelastic._hard_secondary_direction`). Returns `(x, y, z)`.
///
/// Validation: penelope-shell-secondary-direction, shell-secondary-transport
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn hard_inelastic_hard_secondary_direction(
    dx: f64,
    dy: f64,
    dz: f64,
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u_q: f64,
    u_phi: f64,
) -> (f64, f64, f64) {
    kernels::hard_secondary_direction(
        dx,
        dy,
        dz,
        energy_ev,
        ionization_ev,
        resonance_ev,
        branch,
        transfer_ev,
        u_q,
        u_phi,
    )
}

/// Soft energy loss and advanced counter (`hard_inelastic._soft_loss_sample_keV`).
/// Returns `(loss, counter)`.
///
/// Validation: shell-soft-hard-transport
#[pyfunction]
fn hard_inelastic_soft_loss_sample_kev(
    mean: f64,
    variance: f64,
    key: u64,
    counter: u64,
) -> (f64, u64) {
    kernels::soft_loss_sample_kev(mean, variance, key, counter)
}

/// One hard collision of a layer's channels (`hard_inelastic._sample_hard_collision`).
/// Returns `(W_keV, code, cos, phi, sec_x, sec_y, sec_z, absorbed)`.
///
/// Validation: shell-soft-hard-transport
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn hard_inelastic_sample_hard_collision(
    target: f64,
    e_ev: f64,
    e_end_kev: f64,
    e_cut_kev: f64,
    u_w: f64,
    u_q: f64,
    u_phi: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    channel_rate: PyReadonlyArray2<'_, f64>,
    n_channels: i64,
    lo: i64,
    f: f64,
    channel_u: PyReadonlyArray1<'_, f64>,
    channel_w: PyReadonlyArray1<'_, f64>,
    channel_branch: PyReadonlyArray1<'_, i64>,
    channel_code: PyReadonlyArray1<'_, i64>,
    cutoff_ev: f64,
    secondaries: bool,
) -> PyResult<(f64, i64, f64, f64, f64, f64, f64, bool)> {
    let rate = flat("channel_rate", &channel_rate)?;
    let rate_width = channel_rate.shape()[1];
    let rows = channel_rate.shape()[0];
    let n_channels = index("n_channels", n_channels)?;
    if n_channels > rows {
        return Err(invalid_table());
    }
    kernels::sample_hard_collision(
        target,
        e_ev,
        e_end_kev,
        e_cut_kev,
        u_w,
        u_q,
        u_phi,
        dx,
        dy,
        dz,
        rate,
        rate_width,
        n_channels,
        index("lo", lo)?,
        f,
        contiguous("channel_u", &channel_u)?,
        contiguous("channel_w", &channel_w)?,
        contiguous("channel_branch", &channel_branch)?,
        contiguous("channel_code", &channel_code)?,
        cutoff_ev,
        secondaries,
    )
    .ok_or_else(invalid_table)
}

/// Register the native twins of the Numba kernels in `hard_inelastic`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_stream_key_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(
        hard_inelastic_hard_keys_from_stream_keys,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_log_grid_frac, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_triangle_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_moller_j0, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_bhabha_j0, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_split_branch, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_loss_bounds, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_cdf_density, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_sample_hard_transfer_ev, m)?)?;
    m.add_function(wrap_pyfunction!(
        hard_inelastic_sample_hard_transfer_ev_bisection,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_qmin_ev_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_primary_cosine, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_hard_secondary_cosine, m)?)?;
    m.add_function(wrap_pyfunction!(
        hard_inelastic_hard_secondary_direction,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_soft_loss_sample_kev, m)?)?;
    m.add_function(wrap_pyfunction!(hard_inelastic_sample_hard_collision, m)?)?;
    Ok(())
}
