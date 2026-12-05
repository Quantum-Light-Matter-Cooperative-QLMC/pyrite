//! Bindings of `montecarlo/transport/kinematics.py`: relativistic kinematics (the RNG lives in `rng.rs`).

use pyo3::prelude::*;

use pyrite_transport::kinematics;

/// Relativistic speed `beta` at kinetic energy `E_i` [keV] (`kinematics.beta_from_keV_scalar`).
#[pyfunction]
fn kinematics_beta_from_kev_scalar(e_i: f64) -> f64 {
    kinematics::beta_from_keV_scalar(e_i)
}

/// Register the native twins of the Numba kernels in `kinematics`.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(kinematics_beta_from_kev_scalar, m)?)?;
    Ok(())
}
