//! Scalar bindings adapted from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-py/src/photon.rs).

use ferrite_transport::compton_profiles::{self, ProfileError};
use pyo3::{
    exceptions::{PyValueError, PyZeroDivisionError},
    prelude::*,
};

fn profile_error(error: ProfileError) -> PyErr {
    match error {
        ProfileError::ZeroDivision => PyZeroDivisionError::new_err("float division by zero"),
        ProfileError::MathDomain => PyValueError::new_err("math domain error"),
    }
}

#[pyfunction]
fn photon_profile_cdf(j0: f64, momentum: f64) -> f64 {
    compton_profiles::profile_cdf(j0, momentum)
}

#[pyfunction]
fn photon_profile_inverse(j0: f64, level: f64) -> PyResult<f64> {
    compton_profiles::profile_inverse(j0, level).map_err(profile_error)
}

#[pyfunction]
fn photon_projected_momentum(tau: f64, tau_c: f64, delta: f64) -> PyResult<f64> {
    compton_profiles::projected_momentum(tau, tau_c, delta).map_err(profile_error)
}

#[pyfunction]
fn photon_doppler_ratio(momentum: f64, tau_c: f64, delta: f64, tau_max: f64) -> PyResult<f64> {
    compton_profiles::doppler_ratio(momentum, tau_c, delta, tau_max).map_err(profile_error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(photon_profile_cdf, module)?)?;
    module.add_function(wrap_pyfunction!(photon_profile_inverse, module)?)?;
    module.add_function(wrap_pyfunction!(photon_projected_momentum, module)?)?;
    module.add_function(wrap_pyfunction!(photon_doppler_ratio, module)?)
}
