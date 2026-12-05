//! `pyrite._native`: the private extension module of the PyRITE Rust core.
//!
//! One binding module per kernel family, each registering its own functions
//! (ADR-0024). Fine-grained functions mirror one Numba kernel each, for
//! differential tests; `*_batch` and array functions are the coarse calls.
//!
//! Boundary rules: integers keep their Python meaning (a Numba `int64`
//! argument is `i64` here and reinterpreted as `u64` the way Numba does), NumPy
//! arguments must already be C-contiguous with the expected dtype, and array
//! work runs with the GIL released.

use pyo3::prelude::*;

mod annihilation;
mod common;
mod cone_split;
mod continuation;
mod cutoff_bound;
mod detectors;
mod geometry;
mod grids;
mod hard_inelastic;
mod host_geometry;
mod kinematics;
mod lut;
mod materials;
mod mixed_elastic;
mod pair_production;
mod peaks;
mod photon;
mod photon_histories;
mod quantum;
mod radiative;
mod reference;
mod rng;
mod scattering;
mod special;
mod spectrum;
mod spectrum_brem;
mod spectrum_host;
mod stopping;
mod straggling;
mod transport_core;

/// Private extension module of the PyRITE Rust core (ADR-0024).
#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    common::register(m)?;
    rng::register(m)?;
    stopping::register(m)?;
    straggling::register(m)?;
    kinematics::register(m)?;
    materials::register(m)?;
    geometry::register(m)?;
    grids::register(m)?;
    hard_inelastic::register(m)?;
    lut::register(m)?;
    continuation::register(m)?;
    host_geometry::register(m)?;
    mixed_elastic::register(m)?;
    photon::register(m)?;
    photon_histories::register(m)?;
    quantum::register(m)?;
    pair_production::register(m)?;
    peaks::register(m)?;
    annihilation::register(m)?;
    cutoff_bound::register(m)?;
    detectors::register(m)?;
    scattering::register(m)?;
    cone_split::register(m)?;
    radiative::register(m)?;
    reference::register(m)?;
    spectrum::register(m)?;
    spectrum_brem::register(m)?;
    spectrum_host::register(m)?;
    special::register(m)?;
    transport_core::register(m)?;
    Ok(())
}
