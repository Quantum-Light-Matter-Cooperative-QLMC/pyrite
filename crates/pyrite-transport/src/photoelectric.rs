//! EPDL photoelectric event sampling from `montecarlo/transport/photoelectric.py`.
//! Python supplies its subshell lookup, rates and EADL material data.
//! The shared incident-ray and rotation helpers reproduce NumPy's fused
//! OpenBLAS norms as verified on macOS arm64 only.

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::photon_sampling::{
    M_E_EV, MAX_REJECTIONS, PhotonError, UniformDraws, cumulative_weights, incident_ray, np_clip,
    pow2, scatter_direction, select_interval,
};
use crate::relaxation::{self, Cascade, RelaxationError, Shell};

/// Exceptions from the two numerical functions in `photoelectric.py`.
#[derive(Debug)]
pub enum PhotoelectricError {
    /// Shared sampling and EADL cascade errors.
    Sampling(RelaxationError),
    /// `OverflowError` from the Python float power in `_sauter_delta`.
    SauterPowerOverflow,
}

impl From<PhotonError> for PhotoelectricError {
    fn from(error: PhotonError) -> Self {
        Self::Sampling(error.into())
    }
}

impl From<RelaxationError> for PhotoelectricError {
    fn from(error: RelaxationError) -> Self {
        Self::Sampling(error)
    }
}

fn sauter_delta_draws(
    kinetic_ev: f64,
    draws: &mut UniformDraws<'_>,
) -> Result<f64, PhotoelectricError> {
    if kinetic_ev == 0.0 {
        return Ok(0.0);
    }
    let reduced = kinetic_ev / M_E_EV;
    let gamma = 1.0 + reduced;
    let beta = (reduced * (reduced + 2.0)).sqrt() / gamma;
    // gamma is a Python float here, so its square is libm pow. Starting at
    // beta the expression uses NumPy scalars with IEEE division.
    let gamma_squared = pow2(gamma);
    if gamma.is_finite() && gamma_squared.is_infinite() {
        return Err(PhotoelectricError::SauterPowerOverflow);
    }
    let a = 1.0 / (beta * gamma_squared * (1.0 + beta));
    let c = beta * gamma * reduced * (reduced - 1.0) / 2.0;
    let maximum = 2.0 / (a + 2.0);
    for _ in 0..MAX_REJECTIONS {
        let w = maximum * draws.next_draw()?.sqrt();
        let delta = np_clip(a * w / (1.0 - w), 0.0, 2.0);
        let acceptance = (2.0 - delta) * (1.0 - w / (1.0 + c * a)) / 2.0;
        if draws.next_draw()? < acceptance {
            return Ok(delta);
        }
    }
    Err(PhotonError::Runtime("photoelectron angular rejection budget exhausted").into())
}

/// `photoelectric._sauter_delta`: one minus the Sauter–Gavrila photoelectron's
/// polar cosine, and the number of uniforms consumed.
///
/// Validation: photon-photoelectric-sampling
pub fn sauter_delta(kinetic_ev: f64, uniforms: &[f64]) -> Result<(f64, usize), PhotoelectricError> {
    let mut draws = UniformDraws::new(uniforms);
    let delta = sauter_delta_draws(kinetic_ev, &mut draws)?;
    Ok((delta, draws.count))
}

/// Table inputs of `photoelectric.sample_photoelectric`, after resolving
/// the element with `_atomic_number` and loading the EPDL and EADL data.
pub struct PhotoelectricTables<'a> {
    /// Atomic number of the requested element.
    pub atomic_number: i64,
    /// Atomic number in the EADL relaxation record.
    pub relaxation_atomic_number: i64,
    /// Cascade-ordered EADL shells.
    pub shells: &'a [Shell],
    /// Ordered subshell designators and their EPDL rates at this energy.
    pub rates: &'a [(i64, f64)],
    /// EPDL subshell designators and their binding energies.
    pub epdl_bindings: &'a [(i64, f64)],
}

/// `photoelectric.PhotoelectricProducts` fields.
pub struct PhotoelectricProducts {
    /// Primary `subshell_designator`.
    pub designator: i64,
    /// `electron_energy_eV`.
    pub energy_ev: f64,
    /// `electron_direction` in the sample frame.
    pub direction: [f64; 3],
    /// Sampled `relaxation` cascade.
    pub cascade: Cascade,
    /// `draws_used` across all sampling steps.
    pub draws_used: usize,
}

/// `photoelectric.sample_photoelectric`: EPDL subshell choice, Sauter electron
/// and EADL cascade, in that uniform draw order.
///
/// Validation: photon-photoelectric-sampling
pub fn sample_photoelectric(
    tables: &PhotoelectricTables<'_>,
    energy_ev: f64,
    direction: &[f64],
    cutoff_ev: f64,
    uniforms: &[f64],
) -> Result<PhotoelectricProducts, PhotoelectricError> {
    let ray = incident_ray(energy_ev, direction)?;
    if tables.atomic_number != tables.relaxation_atomic_number {
        return Err(PhotonError::Value(
            "photoelectric element does not match the EADL relaxation data",
        )
        .into());
    }
    relaxation::validate_cutoff(cutoff_ev)?;
    let binding: HashMap<_, _> = tables
        .shells
        .iter()
        .map(|s| (s.designator, s.binding_ev))
        .collect();
    if tables.rates.iter().any(|(d, _)| !binding.contains_key(d)) {
        return Err(
            PhotonError::Value("EPDL subshell is absent from the EADL relaxation data").into(),
        );
    }
    for &(designator, expected) in tables.epdl_bindings {
        let &actual = binding
            .get(&designator)
            .ok_or(RelaxationError::MissingBinding(designator))?;
        if actual != expected {
            return Err(PhotonError::Value("EPDL and EADL binding energies must match").into());
        }
    }
    let rates: Vec<_> = tables
        .rates
        .iter()
        .map(
            |(d, rate)| {
                if energy_ev >= binding[d] { *rate } else { 0.0 }
            },
        )
        .collect();
    let cumulative = cumulative_weights(&rates)?;
    let mut draws = UniformDraws::new(uniforms);
    let idx = select_interval(&cumulative, draws.next_draw()?)?;
    let primary = tables
        .rates
        .get(idx)
        .ok_or(PhotonError::Index("subshell index is out of bounds"))?
        .0;
    let kinetic = energy_ev - binding[&primary];
    let direction = if kinetic > 0.0 {
        let delta = sauter_delta_draws(kinetic, &mut draws)?;
        let (electron, _) = scatter_direction(ray, delta, 2.0 * PI * draws.next_draw()?);
        electron
    } else {
        ray
    };
    let cascade = relaxation::cascade_with_draws(tables.shells, primary, cutoff_ev, &mut draws)?;
    Ok(PhotoelectricProducts {
        designator: primary,
        energy_ev: kinetic,
        direction,
        cascade,
        draws_used: draws.count,
    })
}
