//! CPU unpolarized Compton/Rayleigh final states
//! (`montecarlo/transport/photon_scattering.py`, with the numerical helpers
//! of `compton_profiles.py`). The material tables stay Python-built and are
//! passed in as arrays.
//!
//! Every expression keeps the Python operation order and grouping; see
//! [`crate::photon_sampling`] for the verified NumPy/BLAS parity notes
//! (`np.linalg.norm`, `np.cross`, `np.interp`, scalar `x ** 2`).

use std::f64::consts::PI;

use crate::photon_sampling::{
    ALPHA_FS, HC_EV_ANG, M_E_EV, MAX_REJECTIONS, PhotonError, UniformDraws, blas_norm3,
    clipped_factor_table, cumulative_weights, incident_ray, np_clip, np_interp, np_max, np_maximum,
    pow2, py_div, scatter_direction, select_interval,
};
use crate::radiative::{py_max, py_min};

/// PENELOPE analytical-profile constant `_D1 = sqrt(0.5)`.
pub const D1: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// PENELOPE analytical-profile constant `_D2 = sqrt(2)`.
pub const D2: f64 = std::f64::consts::SQRT_2;

/// The `PhotonScatter` fields of one sampled event
/// (`photon_scattering.PhotonScatter`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhotonScatter {
    /// `photon_energy_eV`.
    pub photon_energy_ev: f64,
    /// `photon_direction`.
    pub photon_direction: [f64; 3],
    /// `electron_energy_eV`.
    pub electron_energy_ev: f64,
    /// `electron_direction` (`None` for Rayleigh).
    pub electron_direction: Option<[f64; 3]>,
    /// `one_minus_cosine`.
    pub one_minus_cosine: f64,
    /// `draws_used`, including rejected proposals.
    pub draws_used: usize,
    /// `binding_energy_eV` (0.0 for Rayleigh).
    pub binding_energy_ev: f64,
    /// `subshell_designator` (0 for Rayleigh).
    pub subshell_designator: i64,
}

/// The `ComptonShells` arrays (`compton_profiles.ComptonShells`) of one
/// element, passed in from Python.
pub struct ComptonShells<'a> {
    /// EADL subshell designators.
    pub designators: &'a [i64],
    /// EADL occupation numbers.
    pub electrons: &'a [f64],
    /// EADL binding energies [eV].
    pub binding_energy_ev: &'a [f64],
    /// One-electron `J_i(0)` [1/(atomic unit of momentum)].
    pub profile_j0_au: &'a [f64],
}

/// The per-shell support of one angle (`photon_scattering._shell_support`):
/// the `p_i,max` limits and their cumulative proposal weights.
pub struct ShellSupport<'a> {
    /// Per-shell `p_i,max` [a.u.].
    pub limits: &'a [f64],
    /// Cumulative proposal weights.
    pub cumulative: &'a [f64],
}

/// `photon_scattering.sample_rayleigh` with the coherent form-factor table
/// passed in as `(x, F)`. Samples `p(mu)` proportional to `(1+mu^2) F(x,Z)^2`.
///
/// # Errors
/// Returns the `ValueError`/`IndexError` of the shared validators, the
/// `ValueError` of invalid uniforms, or the `RuntimeError` of an exhausted
/// rejection budget.
///
/// Validation: photon-rayleigh-scattering
pub fn sample_rayleigh(
    form_x: &[f64],
    form_values: &[f64],
    energy_ev: f64,
    direction: &[f64],
    uniforms: &[f64],
) -> Result<PhotonScatter, PhotonError> {
    let ray = incident_ray(energy_ev, direction)?;
    let mut draws = UniformDraws::new(uniforms);
    let limit = energy_ev / HC_EV_ANG;
    let (grid, factor) = clipped_factor_table(form_x, form_values, limit)?;
    let intervals = grid.len() - 1;
    let mut square_width = Vec::with_capacity(intervals);
    let mut ceiling = Vec::with_capacity(intervals);
    for index in 0..intervals {
        let low = grid[index];
        let high = grid[index + 1];
        square_width.push((high - low) * (high + low));
        // np.maximum(factor[:-1], factor[1:]) ** 2 is an array power: a * a.
        let envelope = np_maximum(factor[index], factor[index + 1]);
        ceiling.push(envelope * envelope);
    }
    let mut weights = Vec::with_capacity(intervals);
    for index in 0..intervals {
        weights.push(square_width[index] * ceiling[index]);
    }
    let cumulative = cumulative_weights(&weights)?;
    for _ in 0..MAX_REJECTIONS {
        let slot = select_interval(&cumulative, draws.next_draw()?)?;
        let low = grid[slot];
        // low[slot] ** 2 is a scalar power: libm pow.
        let x = (pow2(low) + draws.next_draw()? * square_width[slot]).sqrt();
        let delta = np_clip(2.0 * pow2(x / limit), 0.0, 2.0);
        let form = np_interp(x, &grid, &factor);
        let acceptance = (pow2(form) / ceiling[slot]) * (1.0 + pow2(1.0 - delta)) / 2.0;
        if draws.next_draw()? < acceptance {
            let azimuth = 2.0 * PI * draws.next_draw()?;
            let (outgoing, _) = scatter_direction(ray, delta, azimuth);
            return Ok(PhotonScatter {
                photon_energy_ev: energy_ev,
                photon_direction: outgoing,
                electron_energy_ev: 0.0,
                electron_direction: None,
                one_minus_cosine: delta,
                draws_used: draws.count,
                binding_energy_ev: 0.0,
                subshell_designator: 0,
            });
        }
    }
    Err(PhotonError::Runtime("Rayleigh rejection budget exhausted"))
}

/// `photon_scattering._compton_proposal` from a draw cursor: the
/// Butcher–Messel energy-ratio mixture, returning `epsilon` and
/// `1 - cos(theta)`.
///
/// Validation: photon-compton-scattering
pub fn compton_proposal_draws(
    alpha: f64,
    draws: &mut UniformDraws<'_>,
) -> Result<(f64, f64), PhotonError> {
    let logarithm = (2.0 * alpha).ln_1p();
    let epsilon0 = py_div(1.0, 1.0 + 2.0 * alpha)?;
    let width = -(-2.0 * logarithm).exp_m1();
    let branch = draws.next_draw()?;
    let u = draws.next_draw()?;
    let (epsilon, delta) = if branch < py_div(logarithm, logarithm + width / 2.0)? {
        let exponent = logarithm * u;
        let epsilon = (-exponent).exp();
        let delta = py_div(exponent.exp_m1(), alpha)?;
        (epsilon, delta)
    } else {
        let epsilon = (pow2(epsilon0) + width * u).sqrt();
        let delta = py_div(width * (1.0 - u), (1.0 + epsilon) * epsilon * alpha)?;
        (epsilon, delta)
    };
    Ok((epsilon, np_clip(delta, 0.0, 2.0)))
}

/// `photon_scattering._compton_proposal` over an explicit uniform slice:
/// returns `epsilon`, `1 - cos(theta)` and the number of draws consumed.
///
/// # Errors
/// Returns the `ValueError` of exhausted or invalid uniforms.
///
/// Validation: photon-compton-scattering
pub fn compton_proposal(alpha: f64, uniforms: &[f64]) -> Result<(f64, f64, usize), PhotonError> {
    let mut draws = UniformDraws::new(uniforms);
    let (epsilon, delta) = compton_proposal_draws(alpha, &mut draws)?;
    Ok((epsilon, delta, draws.count))
}

/// `photon_scattering._profile_cdf`: cumulative analytical one-electron
/// Compton profile `n_i(p_z)`, `p_z` [a.u.].
///
/// Validation: photon-compton-scattering
pub fn profile_cdf(j0: f64, momentum: f64) -> f64 {
    if momentum < 0.0 {
        let a = D1 - D2 * j0 * momentum;
        return 0.5 * (0.5 - a * a).exp();
    }
    let a = D1 + D2 * j0 * momentum;
    1.0 - 0.5 * (0.5 - a * a).exp()
}

/// `photon_scattering._profile_inverse`: inverse of [`profile_cdf`] [a.u.].
///
/// # Errors
/// Returns the `ZeroDivisionError` of a zero `j0`.
///
/// Validation: photon-compton-scattering
pub fn profile_inverse(j0: f64, level: f64) -> Result<f64, PhotonError> {
    if level < 0.5 {
        if level <= 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        return py_div(D1 - (0.5 - (2.0 * level).ln()).sqrt(), D2 * j0);
    }
    let tail = 1.0 - level;
    if tail <= 0.0 {
        return Ok(f64::INFINITY);
    }
    py_div((0.5 - (2.0 * tail).ln()).sqrt() - D1, D2 * j0)
}

/// `photon_scattering._projected_momentum`: `p_z/(m_e c)` of the struck
/// electron for `E'/E = tau` at `1 - cos(theta) = delta`.
///
/// # Errors
/// Returns the `ZeroDivisionError` of a zero denominator.
///
/// Validation: photon-compton-scattering
pub fn projected_momentum(tau: f64, tau_c: f64, delta: f64) -> Result<f64, PhotonError> {
    let rest = 1.0 - tau;
    py_div(
        tau - tau_c,
        tau_c * (rest * rest + 2.0 * tau * delta).sqrt(),
    )
}

/// `photon_scattering._doppler_ratio`: solve `p_z(tau) = momentum` [m_e c]
/// for `tau = E'/E` in `[0, tau_max]`.
///
/// # Errors
/// Returns the `ZeroDivisionError` of [`projected_momentum`].
///
/// Validation: photon-compton-scattering
pub fn doppler_ratio(
    momentum: f64,
    tau_c: f64,
    delta: f64,
    tau_max: f64,
) -> Result<f64, PhotonError> {
    let t = momentum * momentum;
    let a = 1.0 - t * tau_c * tau_c;
    let b = tau_c * (1.0 - t * tau_c * (1.0 - delta));
    let c = tau_c * tau_c * (1.0 - t);
    let q = b + py_max(b * b - a * c, 0.0).sqrt().copysign(b);
    // Initial best is reached only if both roots are non-finite (q = A = 0),
    // which the sampled path cannot produce.
    let mut best = py_min(tau_c, tau_max);
    let mut miss = f64::INFINITY;
    let roots = [
        if q != 0.0 { c / q } else { f64::NAN },
        if a != 0.0 { q / a } else { f64::NAN },
    ];
    for mut root in roots {
        if root.is_finite() {
            root = py_min(py_max(root, 0.0), tau_max);
            let error = (projected_momentum(root, tau_c, delta)? - momentum).abs();
            if error < miss {
                best = root;
                miss = error;
            }
        }
    }
    Ok(best)
}

/// The per-shell support table of one angle: the `p_i,max` limits and their
/// cumulative proposal weights (`photon_scattering._shell_support`).
pub type SupportTable = (Vec<f64>, Vec<f64>);

/// `photon_scattering._shell_support`: per-shell `p_i,max` [a.u.] and
/// cumulative proposal weights, or `None` when no final state exists.
///
/// # Errors
/// Returns the `IndexError` of an empty shell table (`cumulative[-1]`).
///
/// Validation: photon-compton-scattering
pub fn shell_support(
    energy_ev: f64,
    alpha: f64,
    delta: f64,
    shells: &ComptonShells<'_>,
) -> Result<Option<SupportTable>, PhotonError> {
    let tau_c = py_div(1.0, 1.0 + alpha * delta)?;
    let lowest = -1.0 / ALPHA_FS;
    let count = shells.electrons.len();
    let mut limits = Vec::with_capacity(count);
    let mut weights = Vec::with_capacity(count);
    for index in 0..count {
        let electrons = shells.electrons[index];
        let binding = shells.binding_energy_ev[index];
        let j0 = shells.profile_j0_au[index];
        let fraction = py_div(binding, energy_ev)?;
        let scale = tau_c * (fraction * fraction + 2.0 * (1.0 - fraction) * delta).sqrt();
        let highest = if scale > 0.0 {
            (alpha * delta * tau_c - fraction) / scale / ALPHA_FS
        } else {
            lowest
        };
        limits.push(highest);
        let weight = if fraction < 1.0 && highest > lowest {
            electrons * (profile_cdf(j0, highest) - profile_cdf(j0, lowest))
        } else {
            0.0
        };
        weights.push(weight);
    }
    if weights.is_empty() {
        return Err(PhotonError::Index(
            "index -1 is out of bounds for axis 0 with size 0",
        ));
    }
    let mut cumulative = Vec::with_capacity(weights.len());
    let mut accumulator = weights[0];
    cumulative.push(accumulator);
    for &weight in &weights[1..] {
        accumulator += weight;
        cumulative.push(accumulator);
    }
    if cumulative[cumulative.len() - 1] > 0.0 {
        Ok(Some((limits, cumulative)))
    } else {
        Ok(None)
    }
}

/// `photon_scattering._doppler_energy` from a draw cursor: the
/// impulse-approximation scattered energy [eV] and vacancy shell index.
///
/// Validation: photon-compton-scattering
pub fn doppler_energy_draws(
    energy_ev: f64,
    alpha: f64,
    delta: f64,
    shells: &ComptonShells<'_>,
    support: &ShellSupport<'_>,
    draws: &mut UniformDraws<'_>,
) -> Result<(f64, usize), PhotonError> {
    let tau_c = py_div(1.0, 1.0 + alpha * delta)?;
    let lowest = -1.0 / ALPHA_FS;
    let transfer = ((alpha * delta * tau_c) * (alpha * delta * tau_c) + 2.0 * tau_c * delta).sqrt();
    let slope = transfer + py_div(tau_c * delta * (1.0 - alpha * tau_c), transfer)?;
    let ceiling = 1.0 + 0.2 * slope.abs();
    for _ in 0..MAX_REJECTIONS {
        let shell = select_interval(support.cumulative, draws.next_draw()?)?;
        // Python indexes the shell arrays directly and raises IndexError.
        let Some(&j0) = shells.profile_j0_au.get(shell) else {
            return Err(PhotonError::Index(
                "index out of bounds for the Compton shell arrays",
            ));
        };
        let Some(&highest) = support.limits.get(shell) else {
            return Err(PhotonError::Index(
                "index out of bounds for the Compton shell arrays",
            ));
        };
        let low = profile_cdf(j0, lowest);
        let high = profile_cdf(j0, highest);
        let mut momentum = profile_inverse(j0, low + draws.next_draw()? * (high - low))?;
        momentum = py_min(py_max(momentum, lowest), highest) * ALPHA_FS;
        let clamped = py_min(py_max(momentum, -0.2), 0.2);
        let factor = py_max(1.0 + slope * clamped, 0.0);
        if draws.next_draw()? * ceiling < factor {
            let tau_max = 1.0 - py_div(shells.binding_energy_ev[shell], energy_ev)?;
            return Ok((
                energy_ev * doppler_ratio(momentum, tau_c, delta, tau_max)?,
                shell,
            ));
        }
    }
    Err(PhotonError::Runtime(
        "Compton Doppler rejection budget exhausted",
    ))
}

/// `photon_scattering._doppler_energy` over an explicit uniform slice:
/// returns the scattered energy [eV], the vacancy shell index and the number
/// of draws consumed.
///
/// # Errors
/// Returns the `ValueError` of exhausted or invalid uniforms or the
/// `RuntimeError` of an exhausted rejection budget.
///
/// Validation: photon-compton-scattering
pub fn doppler_energy(
    energy_ev: f64,
    alpha: f64,
    delta: f64,
    shells: &ComptonShells<'_>,
    support: &ShellSupport<'_>,
    uniforms: &[f64],
) -> Result<(f64, usize, usize), PhotonError> {
    let mut draws = UniformDraws::new(uniforms);
    let (energy, shell) =
        doppler_energy_draws(energy_ev, alpha, delta, shells, support, &mut draws)?;
    Ok((energy, shell, draws.count))
}

/// `photon_scattering.sample_compton` with the incoherent scattering
/// function table and the Compton shells passed in explicitly. Samples
/// Klein–Nishina times EPDL `S(x,Z)` angles with Doppler-broadened energy.
///
/// # Errors
/// Returns the `ValueError`/`IndexError` of the shared validators, the
/// `ValueError` of invalid uniforms or of an inaccessible impulse
/// approximation, or the `RuntimeError` of an exhausted rejection budget.
///
/// Validation: photon-compton-scattering
pub fn sample_compton(
    s_x: &[f64],
    s_values: &[f64],
    shells: &ComptonShells<'_>,
    energy_ev: f64,
    direction: &[f64],
    uniforms: &[f64],
) -> Result<PhotonScatter, PhotonError> {
    let ray = incident_ray(energy_ev, direction)?;
    let mut draws = UniformDraws::new(uniforms);
    let alpha = energy_ev / M_E_EV;
    let limit = energy_ev / HC_EV_ANG;
    let (grid, factor) = clipped_factor_table(s_x, s_values, limit)?;
    let maximum = np_max(&factor);
    if maximum <= 0.0 {
        return Err(PhotonError::Value(
            "incoherent scattering function has no positive support",
        ));
    }
    if shell_support(energy_ev, alpha, 2.0, shells)?.is_none() {
        return Err(PhotonError::Value(
            "no Compton subshell is accessible at this energy",
        ));
    }
    for _ in 0..MAX_REJECTIONS {
        let (epsilon, delta) = compton_proposal_draws(alpha, &mut draws)?;
        let x = limit * (delta / 2.0).sqrt();
        let mut acceptance = 1.0 - epsilon * delta * (2.0 - delta) / (1.0 + pow2(epsilon));
        acceptance *= np_interp(x, &grid, &factor) / maximum;
        if draws.next_draw()? >= acceptance {
            continue;
        }
        if let Some((limits, cumulative)) = shell_support(energy_ev, alpha, delta, shells)? {
            let azimuth = 2.0 * PI * draws.next_draw()?;
            let (outgoing, transverse) = scatter_direction(ray, delta, azimuth);
            let support = ShellSupport {
                limits: &limits,
                cumulative: &cumulative,
            };
            let (photon_energy, shell) =
                doppler_energy_draws(energy_ev, alpha, delta, shells, &support, &mut draws)?;
            let binding = shells.binding_energy_ev[shell];
            let kinetic = py_max(energy_ev - photon_energy - binding, 0.0);
            let scale = energy_ev - photon_energy * (1.0 - delta);
            let sine_term = photon_energy * (delta * (2.0 - delta)).sqrt();
            let mut momentum = [0.0; 3];
            for index in 0..3 {
                momentum[index] = scale * ray[index] - sine_term * transverse[index];
            }
            let norm = blas_norm3(momentum);
            let electron = if norm > 0.0 {
                let mut direction_e = [0.0; 3];
                for index in 0..3 {
                    direction_e[index] = momentum[index] / norm;
                }
                direction_e
            } else {
                ray
            };
            return Ok(PhotonScatter {
                photon_energy_ev: photon_energy,
                photon_direction: outgoing,
                electron_energy_ev: kinetic,
                electron_direction: Some(electron),
                one_minus_cosine: delta,
                draws_used: draws.count,
                binding_energy_ev: binding,
                subshell_designator: shells.designators[shell],
            });
        }
    }
    Err(PhotonError::Runtime("Compton rejection budget exhausted"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_keep_the_python_bit_patterns() {
        assert_eq!(D1.to_bits(), 0x3fe6_a09e_667f_3bcd);
        assert_eq!(D2.to_bits(), 0x3ff6_a09e_667f_3bcd);
    }

    #[test]
    fn profile_cdf_limits_and_inverse_round_trip() {
        assert_eq!(profile_cdf(1.0, 0.0), 0.5);
        assert_eq!(profile_cdf(1.0, f64::NEG_INFINITY), 0.0);
        assert_eq!(profile_cdf(1.0, f64::INFINITY), 1.0);
        assert_eq!(profile_inverse(1.0, 0.0).unwrap(), f64::NEG_INFINITY);
        assert_eq!(profile_inverse(1.0, 1.0).unwrap(), f64::INFINITY);
        assert_eq!(profile_inverse(1.0, 0.5).unwrap(), 0.0);
        for level in [0.01, 0.25, 0.5, 0.75, 0.99] {
            let momentum = profile_inverse(0.7, level).unwrap();
            let round = profile_cdf(0.7, momentum);
            assert!(
                (round - level).abs() < 1e-12,
                "{level} -> {momentum} -> {round}"
            );
        }
        assert_eq!(
            profile_inverse(0.0, 0.25).unwrap_err(),
            PhotonError::ZeroDivision
        );
    }

    #[test]
    fn doppler_ratio_zero_momentum_gives_tau_c() {
        let tau_c = 0.8;
        assert_eq!(doppler_ratio(0.0, tau_c, 1.0, 0.99).unwrap(), tau_c);
    }

    #[test]
    fn shell_support_none_below_every_binding() {
        let shells = ComptonShells {
            designators: &[1],
            electrons: &[2.0],
            binding_energy_ev: &[100.0],
            profile_j0_au: &[0.5],
        };
        // fraction >= 1 disables every shell, so the cumulative total is zero.
        assert!(shell_support(50.0, 0.1, 2.0, &shells).unwrap().is_none());
        assert!(shell_support(200.0, 0.1, 2.0, &shells).unwrap().is_some());
    }
}
