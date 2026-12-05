//! Planar detector quadrature and exit attenuation of channeling line modes.

use crate::emission::{ModeInputs, kind_spectra};
use pyrite_parallel as parallel;

/// One ray's Doppler denominator, kinematic slope, normal cosine, angular
/// weight, and normalized Stokes Q and U.
pub type Ray = [f64; 6];

/// One output bin's total, capture, Q numerator, U numerator, and free-free.
pub type Bin = [f64; 5];

/// Line depths and rates shared by every ray, with a ray-specific attenuation
/// coefficient per layer and line.
pub struct DepthInputs<'a> {
    /// Normal depth of each history sample.
    pub z: &'a [f64],
    /// Trapezoid interval lengths, including geometric survival weights.
    pub intervals: &'a [f64],
    /// Unattenuated line rates, stored in line-major order.
    pub rates: &'a [f64],
    /// Top and bottom normal depths of each absorber.
    pub layers: &'a [[f64; 2]],
    /// Absorption coefficients ordered by ray, layer, then line.
    pub mu: &'a [f64],
}

impl DepthInputs<'_> {
    fn validate(&self, rays: usize, lines: usize) -> Result<(), &'static str> {
        if self.z.len().checked_sub(1) != Some(self.intervals.len()) {
            return Err("intervals must have one fewer entry than z");
        }
        if self.z.len().checked_mul(lines) != Some(self.rates.len()) {
            return Err("rates must contain one depth history per line");
        }
        if rays
            .checked_mul(self.layers.len())
            .and_then(|n| n.checked_mul(lines))
            != Some(self.mu.len())
        {
            return Err("mu must contain one coefficient per ray, layer and line");
        }
        Ok(())
    }

    fn yields(&self, ray: usize, cosine: f64, lines: usize) -> Vec<f64> {
        // Beer-Lambert optical depth through the exit (or entrance) layers.
        // Validation: self-absorption, cr-persisted-channel
        let inv = 1.0 / cosine.abs().max(1e-12);
        let mut path = Vec::with_capacity(self.layers.len() * self.z.len());
        for &[top, bottom] in self.layers {
            path.extend(self.z.iter().map(|&z| {
                if cosine < 0.0 {
                    (z.min(bottom) - top).max(0.0)
                } else {
                    (bottom - z.max(top)).max(0.0)
                }
            }));
        }
        let mut attenuated = vec![0.0; self.z.len()];
        self.rates
            .chunks_exact(self.z.len())
            .enumerate()
            .map(|(line, rates)| {
                for (depth, (&rate, value)) in rates.iter().zip(&mut attenuated).enumerate() {
                    let mut tau = 0.0;
                    for layer in 0..self.layers.len() {
                        let mu = self.mu[(ray * self.layers.len() + layer) * lines + line];
                        tau += mu * path[layer * self.z.len() + depth] * inv;
                    }
                    *value = rate * (-tau).exp();
                }
                attenuated
                    .windows(2)
                    .zip(self.intervals)
                    .map(|(w, &dz)| (0.5 * (w[0] + w[1])) * dz)
                    .sum()
            })
            .collect()
    }
}

/// Project the line yields and sum the complex-Voigt profiles and Stokes
/// numerators for every direction. Rays within each direction are summed
/// in their quadrature order regardless of thread count.
///
/// Validation: cr-yield-assembly, cr-line-shape, cr-capture-yield,
/// cr-persisted-channel, cr-planar-free-free-block, cr-boosted-dipole-angular
#[allow(clippy::too_many_arguments)]
pub fn accumulate(
    energies: &[f64],
    rays: &[Ray],
    rays_per_direction: usize,
    modes: &ModeInputs<'_>,
    yields: &[f64],
    sigma_gamma_rel: f64,
    depth: Option<DepthInputs<'_>>,
    threads: usize,
) -> Result<Vec<Bin>, &'static str> {
    if rays_per_direction == 0 || !rays.len().is_multiple_of(rays_per_direction) {
        return Err("rays_per_direction must divide the number of rays");
    }
    if let Some(depth) = &depth {
        depth.validate(rays.len(), yields.len())?;
    }
    let directions = rays.len() / rays_per_direction;
    let count = directions
        .checked_mul(energies.len())
        .ok_or("energies output size overflows")?;
    let mut out = vec![[0.0; 5]; count];
    // Keep temporary spectra bounded by processing each direction's rays
    // together, including when the detector has just one output direction.
    let mut samples = vec![Ok(None); rays_per_direction.min(rays.len())];
    for (direction, group) in rays.chunks_exact(rays_per_direction).enumerate() {
        parallel::for_each_mut(threads.min(group.len()), &mut samples, |j, sample| {
            let [denom, kinematic, cosine, weight, q, u] = group[j];
            if depth.is_some() && cosine.abs() < 1e-12 {
                *sample = Ok(None);
                return;
            }
            *sample = (|| {
                let absorbed;
                let ray_yields = if let Some(depth) = &depth {
                    absorbed =
                        depth.yields(direction * rays_per_direction + j, cosine, yields.len());
                    &absorbed
                } else {
                    yields
                };
                let packed = modes.pack(ray_yields, denom, kinematic, sigma_gamma_rel, 1)?;
                let spectra = kind_spectra(
                    energies,
                    modes.group_offsets,
                    &packed.masks,
                    &packed.centre,
                    &packed.hwhm,
                    &packed.sigma,
                    &packed.weights,
                    if group.len() == 1 { threads } else { 1 },
                )
                .map_err(|err| err.message())?;
                Ok(Some((spectra, weight, q, u)))
            })();
        });
        let start = direction * energies.len();
        let bins = &mut out[start..start + energies.len()];
        for sample in &mut samples {
            if let Some(([line, capture, free], weight, q, u)) =
                std::mem::replace(sample, Ok(None))?
            {
                for (i, bin) in bins.iter_mut().enumerate() {
                    let total = weight * (line[i] + capture[i] + free[i]);
                    bin[0] += total;
                    bin[1] += weight * capture[i];
                    bin[2] += total * q;
                    bin[3] += total * u;
                    bin[4] += weight * free[i];
                }
            }
        }
    }
    Ok(out)
}
