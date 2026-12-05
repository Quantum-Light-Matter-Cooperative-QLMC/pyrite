//! Elastic scattering rates and polar-angle samplers (`montecarlo/transport/scattering.py`).
//!
//! Float64 arithmetic uses IEEE division where Numba's scalar error model
//! can raise on singular inputs. Invalid table ranges or row indices return
//! `None` rather than reaching an out-of-bounds access.

/// Vector Browning total elastic cross section in cm² (`scattering._sigma_browning_cm2`).
pub fn sigma_browning_cm2(z: f64, energy_kev: &[f64]) -> Vec<f64> {
    let z17 = z.powf(1.7);
    let numerator = 3.0e-18 * z17;
    let denom1 = 0.005 * z17;
    let denom2 = 0.0007 * z * z;
    energy_kev
        .iter()
        .map(|&energy| sigma_browning_cm2_scalar(numerator, denom1, denom2, energy))
        .collect()
}

/// Scalar Browning total elastic cross section in cm² (`scattering._sigma_browning_cm2_scalar`).
pub fn sigma_browning_cm2_scalar(numerator: f64, denom1: f64, denom2: f64, energy_kev: f64) -> f64 {
    let sqrt_energy = energy_kev.sqrt();
    numerator / (energy_kev + denom1 * sqrt_energy + denom2 / sqrt_energy)
}

/// Scalar Joy/Bishop screening parameter (`scattering._alpha_sr_joy_scalar`).
pub fn alpha_sr_joy_scalar(numerator: f64, energy_kev: f64) -> f64 {
    numerator / energy_kev
}

/// Vector Joy/Bishop screening parameter (`scattering._alpha_sr_joy_numba`).
pub fn alpha_sr_joy_numba(z: f64, energy_kev: &[f64]) -> Vec<f64> {
    let numerator = 3.4e-3 * z.powf(0.67);
    energy_kev
        .iter()
        .map(|&energy| alpha_sr_joy_scalar(numerator, energy))
        .collect()
}

/// Browning elastic rate for the Mott model (`scattering._scatter_rates_mott_scalar`).
pub fn scatter_rates_mott_scalar(energy_kev: f64, numerator: f64, denom1: f64, denom2: f64) -> f64 {
    sigma_browning_cm2_scalar(numerator, denom1, denom2, energy_kev)
}

/// Screened Rutherford elastic rate in cm⁻¹ (`scattering._scatter_rates_sr_scalar`).
pub fn scatter_rates_sr_scalar(energy_kev: f64, rate_numerator: f64, joy_numerator: f64) -> f64 {
    let alpha = alpha_sr_joy_scalar(joy_numerator, energy_kev);
    let ratio = (energy_kev + 511.0) / (energy_kev + 1024.0);
    rate_numerator / (energy_kev * energy_kev) / (alpha * (1.0 + alpha)) * (ratio * ratio)
}

/// Vector screened Rutherford polar cosines (`scattering._sample_cos_theta_sr_numba`).
/// Returns `None` unless there is one uniform per energy.
pub fn sample_cos_theta_sr_numba(z: f64, energy_kev: &[f64], uniforms: &[f64]) -> Option<Vec<f64>> {
    if energy_kev.len() != uniforms.len() {
        return None;
    }
    let numerator = 3.4e-3 * z.powf(0.67);
    Some(
        energy_kev
            .iter()
            .zip(uniforms)
            .map(|(&energy, &uniform)| {
                sample_cos_theta_from_alpha(alpha_sr_joy_scalar(numerator, energy), uniform)
            })
            .collect(),
    )
}

/// Screened Rutherford inversion (`scattering._sample_cos_theta_from_alpha`).
pub fn sample_cos_theta_from_alpha(alpha: f64, uniform: f64) -> f64 {
    1.0 - 2.0 * alpha * uniform / (1.0 + alpha - uniform)
}

fn table_slice<T>(values: &[T], start: usize, length: usize) -> Option<&[T]> {
    values.get(start..start.checked_add(length)?)
}

/// Clamped interpolation of a flattened Mott table (`scattering._interp_mott_log_alpha_scalar`).
/// Returns `None` for an empty or out-of-bounds table range.
pub fn interp_mott_log_alpha_scalar(
    log_energy_ev: f64,
    log_energy_flat: &[f64],
    log_alpha_flat: &[f64],
    start: usize,
    length: usize,
) -> Option<f64> {
    interp_mott_log_alpha_hinted(
        log_energy_ev,
        log_energy_flat,
        log_alpha_flat,
        start,
        length,
        None,
    )
}

pub(crate) fn interp_mott_log_alpha_hinted(
    log_energy_ev: f64,
    log_energy_flat: &[f64],
    log_alpha_flat: &[f64],
    start: usize,
    length: usize,
    hint: Option<&mut usize>,
) -> Option<f64> {
    let nodes = table_slice(log_energy_flat, start, length)?;
    let values = table_slice(log_alpha_flat, start, length)?;
    if log_energy_ev <= *nodes.first()? {
        return values.first().copied();
    }
    if log_energy_ev >= *nodes.last()? {
        return values.last().copied();
    }

    let lo = crate::energy_bracket::bracket::<true>(nodes, log_energy_ev, hint);
    let hi = (lo + 1).min(length - 1);
    let (x0, x1) = (nodes[lo], nodes[hi]);
    let (y0, y1) = (values[lo], values[hi]);
    Some(y0 + (log_energy_ev - x0) * (y1 - y0) / (x1 - x0))
}

/// Scalar Joy/Bishop polar cosine (`scattering._sample_cos_theta_joy_scalar`).
pub fn sample_cos_theta_joy_scalar(z: f64, energy_kev: f64, uniform: f64) -> f64 {
    let alpha = 3.4e-3 * z.powf(0.67) / energy_kev;
    sample_cos_theta_from_alpha(alpha, uniform)
}

// Numba's np.interp divides to obtain the slope before multiplying by the
// offset. It also handles exact knots and non-finite values separately.
fn interp_mott(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    if nodes.len() == 1 {
        return values[0];
    }
    if query.is_nan() {
        return query;
    }
    let upper = nodes.partition_point(|&node| node <= query);
    if upper == 0 {
        return values[0];
    }
    let lo = upper - 1;
    if upper == nodes.len() || nodes[lo] == query {
        return values[lo];
    }

    let slope = (values[upper] - values[lo]) / (nodes[upper] - nodes[lo]);
    let mut value = slope * (query - nodes[lo]) + values[lo];
    if value.is_nan() {
        value = slope * (query - nodes[upper]) + values[upper];
        if value.is_nan() && values[lo] == values[upper] {
            value = values[lo];
        }
    }
    value
}

/// Mott polar cosines (`scattering._sample_cos_theta_mott_scalar`).
/// Supply the generator's uniform draws in the same order as the energies.
/// Returns `None` for unequal lengths within either pair or an empty table.
pub fn sample_cos_theta_mott_scalar(
    energy_kev: &[f64],
    uniforms: &[f64],
    log_energy: &[f64],
    log_alpha: &[f64],
) -> Option<Vec<f64>> {
    if energy_kev.len() != uniforms.len()
        || log_energy.is_empty()
        || log_energy.len() != log_alpha.len()
    {
        return None;
    }
    Some(
        energy_kev
            .iter()
            .zip(uniforms)
            .map(|(&energy, &uniform)| {
                let log_energy_ev = (energy * 1e3).log10();
                let alpha = 10.0_f64.powf(interp_mott(log_energy_ev, log_energy, log_alpha));
                sample_cos_theta_from_alpha(alpha, uniform)
            })
            .collect(),
    )
}

/// Clamped ELSEPA grid interval and fraction (`scattering._elsepa_bracket`).
/// Returns `None` for a table range with fewer than two entries or outside the grid.
///
/// Validation: elsepa-elastic-sampling
pub fn elsepa_bracket(
    log_energy: f64,
    log_energy_flat: &[f64],
    start: usize,
    length: usize,
) -> Option<(usize, f64)> {
    elsepa_bracket_hinted(log_energy, log_energy_flat, start, length, None)
}

#[inline]
pub(crate) fn elsepa_bracket_hinted(
    log_energy: f64,
    log_energy_flat: &[f64],
    start: usize,
    length: usize,
    hint: Option<&mut usize>,
) -> Option<(usize, f64)> {
    if length < 2 {
        return None;
    }
    let nodes = table_slice(log_energy_flat, start, length)?;
    if log_energy <= nodes[0] {
        return Some((start, 0.0));
    }
    if log_energy >= nodes[length - 1] {
        return Some((start + length - 2, 1.0));
    }
    let lo = crate::energy_bracket::bracket::<true>(nodes, log_energy, hint);
    let hi = lo + 1;
    Some((
        start + lo,
        (log_energy - nodes[lo]) / (nodes[hi] - nodes[lo]),
    ))
}

/// Macroscopic elastic rate in cm⁻¹ (`scattering._elsepa_rate_scalar`).
/// Returns `None` if the required table entries are unavailable.
///
/// Validation: elsepa-elastic-sampling
pub fn elsepa_rate_scalar(
    energy_kev: f64,
    log_energy_flat: &[f64],
    log_rate_flat: &[f64],
    start: usize,
    length: usize,
) -> Option<f64> {
    let (row, fraction) = elsepa_bracket((energy_kev * 1e3).ln(), log_energy_flat, start, length)?;
    elsepa_rate_at_bracket(log_rate_flat, row, fraction)
}

#[inline]
pub(crate) fn elsepa_rate_at_bracket(
    log_rate_flat: &[f64],
    row: usize,
    fraction: f64,
) -> Option<f64> {
    let rate0 = *log_rate_flat.get(row)?;
    let rate1 = *log_rate_flat.get(row + 1)?;
    Some((rate0 + fraction * (rate1 - rate0)).exp())
}

/// Guided search of one CDF row (`scattering._elsepa_panel`).
/// Returns `None` when the guide window does not name valid panels.
///
/// Validation: elsepa-elastic-sampling
pub fn elsepa_panel(cdf: &[f64], guide: &[i32], xi: f64) -> Option<usize> {
    if guide.len() < 2 || cdf.len() < 2 {
        return None;
    }
    let cells = guide.len() - 1;
    let scaled = xi * cells as f64;
    let cell = if scaled >= cells as f64 {
        cells - 1
    } else if scaled > 0.0 {
        scaled as usize
    } else {
        0
    };

    let mut lo = usize::try_from(guide[cell]).ok()?;
    let end = usize::try_from(guide[cell + 1]).ok()?;
    if lo > end || end >= cdf.len() - 1 {
        return None;
    }
    let mut hi = end + 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if cdf[mid] <= xi {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// Invert one piecewise-linear angular density (`scattering._elsepa_invert_row`).
/// Returns `None` if the required panel is unavailable.
///
/// Validation: elsepa-elastic-sampling
pub fn elsepa_invert_row(
    cdf: &[f64],
    pdf: &[f64],
    mu: &[f64],
    guide: &[i32],
    xi: f64,
) -> Option<f64> {
    let lo = elsepa_panel(cdf, guide, xi)?;
    let mu0 = *mu.get(lo)?;
    let dmu = *mu.get(lo + 1)? - mu0;
    let p0 = *pdf.get(lo)?;
    let p1 = *pdf.get(lo + 1)?;
    let r = xi - cdf[lo];
    let b = dmu * p0;
    let mut disc = b * b + 2.0 * dmu * (p1 - p0) * r;
    if disc < 0.0 {
        disc = 0.0;
    }
    let denom = b + disc.sqrt();
    let t = if denom > 0.0 { 2.0 * r / denom } else { 0.0 };
    Some(mu0 + t.clamp(0.0, 1.0) * dmu)
}

/// Row-major angular tables for `scattering._sample_cos_theta_elsepa`.
///
/// Validation: elsepa-elastic-sampling
pub struct ElsepaAngles<'a> {
    /// Cumulative density rows, each as wide as the angular grid.
    pub cdf: &'a [f64],
    /// Angular density rows, each as wide as the angular grid.
    pub pdf: &'a [f64],
    /// Shared angular grid, in `(1 - cos(theta))/2`.
    pub mu: &'a [f64],
    /// Guide rows of panel indices.
    pub guide: &'a [i32],
    /// Guide columns per row, including the end cell boundary.
    pub guide_width: usize,
}

impl ElsepaAngles<'_> {
    fn invert(&self, row: usize, xi: f64) -> Option<f64> {
        let start = row.checked_mul(self.mu.len())?;
        let guide_start = row.checked_mul(self.guide_width)?;
        elsepa_invert_row(
            table_slice(self.cdf, start, self.mu.len())?,
            table_slice(self.pdf, start, self.mu.len())?,
            self.mu,
            table_slice(self.guide, guide_start, self.guide_width)?,
            xi,
        )
    }
}

/// Interpolate ELSEPA angular quantiles in log energy (`scattering._sample_cos_theta_elsepa`).
/// Returns `None` if the required angular or energy table entries are unavailable.
///
/// Validation: elsepa-elastic-sampling
pub fn sample_cos_theta_elsepa(
    energy_kev: f64,
    xi: f64,
    log_energy_flat: &[f64],
    angles: &ElsepaAngles<'_>,
    start: usize,
    length: usize,
) -> Option<f64> {
    let (row, fraction) = elsepa_bracket((energy_kev * 1e3).ln(), log_energy_flat, start, length)?;
    elsepa_cosine_at_bracket(angles, row, fraction, xi)
}

#[inline]
pub(crate) fn elsepa_cosine_at_bracket(
    angles: &ElsepaAngles<'_>,
    row: usize,
    fraction: f64,
    xi: f64,
) -> Option<f64> {
    let mu0 = angles.invert(row, xi)?;
    let mu1 = angles.invert(row + 1, xi)?;
    Some(1.0 - 2.0 * ((1.0 - fraction) * mu0 + fraction * mu1))
}
