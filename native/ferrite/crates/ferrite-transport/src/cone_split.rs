//! Detector-cone splitting kernels from `montecarlo/transport/cone_split.py`.
//!
//! Ported from Ferrite 56dc57a7607b (crates/pyrite-transport/src/cone_split.rs).
//! Validation: detector-cone-variance-reduction

use std::f64::consts::PI;

use ferrite_rng::counter::{address, splitmix64, stream_uniform};

use crate::elsepa::{bracket_log, geometric_mix, invert_row};
use crate::radiative::{py_max, py_min};
use crate::stopping::MC2_KEV;

const SPLIT_STREAM_SALT: u64 = 0xC2B2_AE3D_27D4_EB4F;
const COPY_STREAM_SALT: u64 = 0x1656_67B1_9E37_79F9;
const BISECTION_STEPS: usize = 64;

/// Pack the event policy (`cone_split.ConeSplit.policy`).
pub fn policy(target_weight: f64, min_energy_kev: f64, angle_scale: f64) -> [f64; 3] {
    let scale = if angle_scale.is_finite() {
        angle_scale
    } else {
        0.0
    };
    [target_weight, min_energy_kev, scale]
}

/// Per-electron split-decision key (one element of `cone_split.split_stream_keys`).
pub const fn split_stream_key(stream_key: u64) -> u64 {
    splitmix64(stream_key ^ SPLIT_STREAM_SALT)
}

/// Key of one elastic event (`cone_split._event_key`).
pub const fn event_key(split_key: u64, flight: u64) -> u64 {
    address(split_key, flight)
}

/// Transport key of one copy (one element of `cone_split.copy_stream_keys`).
pub const fn copy_stream_key(split_key: u64, flight: u64) -> u64 {
    splitmix64(event_key(split_key, flight) ^ COPY_STREAM_SALT)
}

/// Counter 4 of each copy's event key (`cone_split._ladder_uniforms`).
/// Returns `None` if any split key has no corresponding flight.
pub fn ladder_uniforms(split_keys: &[u64], flights: &[i64]) -> Option<Vec<f64>> {
    let flights = flights.get(..split_keys.len())?;
    Some(
        split_keys
            .iter()
            .zip(flights)
            .map(|(&key, &flight)| stream_uniform(event_key(key, flight.cast_unsigned()), 4))
            .collect(),
    )
}

fn ladder_weight(weight: f64) -> Option<f64> {
    if weight <= 0.0 || !weight.is_finite() {
        return None;
    }
    let ladder = weight.log2().ceil().exp2();
    let ladder = if ladder / 2.0 >= weight {
        ladder / 2.0
    } else {
        ladder
    };
    Some(if ladder < weight {
        2.0 * ladder
    } else {
        ladder
    })
}

/// Power-of-two weight ladder and survival mask (`cone_split.weight_ladder`).
/// Returns `None` for invalid weights, missing flights or incompatible lengths.
///
/// Validation: detector-cone-variance-reduction
pub fn weight_ladder(
    weights: &[f64],
    split_keys: &[u64],
    flights: &[i64],
) -> Option<(Vec<bool>, Vec<f64>)> {
    let ladder = weights
        .iter()
        .map(|&weight| ladder_weight(weight))
        .collect::<Option<Vec<_>>>()?;
    let flights = flights.get(..split_keys.len())?;
    let len = match (weights.len(), split_keys.len()) {
        (1, len) | (len, 1) => len,
        (a, b) if a == b => a,
        _ => return None,
    };
    let kept = (0..len)
        .map(|i| {
            let weight_index = i.min(weights.len() - 1);
            let event_index = i.min(split_keys.len() - 1);
            let key = event_key(
                split_keys[event_index],
                flights[event_index].cast_unsigned(),
            );
            stream_uniform(key, 4) < weights[weight_index] / ladder[weight_index]
        })
        .collect();
    Some((kept, ladder))
}

fn row_slice<T>(values: &[T], width: usize, row: usize) -> Option<&[T]> {
    let start = row.checked_mul(width)?;
    values.get(start..start.checked_add(width)?)
}

/// Exact CDF of one piecewise-linear ELSEPA density (`cone_split._row_cdf_at`).
/// Returns `None` if the required table entries are unavailable.
pub fn row_cdf_at(cdf: &[f64], pdf: &[f64], mu: &[f64], row: usize, m: f64) -> Option<f64> {
    if m <= *mu.first()? {
        return Some(0.0);
    }
    let last = mu.len() - 1;
    if m >= mu[last] {
        return Some(1.0);
    }
    let cdf = row_slice(cdf, mu.len(), row)?;
    let pdf = row_slice(pdf, mu.len(), row)?;
    let mut lo = 0;
    let mut hi = last;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if mu[mid] <= m {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let dmu = *mu.get(lo + 1)? - mu[lo];
    let t = (m - mu[lo]) / dmu;
    let p0 = pdf[lo];
    let p1 = pdf[lo + 1];
    let value = cdf[lo] + dmu * (p0 * t + 0.5 * (p1 - p0) * t * t);
    Some(py_min(1.0, py_max(0.0, value)))
}

/// Packed row-major angular tables shared by the cone event and its quantiles.
pub struct ElsepaAngles<'a> {
    pub cdf: &'a [f64],
    pub pdf: &'a [f64],
    pub mu: &'a [f64],
    pub guide: &'a [i32],
    pub guide_width: usize,
}

fn invert(angles: &ElsepaAngles<'_>, row: usize, xi: f64) -> Option<f64> {
    if angles.mu.len() < 2 || angles.guide_width < 2 {
        return None;
    }
    invert_row(
        row_slice(angles.cdf, angles.mu.len(), row)?,
        row_slice(angles.pdf, angles.mu.len(), row)?,
        angles.mu,
        row_slice(angles.guide, angles.guide_width, row)?,
        xi,
    )
}

/// Quantile interpolation of ELSEPA angular densities (`cone_split._mu_of_xi`).
/// Returns `None` if the required panels are unavailable.
pub fn mu_of_xi(row: usize, f: f64, xi: f64, angles: &ElsepaAngles<'_>) -> Option<f64> {
    Some(geometric_mix(
        invert(angles, row, xi)?,
        invert(angles, row.checked_add(1)?, xi)?,
        f,
    ))
}

/// Azimuth arc half-width inside the cone (`cone_split._arc_half_width`).
pub fn arc_half_width(cos_t: f64, sin_t: f64, cos_dn: f64, sin_dn: f64, cos_c: f64) -> f64 {
    if sin_t * sin_dn <= 1e-300 {
        return if cos_t * cos_dn >= cos_c { PI } else { 0.0 };
    }
    let c_star = (cos_c - cos_t * cos_dn) / (sin_t * sin_dn);
    if c_star <= -1.0 {
        return PI;
    }
    if c_star >= 1.0 {
        return 0.0;
    }
    c_star.acos()
}

/// One elastic event's in-cone copy (`cone_split.cone_split_event`).
///
/// Returns `(made, ox, oy, oz, weight)`, or `None` for an invalid table range.
/// The caller applies the minimum energy gate in `policy[1]`.
///
/// Validation: detector-cone-variance-reduction
#[allow(clippy::too_many_arguments)]
pub fn cone_split_event(
    [dx, dy, dz]: [f64; 3],
    [nx, ny, nz]: [f64; 3],
    cos_c: f64,
    sin_c: f64,
    policy: [f64; 3],
    event_key: u64,
    energy_kev: f64,
    log_energy_flat: &[f64],
    angles: &ElsepaAngles<'_>,
    start: usize,
    length: usize,
) -> Option<(bool, f64, f64, f64, f64)> {
    let rejected = Some((false, 0.0, 0.0, 0.0, 0.0));
    let nodes = log_energy_flat.get(start..start.checked_add(length)?)?;
    if nodes.len() < 2 {
        return None;
    }
    let target_weight = policy[0];
    let cos_dn = dx * nx + dy * ny + dz * nz;
    let cos_dn = py_min(1.0, py_max(-1.0, cos_dn));
    let sin_dn = py_max(0.0, 1.0 - cos_dn * cos_dn).sqrt();
    let theta_dn = cos_dn.acos();
    let theta_c = sin_c.asin();
    let theta_lo = py_max(0.0, theta_dn - theta_c);
    let theta_hi = py_min(PI, theta_dn + theta_c);
    let mu_lo = 0.5 * (1.0 - theta_lo.cos());
    let mu_hi = 0.5 * (1.0 - theta_hi.cos());
    let (row, f) = bracket_log(nodes, (energy_kev * 1e3).ln());
    let row = row + start;
    let f0a = row_cdf_at(angles.cdf, angles.pdf, angles.mu, row, mu_lo)?;
    let f1a = row_cdf_at(angles.cdf, angles.pdf, angles.mu, row + 1, mu_lo)?;
    let f0b = row_cdf_at(angles.cdf, angles.pdf, angles.mu, row, mu_hi)?;
    let f1b = row_cdf_at(angles.cdf, angles.pdf, angles.mu, row + 1, mu_hi)?;
    let band_bound = py_max(f0b, f1b) - py_min(f0a, f1a);
    let arc_bound = if sin_dn <= sin_c {
        PI
    } else {
        (sin_c / sin_dn).asin()
    };
    let bound = band_bound * arc_bound / PI;
    if bound <= 0.0 {
        return rejected;
    }
    let keep = py_min(1.0, bound / target_weight);
    if stream_uniform(event_key, 0) >= keep {
        return rejected;
    }

    let xi_a = if mu_of_xi(row, f, 0.0, angles)? >= mu_lo {
        0.0
    } else {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            if mu_of_xi(row, f, mid, angles)? >= mu_lo {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    };
    let xi_b = if mu_of_xi(row, f, 1.0, angles)? <= mu_hi {
        1.0
    } else {
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..BISECTION_STEPS {
            let mid = 0.5 * (lo + hi);
            if mu_of_xi(row, f, mid, angles)? <= mu_hi {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    };
    let p_band = xi_b - xi_a;
    if p_band <= 0.0 {
        return rejected;
    }
    let xi = xi_a + stream_uniform(event_key, 1) * p_band;
    let mu_t = mu_of_xi(row, f, xi, angles)?;
    let cos_t = 1.0 - 2.0 * mu_t;
    let sin_t = py_max(0.0, 1.0 - cos_t * cos_t).sqrt();
    let half = arc_half_width(cos_t, sin_t, cos_dn, sin_dn, cos_c);
    if half <= 0.0 {
        return rejected;
    }
    let psi = (2.0 * stream_uniform(event_key, 2) - 1.0) * half;

    // Frame about the incident direction with e1 toward n.
    let (e1x, e1y, e1z) = if sin_dn > 1e-12 {
        (
            (nx - cos_dn * dx) / sin_dn,
            (ny - cos_dn * dy) / sin_dn,
            (nz - cos_dn * dz) / sin_dn,
        )
    } else {
        let (rx, ry, rz) = if dx.abs() < 0.9 {
            (1.0, 0.0, 0.0)
        } else {
            (0.0, 1.0, 0.0)
        };
        let (e1x, e1y, e1z) = (dy * rz - dz * ry, dz * rx - dx * rz, dx * ry - dy * rx);
        let norm = (e1x * e1x + e1y * e1y + e1z * e1z).sqrt();
        (e1x / norm, e1y / norm, e1z / norm)
    };
    let (e2x, e2y, e2z) = (
        dy * e1z - dz * e1y,
        dz * e1x - dx * e1z,
        dx * e1y - dy * e1x,
    );
    let (a, b) = (sin_t * psi.cos(), sin_t * psi.sin());
    let ox = cos_t * dx + a * e1x + b * e2x;
    let oy = cos_t * dy + a * e1y + b * e2y;
    let oz = cos_t * dz + a * e1z + b * e2z;
    let norm = (ox * ox + oy * oy + oz * oz).sqrt();
    let (ox, oy, oz) = (ox / norm, oy / norm, oz / norm);
    let mut weight = p_band * half / PI / keep;
    let u_ref = policy[2];
    if u_ref > 0.0 {
        let cos_on = py_min(1.0, py_max(-1.0, ox * nx + oy * ny + oz * nz));
        let u = (1.0 + energy_kev / MC2_KEV) * cos_on.acos() / u_ref;
        let keep_u = py_min(1.0, weight / (target_weight * py_max(1.0, u * u)));
        if stream_uniform(event_key, 3) >= keep_u {
            return rejected;
        }
        weight /= keep_u;
    }
    Some((true, ox, oy, oz, weight))
}
