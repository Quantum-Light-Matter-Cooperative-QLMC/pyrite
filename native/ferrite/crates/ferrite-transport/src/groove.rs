//! Grooved facet events from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-transport/src/core_geometry.rs).

/// Python `max(a, b)`: `b` when `b > a`, else `a` (first argument on ties and NaN).
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)`: `b` when `b < a`, else `a` (first argument on ties and NaN).
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `numpy.mod` for float64 scalars: `fmod`, then adjusted to the divisor's sign.
#[inline]
fn np_mod(x: f64, y: f64) -> f64 {
    let mut m = x % y;
    if m != 0.0 {
        if (y < 0.0) != (m < 0.0) {
            m += y;
        }
    } else {
        m = 0.0_f64.copysign(y);
    }
    m
}

/// Scalar sawtooth surface depth (`groove._surface_depth_scalar_numba`).
fn surface_depth_scalar(x: f64, spacing: f64, depth: f64, st: f64, ct: f64) -> f64 {
    let u = np_mod(x, spacing);
    let tan_tp = st / ct;
    let x_valley = depth * tan_tp;
    if u <= x_valley {
        u / tan_tp
    } else {
        (spacing - u) * tan_tp
    }
}

/// Scalar material predicate (`groove._groove_in_material_scalar_numba`).
fn groove_in_material(
    x: f64,
    z: f64,
    thickness: f64,
    spacing: f64,
    depth: f64,
    st: f64,
    ct: f64,
) -> bool {
    z >= surface_depth_scalar(x, spacing, depth, st, ct) && z <= thickness
}

/// Compiled scalar facet-event search (`groove._first_surface_event_scalar_numba`).
///
/// `transition_code` is 0 for either transition, 1 for exit, 2 for entry.
pub fn first_surface_event_scalar(
    [px, _, pz]: [f64; 3],
    [dx, _, dz]: [f64; 3],
    [spacing, depth, st, ct]: [f64; 4],
    transition_code: i64,
) -> Result<f64, FacetPeriodOutOfRange> {
    let machine_eps = 2.220_446_049_250_313e-16;
    let eps = py_max(32.0 * machine_eps * spacing, 1.0e-12 * spacing);
    let band_tol = 32.0 * machine_eps * py_max(spacing, depth);

    let (band_start, band_end) = if dz == 0.0 {
        if pz < 0.0 || pz > depth {
            return Ok(f64::INFINITY);
        }
        (eps, f64::INFINITY)
    } else {
        let s_at_zero = -pz / dz;
        let s_at_depth = (depth - pz) / dz;
        let band_start = py_max(eps, py_min(s_at_zero, s_at_depth));
        let band_end = py_max(s_at_zero, s_at_depth);
        if band_end <= eps {
            return Ok(f64::INFINITY);
        }
        (band_start, band_end)
    };

    let mut best = f64::INFINITY;

    // family 0: working facets n=(ct,0,-st), spacing*ct, exit sign +1
    // family 1: relief facets  b=(st,0, ct), spacing*st, exit sign -1
    for family in 0..2 {
        let (nx, nz, plane_spacing, exit_rate_sign) = if family == 0 {
            (ct, -st, spacing * ct, 1.0)
        } else {
            (st, ct, spacing * st, -1.0)
        };

        let rate = nx * dx + nz * dz;
        if rate == 0.0 {
            continue;
        }
        let origin = nx * px + nz * pz;
        let transformed = (origin + band_start * rate) / plane_spacing;
        // Keep the archived floor/ceil offsets within signed i64.
        if !transformed.is_finite() || transformed.abs() >= 2_f64.powi(63) {
            return Err(FacetPeriodOutOfRange);
        }
        let floor_index = transformed.floor() as i64;
        let ceil_index = transformed.ceil() as i64;

        // The validated implementation checks +/- 1 around both floor and ceil.
        for base_choice in 0..2 {
            let base = if base_choice == 0 {
                floor_index
            } else {
                ceil_index
            };
            for offset in -1..=1 {
                let period_index = base + offset;
                let s = (period_index as f64 * plane_spacing - origin) / rate;
                if s <= eps || s > band_end || s >= best {
                    continue;
                }

                let qx = px + s * dx;
                let qz = pz + s * dz;
                if qz < -band_tol || qz > depth + band_tol {
                    continue;
                }

                let before = groove_in_material(
                    qx - eps * dx,
                    qz - eps * dz,
                    f64::INFINITY,
                    spacing,
                    depth,
                    st,
                    ct,
                );
                let after = groove_in_material(
                    qx + eps * dx,
                    qz + eps * dz,
                    f64::INFINITY,
                    spacing,
                    depth,
                    st,
                    ct,
                );

                let mut is_exit = before && !after;
                let mut is_entry = !before && after;
                if before == after && 0.0 < qz && qz < depth {
                    let signed_rate = exit_rate_sign * rate;
                    is_exit = signed_rate > 0.0;
                    is_entry = signed_rate < 0.0;
                }

                let accept = if transition_code == 0 {
                    is_exit || is_entry
                } else if transition_code == 1 {
                    is_exit
                } else {
                    is_entry
                };

                if accept {
                    best = s;
                }
            }
        }
    }

    Ok(best)
}

/// A facet period outside the signed integer search range.
#[derive(Debug)]
pub struct FacetPeriodOutOfRange;

/// Vacuum re-entry distance and whether a finite side strictly preempts it.
/// The optional footprint is `[z_total, width, height]` in Angstroms.
pub fn groove_reentry_scalar(
    position: [f64; 3],
    direction: [f64; 3],
    geometry: [f64; 4],
    footprint: Option<[f64; 3]>,
) -> Result<(f64, bool), FacetPeriodOutOfRange> {
    let entry = first_surface_event_scalar(position, direction, geometry, 2)?;
    if let Some([z_total, width, height]) = footprint {
        let [x, y, z] = position;
        let [dx, dy, dz] = direction;
        let side = forward_face(x, dx, -0.5 * width, 0.5 * width).min(forward_face(
            y,
            dy,
            -0.5 * height,
            0.5 * height,
        ));
        let z_face = forward_face(z, dz, 0.0, z_total);
        // X/Y precede Z on face ties. Re-entry wins a tie with a side.
        if side <= z_face && side < entry {
            return Ok((f64::INFINITY, true));
        }
    }
    Ok((entry, false))
}

fn forward_face(position: f64, direction: f64, lower: f64, upper: f64) -> f64 {
    let bound = if direction > 0.0 {
        upper
    } else if direction < 0.0 {
        lower
    } else {
        return f64::INFINITY;
    };
    let distance = (bound - position) / direction;
    if distance > 0.0 {
        distance
    } else {
        f64::INFINITY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vacuum_entries_respect_strictly_forward_side_ties() {
        let geometry = [100.0, 50.0, 0.5, 0.5];
        let origin = [0.0, 0.0, 25.0];
        let direction = [-1.0, 0.0, 0.0];
        assert_eq!(
            groove_reentry_scalar(origin, direction, geometry, None).unwrap(),
            (75.0, false)
        );
        assert_eq!(
            groove_reentry_scalar(origin, direction, geometry, Some([80.0, 150.0, 80.0])).unwrap(),
            (75.0, false)
        );
        assert_eq!(
            groove_reentry_scalar(origin, direction, geometry, Some([80.0, 149.0, 80.0])).unwrap(),
            (f64::INFINITY, true)
        );
    }
}
