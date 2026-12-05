//! Direction rotation, prism exit and groove re-entry (`montecarlo/transport/core_geometry.py`).
//!
//! The groove facet search mirrors `montecarlo/groove.py`'s
//! `_first_surface_event_scalar_numba` (with its `_surface_depth_scalar_numba`
//! and `_groove_in_material_scalar_numba` helpers) so `_groove_reentry_scalar`
//! is bit-exact; the face ids are `montecarlo/geometry.py`'s constants.

/// Prism face id `X_MIN` (`montecarlo/geometry.py`).
pub const X_MIN: i64 = 0;
/// Prism face id `X_MAX` (`montecarlo/geometry.py`).
pub const X_MAX: i64 = 1;
/// Prism face id `Y_MIN` (`montecarlo/geometry.py`).
pub const Y_MIN: i64 = 2;
/// Prism face id `Y_MAX` (`montecarlo/geometry.py`).
pub const Y_MAX: i64 = 3;
/// Prism face id `Z_MIN` (`montecarlo/geometry.py`).
pub const Z_MIN: i64 = 4;
/// Prism face id `Z_MAX` (`montecarlo/geometry.py`).
pub const Z_MAX: i64 = 5;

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

/// Rotate a unit direction by polar angle `cos_t` and azimuth `phi`
/// (`core_geometry._rotate_direction_scalar`). Returns the rotated unit vector.
#[must_use]
pub fn rotate_direction_scalar(dx: f64, dy: f64, dz: f64, cos_t: f64, phi: f64) -> (f64, f64, f64) {
    let sin_t = py_max(0.0, 1.0 - cos_t * cos_t).sqrt();
    let (cos_phi, sin_phi) = (phi.cos(), phi.sin());
    let (refx, refy) = if dx.abs() < 0.9 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let (mut ux, mut uy, mut uz) = (-dz * refy, dz * refx, dx * refy - dy * refx);
    let u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
    ux /= u_mag;
    uy /= u_mag;
    uz /= u_mag;
    let (wx, wy, wz) = (dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux);
    let (a, b) = (sin_t * cos_phi, sin_t * sin_phi);
    let (outx, outy, outz) = (
        cos_t * dx + a * ux + b * wx,
        cos_t * dy + a * uy + b * wy,
        cos_t * dz + a * uz + b * wz,
    );
    let mag = (outx * outx + outy * outy + outz * outz).sqrt();
    (outx / mag, outy / mag, outz / mag)
}

/// Rotate each row of the flat row-major `n x 3` direction array
/// (`core_geometry._rotate_directions`). Returns the flat rotated `n x 3` array.
#[must_use]
pub fn rotate_directions(d: &[f64], cos_t: &[f64], phi: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(d.len());
    for i in 0..d.len() / 3 {
        let (ox, oy, oz) =
            rotate_direction_scalar(d[3 * i], d[3 * i + 1], d[3 * i + 2], cos_t[i], phi[i]);
        out.extend_from_slice(&[ox, oy, oz]);
    }
    out
}

/// Nearest positive ray/prism intersection with face-order ties
/// (`core_geometry._first_prism_exit_scalar`). Returns `(t, face)`, with
/// `face == -1` when no face is hit.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn first_prism_exit_scalar(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    z_min: f64,
    z_max: f64,
    width: f64,
    height: f64,
) -> (f64, i64) {
    let (mut best_t, mut best_face) = (f64::INFINITY, -1_i64);
    let (half_w, half_h) = (0.5 * width, 0.5 * height);
    if dx < 0.0 {
        let t = (-half_w - px) / dx;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = X_MIN;
        }
    }
    if dx > 0.0 {
        let t = (half_w - px) / dx;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = X_MAX;
        }
    }
    if dy < 0.0 {
        let t = (-half_h - py) / dy;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = Y_MIN;
        }
    }
    if dy > 0.0 {
        let t = (half_h - py) / dy;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = Y_MAX;
        }
    }
    if dz < 0.0 {
        let t = (z_min - pz) / dz;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = Z_MIN;
        }
    }
    if dz > 0.0 {
        let t = (z_max - pz) / dz;
        if 0.0 < t && t < best_t {
            best_t = t;
            best_face = Z_MAX;
        }
    }
    (best_t, best_face)
}

/// `np.searchsorted(bounds, x, side="right")` over the first `n` entries
/// (`core_geometry._searchsorted_right_scalar`).
#[must_use]
pub fn searchsorted_right_scalar(bounds: &[f64], x: f64, n: usize) -> usize {
    let (mut lo, mut hi) = (0_usize, n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if bounds[mid] <= x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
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
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn first_surface_event_scalar(
    px: f64,
    pz: f64,
    dx: f64,
    dz: f64,
    spacing: f64,
    depth: f64,
    st: f64,
    ct: f64,
    transition_code: i64,
) -> f64 {
    let machine_eps = 2.220_446_049_250_313e-16;
    let eps = py_max(32.0 * machine_eps * spacing, 1.0e-12 * spacing);
    let band_tol = 32.0 * machine_eps * py_max(spacing, depth);

    let (band_start, band_end) = if dz == 0.0 {
        if pz < 0.0 || pz > depth {
            return f64::INFINITY;
        }
        (eps, f64::INFINITY)
    } else {
        let s_at_zero = -pz / dz;
        let s_at_depth = (depth - pz) / dz;
        let band_start = py_max(eps, py_min(s_at_zero, s_at_depth));
        let band_end = py_max(s_at_zero, s_at_depth);
        if band_end <= eps {
            return f64::INFINITY;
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

    best
}

/// Vacuum leg from a material->vacuum facet event (`core_geometry._groove_reentry_scalar`).
///
/// `groove_geometry` is `(spacing, depth, sin_tilt, cos_tilt)` [Ang] and
/// `footprint` is `(z_total, finite, width, height)` [Ang]. Returns the
/// distance to the next re-entry (infinite when the ray leaves for good) and
/// whether a finite footprint's side face comes first.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn groove_reentry_scalar(
    sx: f64,
    sy: f64,
    sz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    groove_geometry: &[f64],
    footprint: &[f64],
) -> (f64, bool) {
    let (spacing, depth, st, ct) = (
        groove_geometry[0],
        groove_geometry[1],
        groove_geometry[2],
        groove_geometry[3],
    );
    let entry = first_surface_event_scalar(sx, sz, dx, dz, spacing, depth, st, ct, 2);
    let (z_total, finite, width, height) = (footprint[0], footprint[1], footprint[2], footprint[3]);
    if finite != 0.0 {
        let (side, face) =
            first_prism_exit_scalar(sx, sy, sz, dx, dy, dz, 0.0, z_total, width, height);
        if face < Z_MIN && side < entry {
            return (f64::INFINITY, true);
        }
    }
    (entry, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_preserves_the_norm() {
        let (x, y, z) = rotate_direction_scalar(0.3, -0.4, 0.8660254037844386, 0.25, 1.1);
        let norm = (x * x + y * y + z * z).sqrt();
        assert!((norm - 1.0).abs() < 1e-15);
    }

    #[test]
    fn prism_exit_reports_the_nearest_face() {
        let (t, face) = first_prism_exit_scalar(0.0, 0.0, 0.0, 1.0, 0.0, 1.0, -5.0, 5.0, 2.0, 4.0);
        assert_eq!(face, X_MAX);
        assert_eq!(t, 1.0);
        let (t, face) = first_prism_exit_scalar(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0, 5.0, 2.0, 4.0);
        assert_eq!(face, -1);
        assert!(t.is_infinite());
    }

    #[test]
    fn searchsorted_right_matches_partition_point() {
        let bounds = [1.0, 2.0, 2.0, 3.0];
        assert_eq!(searchsorted_right_scalar(&bounds, 2.0, 4), 3);
        assert_eq!(searchsorted_right_scalar(&bounds, 0.5, 4), 0);
        assert_eq!(searchsorted_right_scalar(&bounds, 3.0, 4), 4);
    }
}
