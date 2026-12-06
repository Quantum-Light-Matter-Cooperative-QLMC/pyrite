//! Host-side prism exit distances (`montecarlo/geometry.py`).
//!
//! Ported from Ferrite commit 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-transport/src/geometry.rs). The vector loop retains signed
//! distances and checks exit-side faces in X, Y, Z order.

/// Prism face id `X_MIN` (`montecarlo/geometry.py`).
pub const X_MIN: i8 = 0;
/// Prism face id `X_MAX` (`montecarlo/geometry.py`).
pub const X_MAX: i8 = 1;
/// Prism face id `Y_MIN` (`montecarlo/geometry.py`).
pub const Y_MIN: i8 = 2;
/// Prism face id `Y_MAX` (`montecarlo/geometry.py`).
pub const Y_MAX: i8 = 3;
/// Prism face id `Z_MIN` (`montecarlo/geometry.py`).
pub const Z_MIN: i8 = 4;
/// Prism face id `Z_MAX` (`montecarlo/geometry.py`).
pub const Z_MAX: i8 = 5;

/// Signed distance of every ray to its first exit-side prism face
/// (`montecarlo/geometry.py::_first_prism_exit_numba`). Returns
/// `(distances, faces)`; a ray with no candidate face gets `+inf` and the
/// initial face (`X_MIN` when `finite_xy`, else `Z_MIN`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn first_prism_exit(
    r: &[[f64; 3]],
    d: &[[f64; 3]],
    z_min_ang: f64,
    z_max_ang: f64,
    finite_xy: bool,
    width_ang: f64,
    height_ang: f64,
) -> (Vec<f64>, Vec<i8>) {
    assert_eq!(
        r.len(),
        d.len(),
        "r and d must have the same number of rows"
    );
    r.iter()
        .zip(d)
        .map(|(&pos, &dir)| {
            prism_exit::<false>(
                pos,
                dir,
                [z_min_ang, z_max_ang],
                finite_xy.then_some([width_ang, height_ang]),
            )
        })
        .unzip()
}

pub(crate) fn prism_exit<const POSITIVE_ONLY: bool>(
    [rx, ry, rz]: [f64; 3],
    [dx, dy, dz]: [f64; 3],
    [z_min_ang, z_max_ang]: [f64; 2],
    footprint: Option<[f64; 2]>,
) -> (f64, i8) {
    let finite_xy = footprint.is_some();
    let (x_min_ang, x_max_ang, y_min_ang, y_max_ang) =
        if let Some([width_ang, height_ang]) = footprint {
            (
                -width_ang / 2.0,
                width_ang / 2.0,
                -height_ang / 2.0,
                height_ang / 2.0,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };
    let mut best_t = f64::INFINITY;
    let mut best_face = if POSITIVE_ONLY {
        -1
    } else if finite_xy {
        X_MIN
    } else {
        Z_MIN
    };

    if finite_xy {
        if dx < 0.0 {
            let t = (x_min_ang - rx) / dx;
            if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
                best_t = t;
                best_face = X_MIN;
            }
        } else if dx > 0.0 {
            let t = (x_max_ang - rx) / dx;
            if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
                best_t = t;
                best_face = X_MAX;
            }
        }

        if dy < 0.0 {
            let t = (y_min_ang - ry) / dy;
            if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
                best_t = t;
                best_face = Y_MIN;
            }
        } else if dy > 0.0 {
            let t = (y_max_ang - ry) / dy;
            if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
                best_t = t;
                best_face = Y_MAX;
            }
        }
    }

    if dz < 0.0 {
        let t = (z_min_ang - rz) / dz;
        if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
            best_t = t;
            best_face = Z_MIN;
        }
    } else if dz > 0.0 {
        let t = (z_max_ang - rz) / dz;
        if (!POSITIVE_ONLY || 0.0 < t) && t < best_t {
            best_t = t;
            best_face = Z_MAX;
        }
    }

    (best_t, best_face)
}

/// Rotate a unit direction in the local polar and azimuthal frame.
pub(crate) fn rotate([dx, dy, dz]: [f64; 3], cos_t: f64, phi: f64) -> [f64; 3] {
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let (refx, refy) = if dx.abs() < 0.9 {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let (ux, uy, uz) = (-dz * refy, dz * refx, dx * refy - dy * refx);
    let u_mag = (ux * ux + uy * uy + uz * uz).sqrt();
    let (ux, uy, uz) = (ux / u_mag, uy / u_mag, uz / u_mag);
    let (wx, wy, wz) = (dy * uz - dz * uy, dz * ux - dx * uz, dx * uy - dy * ux);
    let (a, b) = (sin_t * phi.cos(), sin_t * phi.sin());
    let (x, y, z) = (
        cos_t * dx + a * ux + b * wx,
        cos_t * dy + a * uy + b * wy,
        cos_t * dz + a * uz + b * wz,
    );
    let mag = (x * x + y * y + z * z).sqrt();
    [x / mag, y / mag, z / mag]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ray(rx: f64, ry: f64, rz: f64, dx: f64, dy: f64, dz: f64) -> ([f64; 3], [f64; 3]) {
        ([rx, ry, rz], [dx, dy, dz])
    }

    #[test]
    fn exits_through_every_face() {
        let z_min = -10.0;
        let z_max = 25.0;
        let width = 4.0;
        let height = 6.0;
        let rays = [
            ray(0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
            ray(0.0, 0.0, 0.0, -1.0, 0.0, 0.0),
            ray(0.0, 0.0, 0.0, 0.0, 1.0, 0.0),
            ray(0.0, 0.0, 0.0, 0.0, -1.0, 0.0),
            ray(0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            ray(0.0, 0.0, 0.0, 0.0, 0.0, -1.0),
        ];
        let (r, d): (Vec<_>, Vec<_>) = rays.iter().cloned().unzip();
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, true, width, height);
        assert_eq!(faces, vec![X_MAX, X_MIN, Y_MAX, Y_MIN, Z_MAX, Z_MIN]);
        assert_eq!(distances, vec![2.0, 2.0, 3.0, 3.0, 25.0, 10.0]);
    }

    #[test]
    fn ties_keep_the_earlier_face_and_zero_direction_nominates_nothing() {
        let z_min = 0.0;
        let z_max = 1.0;
        let width = 2.0;
        let height = 2.0;
        // Diagonal ray: t == 1 on X_MAX, Y_MAX and Z_MAX; X wins the tie.
        let rays = [ray(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)];
        let (r, d): (Vec<_>, Vec<_>) = rays.iter().cloned().unzip();
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, true, width, height);
        assert_eq!(distances, vec![1.0]);
        assert_eq!(faces, vec![X_MAX]);
        // All components zero: no candidate, +inf and the initial face.
        let rays = [ray(1.0, 2.0, 3.0, 0.0, 0.0, 0.0)];
        let (r, d): (Vec<_>, Vec<_>) = rays.iter().cloned().unzip();
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, true, width, height);
        assert_eq!(distances, vec![f64::INFINITY]);
        assert_eq!(faces, vec![X_MIN]);
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, false, width, height);
        assert_eq!(distances, vec![f64::INFINITY]);
        assert_eq!(faces, vec![Z_MIN]);
    }

    #[test]
    fn transport_prism_ignores_a_zero_distance_contact() {
        let position = [1.0, 0.0, 5.0];
        let direction = [0.6, 0.0, 0.8];
        let bounds = [0.0, 9.0];
        let footprint = Some([2.0, 2.0]);
        assert_eq!(
            prism_exit::<false>(position, direction, bounds, footprint),
            (0.0, X_MAX)
        );
        assert_eq!(
            prism_exit::<true>(position, direction, bounds, footprint),
            (5.0, Z_MAX)
        );
    }

    #[test]
    fn origin_on_or_past_the_exit_face_keeps_the_sign() {
        let z_min = 0.0;
        let z_max = 10.0;
        // On the exit face: distance 0. Past it: negative, not clipped.
        let rays = [
            ray(2.0, 0.0, 5.0, 1.0, 0.0, 0.0),
            ray(3.0, 0.0, 5.0, 1.0, 0.0, 0.0),
        ];
        let (r, d): (Vec<_>, Vec<_>) = rays.iter().cloned().unzip();
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, true, 4.0, 6.0);
        assert_eq!(distances, vec![0.0, -1.0]);
        assert_eq!(faces, vec![X_MAX, X_MAX]);
    }

    #[test]
    fn infinite_xy_ignores_the_transverse_faces() {
        let z_min = -5.0;
        let z_max = 5.0;
        let rays = [ray(100.0, -100.0, 0.0, 1.0, -1.0, 1.0)];
        let (r, d): (Vec<_>, Vec<_>) = rays.iter().cloned().unzip();
        let (distances, faces) = first_prism_exit(&r, &d, z_min, z_max, false, 4.0, 6.0);
        assert_eq!(distances, vec![5.0]);
        assert_eq!(faces, vec![Z_MAX]);
    }
}
