//! Ordered attenuation reductions and straight-line layer intersections.

use pyrite_reference::{maximum, minimum};

/// Accumulate the number-density-weighted elemental totals in composition order.
///
/// Each input row is paired with its density. Returns `None` for unequal row lengths
/// or an empty composition.
#[must_use]
pub fn mu_total(elements: Vec<(f64, Vec<f64>)>) -> Option<Vec<f64>> {
    let mut elements = elements.into_iter();
    let (density, mut mu) = elements.next()?;
    for out in &mut mu {
        *out = 0.0 + density * *out;
    }
    for (density, cross_section) in elements {
        if mu.len() != cross_section.len() {
            return None;
        }
        for (out, sigma) in mu.iter_mut().zip(cross_section) {
            *out += density * sigma;
        }
    }
    Some(mu)
}

/// Depth crossed on the way to the entrance or back face of a layer.
#[must_use]
pub fn layer_dz(z: f64, n_z: f64, top: f64, bottom: f64) -> f64 {
    if n_z < 0.0 {
        maximum(minimum(z, bottom) - top, 0.0)
    } else {
        maximum(bottom - maximum(z, top), 0.0)
    }
}

/// Forward path in a half-open layer, capped by the distance to the exit face.
#[must_use]
pub fn layer_path_length(z: f64, n_z: f64, exit: f64, top: f64, bottom: f64) -> f64 {
    if n_z == 0.0 {
        return if z >= top && z < bottom { exit } else { 0.0 };
    }
    let t_top = (top - z) / n_z;
    let t_bot = (bottom - z) / n_z;
    let path_start = maximum(minimum(t_top, t_bot), 0.0);
    let path_end = minimum(maximum(t_top, t_bot), exit);
    maximum(path_end - path_start, 0.0)
}

/// Accumulate the optical depth in layer order on the broadcast depth grid.
///
/// Returns `None` when any pre-broadcast array has the wrong length.
#[must_use]
pub fn stack_tau(
    z: &[f64],
    n_z: f64,
    exit: Option<&[f64]>,
    layers: &[([f64; 2], Vec<f64>)],
) -> Option<Vec<f64>> {
    let inv = 1.0 / maximum(n_z.abs(), 1e-12);
    let mut tau = vec![0.0; z.len()];
    for ([top, bottom], mu) in layers {
        if z.len() != mu.len() {
            return None;
        }
        if let Some(exit) = exit {
            if z.len() != exit.len() {
                return None;
            }
            for (((out, &z), &mu), &exit) in tau.iter_mut().zip(z).zip(mu).zip(exit) {
                *out += mu * layer_path_length(z, n_z, exit, *top, *bottom);
            }
        } else {
            for ((out, &z), &mu) in tau.iter_mut().zip(z).zip(mu) {
                *out += mu * layer_dz(z, n_z, *top, *bottom) * inv;
            }
        }
    }
    Some(tau)
}

#[cfg(test)]
mod tests {
    use super::{maximum, minimum};
    use pyrite_reference::{Site, with_mask};

    #[test]
    fn signed_zero_ties_and_nans_follow_numpy() {
        with_mask(Site::NumpySignedZero.bit(), || {
            for (a, b) in [(-0.0, 0.0), (0.0, -0.0)] {
                assert!(minimum(a, b).is_sign_negative());
                assert!(maximum(a, b).is_sign_positive());
            }
            assert!(minimum(f64::NAN, 1.0).is_nan() && minimum(1.0, f64::NAN).is_nan());
            assert!(maximum(f64::NAN, 1.0).is_nan() && maximum(1.0, f64::NAN).is_nan());
            assert_eq!(minimum(1.0, 2.0), 1.0);
            assert_eq!(maximum(1.0, 2.0), 2.0);
        });
        with_mask(0, || {
            for (a, b) in [(-0.0f64, 0.0f64), (0.0, -0.0)] {
                assert_eq!(minimum(a, b).to_bits(), b.to_bits());
                assert_eq!(maximum(a, b).to_bits(), b.to_bits());
            }
        });
    }
}
