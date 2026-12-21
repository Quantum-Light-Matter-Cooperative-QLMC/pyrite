//! Port of pyrite.detectors.timepix_response._split_fractions for the
//! default 3x3 neighborhood (Validation: detector-timepix).

use ferrite_special::cephes::erf;
use std::f64::consts::SQRT_2;

/// Gaussian charge fractions in x-major order. Inputs are in micrometres.
/// The caller supplies matching hit coordinates and positive sigma and pitch.
pub fn split_fractions(
    x: &[f64],
    y: &[f64],
    sigma: f64,
    pitch: f64,
) -> Result<Vec<f64>, &'static str> {
    assert_eq!(x.len(), y.len());
    let len = x.len().checked_mul(9).ok_or("too many Timepix hits")?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| "could not allocate Timepix charge fractions")?;

    // Each interior edge serves both adjacent pixels. Keep the division
    // order of the SciPy reference, including for very small tail fractions.
    let edges = [-1.5, -0.5, 0.5, 1.5].map(|k| k * pitch);
    let scale = SQRT_2 * sigma;
    let axis = |hit: f64| {
        let [a, b, c, d] = edges.map(|edge| erf((edge - hit) / scale));
        [0.5 * (b - a), 0.5 * (c - b), 0.5 * (d - c)]
    };
    for (&x, &y) in x.iter().zip(y) {
        let fy = axis(y);
        for fx in axis(x) {
            result.extend(fy.map(|fraction| fx * fraction));
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn narrow_cloud_splits_at_pixel_boundaries() {
        let rows = split_fractions(&[0.0, 0.5, -0.5], &[0.0, 0.0, 0.5], 0.01, 1.0).unwrap();
        assert_eq!(&rows[..9], &[0., 0., 0., 0., 1., 0., 0., 0., 0.]);
        assert_eq!(&rows[9..18], &[0., 0., 0., 0., 0.5, 0., 0., 0.5, 0.]);
        assert_eq!(&rows[18..], &[0., 0.25, 0.25, 0., 0.25, 0.25, 0., 0., 0.]);
    }
}
