//! Graded-grid response adapted from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-detectors/src/response.rs and crates/pyrite-py/src/detectors.rs).
//! Keep NumPy's BLAS and SciPy's tail probabilities at the Python boundary.

use std::f64::consts::TAU;

/// Build a response matrix for a validated grid and positive sigma.
///
/// Panics if the grids differ in length.
pub fn response_kernel(
    energy: &[f64],
    widths: &[f64],
    sigma: f64,
) -> Result<Vec<f64>, &'static str> {
    let n = energy.len();
    assert_eq!(widths.len(), n);
    let len = n
        .checked_mul(n)
        .ok_or("Gaussian response grid is too large")?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| "could not allocate Gaussian response grid")?;
    result.resize(len, 0.0);
    let norm = sigma * TAU.sqrt();
    let scaled: Vec<f64> = widths.iter().map(|width| width / norm).collect();
    for (i, &target) in energy.iter().enumerate() {
        result[i * n + i] = scaled[i];
        for (j, &source) in energy[..i].iter().enumerate() {
            let t = (target - source) / sigma;
            let weight = (-0.5 * (t * t)).exp();
            // One Gaussian evaluation serves both directions, each weighted
            // by its own source width.
            result[i * n + j] = weight * scaled[j];
            result[j * n + i] = weight * scaled[i];
        }
    }
    Ok(result)
}

/// Reduce both window losses in one traversal without term buffers.
/// The weights must match the spectrum axis and values must contain whole rows.
///
/// Panics if the dimensions do not match.
pub fn outside_mass(
    values: &[f64],
    widths: &[f64],
    below: &[f64],
    above: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    assert!(!widths.is_empty() && values.len().is_multiple_of(widths.len()));
    assert_eq!(below.len(), widths.len());
    assert_eq!(above.len(), widths.len());
    let rows = values.len() / widths.len();
    let mut low = Vec::with_capacity(rows);
    let mut high = Vec::with_capacity(rows);
    for row in values.chunks_exact(widths.len()) {
        let mut low_sum = 0.0;
        let mut high_sum = 0.0;
        for (((&value, &width), &below_prob), &above_prob) in
            row.iter().zip(widths).zip(below).zip(above)
        {
            let mass = value * width;
            low_sum += mass * below_prob;
            high_sum += mass * above_prob;
        }
        low.push(low_sum);
        high.push(high_sum);
    }
    (low, high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_each_direction_by_its_source_width() {
        let kernel = response_kernel(&[1.0, 2.0], &[1.0, 1.5], 1.0).unwrap();
        assert_eq!(kernel[0], 1.0 / TAU.sqrt());
        assert_eq!(kernel[3], 1.5 / TAU.sqrt());
        assert!((kernel[1] / kernel[2] - 1.5).abs() < 2.0 * f64::EPSILON);
    }

    #[test]
    fn sums_each_window_and_batch_independently() {
        let values = [2.0, 0.0, 0.0, 3.0];
        let widths = [1.0, 2.0];
        let (low, high) = outside_mass(&values, &widths, &[0.25, 0.0], &[0.0, 0.25]);
        assert_eq!(low, [0.5, 0.0]);
        assert_eq!(high, [0.0, 1.5]);
    }
}
