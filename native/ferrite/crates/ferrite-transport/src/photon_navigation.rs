//! Host clipping and collision inversion from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Box transforms and optical-depth conversion remain with the NumPy caller.

use std::cmp::Ordering;

pub struct AxisBounds<'a> {
    pub axis: usize,
    pub lower: &'a [f64],
    pub upper: &'a [f64],
}

#[derive(Debug)]
pub struct BadShape;

pub type Intervals = (Vec<f64>, Vec<f64>);
pub type Collisions = (Vec<f64>, Vec<i64>);

// Propagate NaNs and retain the second operand on equal inputs.
fn minimum(a: f64, b: f64) -> f64 {
    if a < b || a.is_nan() { a } else { b }
}

fn maximum(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() { a } else { b }
}
fn clip_axis(
    (start, end): (f64, f64),
    coordinate: f64,
    direction: f64,
    lower: f64,
    upper: f64,
) -> (f64, f64) {
    // The unused np.where arm can produce NaN when parallel and on a face.
    let (near, far) = if direction == 0.0 {
        let inside = coordinate >= lower && coordinate < upper;
        (
            f64::NEG_INFINITY,
            if inside {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            },
        )
    } else {
        let a = (lower - coordinate) / direction;
        let b = (upper - coordinate) / direction;
        (minimum(a, b), maximum(a, b))
    };
    (maximum(start, near), minimum(end, far))
}

fn forward_interval(
    origin: [f64; 3],
    direction: [f64; 3],
    bounds: &[AxisBounds<'_>],
    region: usize,
) -> (f64, f64) {
    let mut interval = (0.0, f64::INFINITY);
    for bound in bounds {
        interval = clip_axis(
            interval,
            origin[bound.axis],
            direction[bound.axis],
            bound.lower[if bound.lower.len() == 1 { 0 } else { region }],
            bound.upper[if bound.upper.len() == 1 { 0 } else { region }],
        );
    }
    if interval.1 > interval.0 {
        interval
    } else {
        (0.0, 0.0)
    }
}

/// Clip validated rays (in sample or box-local coordinates) against half-open bands.
/// Validation: photon-scene-navigation
pub fn clip_axes(
    origins: &[[f64; 3]],
    directions: &[[f64; 3]],
    bounds: &[AxisBounds<'_>],
    regions: usize,
) -> Result<Intervals, BadShape> {
    let size = origins
        .len()
        .checked_mul(regions)
        .filter(|&n| n <= isize::MAX as usize / size_of::<f64>())
        .ok_or(BadShape)?;
    if origins.len() != directions.len()
        || bounds.iter().any(|bound| {
            bound.axis >= 3
                || [bound.lower.len(), bound.upper.len()]
                    .into_iter()
                    .any(|n| n != 1 && n != regions)
        })
    {
        return Err(BadShape);
    }
    let mut start = Vec::with_capacity(size);
    let mut end = Vec::with_capacity(size);
    for (&origin, &direction) in origins.iter().zip(directions) {
        for region in 0..regions {
            let (lo, hi) = forward_interval(origin, direction, bounds, region);
            start.push(lo);
            end.push(hi);
        }
    }
    Ok((start, end))
}

fn numpy_order(a: f64, b: f64) -> Ordering {
    match a.partial_cmp(&b) {
        Some(order) => order,
        None => a.is_nan().cmp(&b.is_nan()), // NumPy sorts NaNs last.
    }
}

/// `photon_navigation._collision_distances`: stable interval order and strict
/// optical-depth comparison. Returns distances and original region indices.
pub fn collision_distances(
    start: &[f64],
    end: &[f64],
    mu: &[f64],
    optical_depth: &[f64],
    regions: usize,
) -> Result<Collisions, BadShape> {
    if regions == 0
        || optical_depth.len().checked_mul(regions) != Some(start.len())
        || start.len() != end.len()
        || start.len() != mu.len()
    {
        return Err(BadShape);
    }
    let mut distances = vec![f64::INFINITY; optical_depth.len()];
    let mut layers = vec![-1; optical_depth.len()];
    let mut order = Vec::new();
    for (row, &tau) in optical_depth.iter().enumerate() {
        let base = row * regions;
        order.clear();
        order.extend(0..regions);
        order.sort_by(|&a, &b| numpy_order(start[base + a], start[base + b]));
        let mut cumulative = 0.0;
        for &region in &order {
            let i = base + region;
            let (start, end, rate) = (start[i], end[i], mu[i]);
            let depth = if end > start && rate > 0.0 {
                rate * (end - start)
            } else {
                0.0
            };
            let before = cumulative;
            cumulative += depth;
            // argmax on the boolean mask chooses the first True.
            if cumulative > tau && depth > 0.0 {
                distances[row] = start + (tau - before) / rate;
                layers[row] = region as i64;
                break;
            }
        }
    }
    Ok((distances, layers))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_rays_own_only_one_face() {
        let bounds = [AxisBounds {
            axis: 2,
            lower: &[0.0, 1.0],
            upper: &[1.0, 2.0],
        }];
        let origins = [[0.0, 0.0, 1.0]; 3];
        let directions = [[1.0, 0.0, -0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let (start, end) = clip_axes(&origins, &directions, &bounds, 2).unwrap();
        assert_eq!(start, [0.0; 6]);
        assert_eq!(end, [0.0, f64::INFINITY, 0.0, 1.0, 1.0, 0.0]);
        assert!(clip_axes(&origins, &directions, &bounds, 3).is_err());
    }

    #[test]
    fn exact_exhaustion_continues_through_vacuum() {
        let start = [2.0, 0.0, 1.0].repeat(3);
        let end = [3.0, 1.0, 2.0].repeat(3);
        let mu = [2.0, 1.0, 0.0].repeat(3);
        let (distance, region) =
            collision_distances(&start, &end, &mu, &[1.0, 3.0, 0.5], 3).unwrap();
        assert_eq!(distance, [2.0, f64::INFINITY, 0.5]);
        assert_eq!(region, [0, -1, 1]);
    }
}
