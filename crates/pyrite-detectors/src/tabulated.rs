//! The array-numeric parts of `pyrite/detectors/_tabulated.py`:
//! `TabulatedEfficiency.__call__`'s `np.interp(E, energy_eV, value, left=0.0,
//! right=0.0)` and `TabulatedEfficiency.covers`' boolean mask.

use pyrite_reference::{Site, fma};

/// `np.interp(query, nodes, values, left=0.0, right=0.0)` on an ascending
/// knot table, as `TabulatedEfficiency.__call__` evaluates it: NumPy's
/// compiled loop including the configured rounding of its interior expression, exact knots, zero outside the band, NaN queries
/// propagated.
#[must_use]
pub fn tabulated_call(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    debug_assert_eq!(nodes.len(), values.len());
    if nodes.len() == 1 {
        return values[0];
    }
    if query.is_nan() {
        return query;
    }
    let upper = nodes.partition_point(|&node| node <= query);
    if upper == 0 {
        // query < nodes[0]: left = 0.0.
        return 0.0;
    }
    let lo = upper - 1;
    if nodes[lo] == query {
        return values[lo];
    }
    if upper == nodes.len() {
        // query > nodes[-1]: right = 0.0.
        return 0.0;
    }
    let slope = (values[upper] - values[lo]) / (nodes[upper] - nodes[lo]);
    let mut value = fma(Site::NumpyInterp, slope, query - nodes[lo], values[lo]);
    if value.is_nan() {
        value = fma(
            Site::NumpyInterp,
            slope,
            query - nodes[upper],
            values[upper],
        );
        if value.is_nan() && values[lo] == values[upper] {
            value = values[lo];
        }
    }
    value
}

/// `TabulatedEfficiency.covers`: `(E >= low) & (E <= high)`; NaN compares
/// false, so it is outside the band.
#[must_use]
pub fn tabulated_covers(e: f64, low: f64, high: f64) -> bool {
    e >= low && e <= high
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_edges_return_exact_samples() {
        let nodes = [1.0, 2.0, 4.0, 8.0];
        let values = [0.1, 0.5, 0.25, 1.0];
        for (n, v) in nodes.iter().zip(values.iter()) {
            assert_eq!(tabulated_call(*n, &nodes, &values).to_bits(), v.to_bits());
        }
        assert_eq!(tabulated_call(0.5, &nodes, &values), 0.0);
        assert_eq!(tabulated_call(9.0, &nodes, &values), 0.0);
        assert!(tabulated_call(f64::NAN, &nodes, &values).is_nan());
    }

    #[test]
    fn covers_matches_comparisons() {
        assert!(tabulated_covers(2.0, 1.0, 4.0));
        assert!(tabulated_covers(1.0, 1.0, 4.0));
        assert!(tabulated_covers(4.0, 1.0, 4.0));
        assert!(!tabulated_covers(0.9, 1.0, 4.0));
        assert!(!tabulated_covers(4.1, 1.0, 4.0));
        assert!(!tabulated_covers(f64::NAN, 1.0, 4.0));
    }
}
