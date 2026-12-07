//! CPU qualification port of Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-detectors/src/tabulated.rs and crates/pyrite-py/src/detectors.rs).
//! Use portable multiply/add for the interior interpolation.

/// Interpolate on matching, validated ascending curve samples with at least two knots.
#[inline]
#[must_use]
pub fn tabulated_call(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    debug_assert_eq!(nodes.len(), values.len());
    if query.is_nan() {
        return query;
    }
    let upper = nodes.partition_point(|&node| node <= query);
    if upper == 0 {
        return 0.0;
    }
    let lower = upper - 1;
    if nodes[lower] == query {
        return values[lower];
    }
    if upper == nodes.len() {
        return 0.0;
    }
    let slope = (values[upper] - values[lower]) / (nodes[upper] - nodes[lower]);
    let mut value = slope * (query - nodes[lower]) + values[lower];
    if value.is_nan() {
        value = slope * (query - nodes[upper]) + values[upper];
        if value.is_nan() && values[lower] == values[upper] {
            value = values[lower];
        }
    }
    value
}

/// Check inclusive curve coverage. NaN is outside the band.
#[inline]
#[must_use]
pub fn tabulated_covers(query: f64, low: f64, high: f64) -> bool {
    query >= low && query <= high
}

#[cfg(test)]
mod tests {
    use super::{tabulated_call, tabulated_covers};

    #[test]
    fn curve_bands_and_edges() {
        let nodes = [1.0, 2.0, 4.0, 8.0];
        let values: [f64; 4] = [0.1, -0.0, 0.25, 1.0];
        for (&node, &value) in nodes.iter().zip(values.iter()) {
            assert_eq!(
                tabulated_call(node, &nodes, &values).to_bits(),
                value.to_bits()
            );
        }
        assert_eq!(tabulated_call(0.5, &nodes, &values), 0.0);
        assert_eq!(tabulated_call(9.0, &nodes, &values), 0.0);
        assert_eq!(tabulated_call(3.0, &nodes, &values), 0.125);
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
