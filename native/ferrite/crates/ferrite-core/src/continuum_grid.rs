//! Deterministic geometric baseline from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Source: crates/pyrite-core/src/continuum_grid.rs and crates/pyrite-py/src/grids.rs.

#[derive(Debug, PartialEq, Eq)]
pub enum GridError {
    InvalidInputs,
    NonadvancingRatio,
}

/// Match the basic floating-point operations and their grouping in
/// pyrite._continuum_grid._deterministic_geometric_nodes.
pub fn deterministic_geometric_nodes(
    floor: f64,
    stop: f64,
    ratio: f64,
) -> Result<Vec<f64>, GridError> {
    if !(floor.is_finite()
        && stop.is_finite()
        && ratio.is_finite()
        && 0.0 < floor
        && floor < stop
        && ratio > 1.0)
    {
        return Err(GridError::InvalidInputs);
    }
    let mut nodes = vec![floor];
    let mut value = floor;
    loop {
        let next = value * ratio;
        if next >= stop {
            break;
        }
        if next <= value {
            return Err(GridError::NonadvancingRatio);
        }
        nodes.push(next);
        value = next;
    }
    if nodes.len() > 1 && stop <= value * (1.0 + 0.5 * (ratio - 1.0)) {
        nodes.pop();
    }
    nodes.push(stop);
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_nodes_close_exactly_at_stop() {
        // Pinned to the archived Python fixture with the default continuum ratio.
        let ratio = f64::from_bits(0x3ff0_0a40_b833_4610);
        let nodes = deterministic_geometric_nodes(1.0, 29_000.0, ratio).unwrap();
        assert_eq!(nodes.len(), 4111);
        assert_eq!(nodes[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(nodes[1].to_bits(), ratio.to_bits());
        assert_eq!(nodes[4110].to_bits(), 29_000.0_f64.to_bits());
    }

    #[test]
    fn rejects_a_ratio_that_rounds_back_to_the_current_node() {
        let floor = f64::from_bits(1);
        let ratio = f64::from_bits(1.0_f64.to_bits() + 1);
        assert_eq!(
            deterministic_geometric_nodes(floor, 1.0, ratio),
            Err(GridError::NonadvancingRatio)
        );
    }
}
