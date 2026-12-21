//! Sauter–Gavrila rejection sampler adapted from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113,
//! crates/pyrite-transport/src/photoelectric.rs (sauter_delta_draws).
//! Validation: photon-photoelectric-sampling

/// Sample 1-cos(theta) for an unpolarized photoelectron and return draws consumed.
/// As in photoelectric._sauter_delta, reduced = kinetic energy / electron
/// rest energy. At threshold there is no direction change or draw.
pub fn sauter_delta(
    reduced: f64,
    attempts: usize,
    mut uniform: impl FnMut() -> f64,
) -> Option<(f64, usize)> {
    if reduced == 0.0 {
        return Some((0.0, 0));
    }
    let gamma = 1.0 + reduced;
    let beta = (reduced * (reduced + 2.0)).sqrt() / gamma;
    // Python float ** 2 uses libm pow. A multiply can differ by one bit.
    let gamma_squared = gamma.powf(std::hint::black_box(2.0));
    let a = 1.0 / (beta * gamma_squared * (1.0 + beta));
    let c = beta * gamma * reduced * (reduced - 1.0) / 2.0;
    let maximum = 2.0 / (a + 2.0);
    for trial in 1..=attempts {
        let w = maximum * uniform().sqrt();
        let delta = (a * w / (1.0 - w)).clamp(0.0, 2.0);
        let acceptance = (2.0 - delta) * (1.0 - w / (1.0 + c * a)) / 2.0;
        if uniform() < acceptance {
            return Some((delta, 2 * trial));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumes_only_complete_proposals() {
        let mut tape = [0.99, 0.99, 0.0, 0.0, 0.5].into_iter();
        assert_eq!(
            sauter_delta(0.0, 0, || tape.next().unwrap()),
            Some((0.0, 0))
        );
        assert_eq!(
            sauter_delta(1.0, 2, || tape.next().unwrap()),
            Some((0.0, 4))
        );
        assert_eq!(tape.next(), Some(0.5));
    }
}
