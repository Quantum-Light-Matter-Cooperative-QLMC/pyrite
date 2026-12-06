//! Deterministic mixed-elastic kernels adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (mixed_elastic.rs).

use crate::elsepa::bracket_log;

/// Packed ELSEPA energy/rate nodes and mixed-elastic split tables.
pub struct Tables<'a> {
    nodes: &'a [f64],
    log_rates: &'a [f64],
    moments: [&'a [f64]; 6],
}

impl<'a> Tables<'a> {
    /// Borrow the flat arrays from PyRITE's packed transport group.
    pub fn new(nodes: &'a [f64], log_rates: &'a [f64], moments: [&'a [f64]; 6]) -> Option<Self> {
        let len = nodes.len();
        if log_rates.len() != len || moments.iter().any(|column| column.len() != len) {
            return None;
        }
        Some(Self {
            nodes,
            log_rates,
            moments,
        })
    }

    /// Layer hard rate, hard bound, two soft rates [cm⁻¹], and two hinge moments.
    /// `starts` and `lengths` hold active element slots in layer order.
    /// Input energies are keV and the step is Å, as in the CPU flight kernel.
    ///
    /// Validation: mixed-elastic-split
    /// Validation: mixed-elastic-soft-moments
    /// Validation: mixed-elastic-hinge
    #[must_use]
    pub fn layer(
        &self,
        starts: &[i64],
        lengths: &[i64],
        e_kev: f64,
        low_kev: f64,
        high_kev: f64,
        step_ang: f64,
    ) -> Option<[f64; 6]> {
        if starts.len() != lengths.len() {
            return None;
        }
        let [query, low, high] = [e_kev, low_kev, high_kev].map(|e| (e * 1e3).ln());
        let [hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi] = self.moments;
        let mut hard = 0.0;
        let mut bound = 0.0;
        let mut soft_1 = 0.0;
        let mut soft_2 = 0.0;
        for (&start, &len) in starts.iter().zip(lengths) {
            let start = usize::try_from(start).ok()?;
            let len = usize::try_from(len).ok()?;
            let end = start.checked_add(len)?;
            let nodes = self.nodes.get(start..end)?;
            if len < 2 || nodes.first() >= nodes.last() {
                return None;
            }

            let (row, frac) = bracket_log(nodes, query);
            let row = start + row;
            let rate = self.rate(row, frac);
            let complement = 1.0 - frac;
            let t1 = complement * t1_lo[row] + frac * t1_hi[row];
            let t2 = complement * complement * t2_lo[row]
                + 2.0 * frac * complement * t2_cross[row]
                + frac * frac * t2_hi[row];
            hard += rate * hard_fraction[row];
            soft_1 += 2.0 * rate * t1;
            soft_2 += 6.0 * rate * (t1 - t2);
            bound += self.hard_bound(nodes, start, low, high);
        }
        let (first, second) = hinge_moments(step_ang * 1e-8, soft_1, soft_2);
        Some([hard, bound, soft_1, soft_2, first, second])
    }

    fn rate(&self, row: usize, frac: f64) -> f64 {
        let left = self.log_rates[row];
        (left + frac * (self.log_rates[row + 1] - left)).exp()
    }

    fn hard_bound(&self, nodes: &[f64], start: usize, low: f64, high: f64) -> f64 {
        let hf = self.moments[0];
        let (left, frac_left) = bracket_log(nodes, low);
        let (right, frac_right) = bracket_log(nodes, high);
        let (left, right) = (start + left, start + right);
        let a = self.rate(left, frac_left) * hf[left];
        let b = self.rate(right, frac_right) * hf[right];
        let mut bound = if b > a { b } else { a };
        for node in (left + 1)..=right {
            let a = hf[node - 1];
            let b = hf[node];
            let fraction = if b > a { b } else { a };
            let rate = self.log_rates[node].exp() * fraction;
            if rate > bound {
                bound = rate;
            }
        }
        bound
    }
}

fn hinge_moments(step_cm: f64, soft_1: f64, soft_2: f64) -> (f64, f64) {
    let first = -0.5 * (-step_cm * soft_1).exp_m1();
    let second = first + (-step_cm * soft_2).exp_m1() / 6.0;
    (first, second)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_considers_both_sides_of_interior_node() {
        let nodes = [1.0_f64, 2.0, 4.0].map(|e| (1e3 * e).ln());
        let rates = [1.0_f64, 4.0, 1.0].map(f64::ln);
        let hard = [1.0, 0.5, 0.5];
        let zero = [0.0; 3];
        let tables =
            Tables::new(&nodes, &rates, [&hard, &zero, &zero, &zero, &zero, &zero]).unwrap();
        let row = tables.layer(&[0], &[3], 1.0, 1.0, 4.0, 3.0).unwrap();
        assert_eq!(row, [1.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(tables.layer(&[1], &[3], 1.0, 1.0, 4.0, 0.0).is_none());
    }
}
