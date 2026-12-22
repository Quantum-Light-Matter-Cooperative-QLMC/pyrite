//! Deterministic mixed-elastic kernels adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (mixed_elastic.rs).

use crate::{elsepa::bracket_log, hard_inelastic::log_grid_frac};

/// Power-basis coefficients per panel of each soft moment (`SOFT_MOMENT_COEFFICIENTS`).
pub const SOFT_COEFFICIENTS: usize = 4;

/// Packed ELSEPA energy/rate nodes and mixed-elastic split tables: the hard
/// fraction per node row, then the cubic coefficients of each panel's soft
/// moments `ln T1`, `ln T2` at `SOFT_COEFFICIENTS * row`.
pub struct Tables<'a> {
    nodes: &'a [f64],
    log_rates: &'a [f64],
    moments: [&'a [f64]; 3],
}

impl<'a> Tables<'a> {
    /// Borrow the flat arrays from PyRITE's packed transport group.
    pub fn new(nodes: &'a [f64], log_rates: &'a [f64], moments: [&'a [f64]; 3]) -> Option<Self> {
        let len = nodes.len();
        let coefficients = len.checked_mul(SOFT_COEFFICIENTS)?;
        if log_rates.len() != len
            || moments[0].len() != len
            || moments[1..]
                .iter()
                .any(|column| column.len() != coefficients)
        {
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
        let [hard_fraction, t1_coefficients, t2_coefficients] = self.moments;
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
            let t1 = soft_moment(t1_coefficients, row, frac);
            let t2 = soft_moment(t2_coefficients, row, frac);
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

/// Soft moment `T(f)` of panel `row`: `exp` of its `ln T` cubic
/// (`mixed_elastic._soft_moment`).
///
/// Validation: mixed-elastic-soft-moments
fn soft_moment(coefficients: &[f64], row: usize, frac: f64) -> f64 {
    let at = SOFT_COEFFICIENTS * row;
    let c = &coefficients[at..at + SOFT_COEFFICIENTS];
    (c[0] + frac * (c[1] + frac * (c[2] + frac * c[3]))).exp()
}

fn hinge_moments(step_cm: f64, soft_1: f64, soft_2: f64) -> (f64, f64) {
    let first = -0.5 * (-step_cm * soft_1).exp_m1();
    let second = first + (-step_cm * soft_2).exp_m1() / 6.0;
    (first, second)
}

/// Python's two-argument `max`: the first value unless the second is larger.
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's two-argument `min`: the first value unless the second is smaller.
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// PENELOPE's limit on a step, in hard mean free paths (`MIXED_MAX_STEP_HARD_MFP`).
pub const MAX_STEP_HARD_MFP: f64 = 4.0;

/// Energy window of a step's hazard bounds as a multiple of `C2`
/// (`MIXED_STEP_LOSS_MARGIN`).
pub const STEP_LOSS_MARGIN: f64 = 1.5;

/// What ends a planned mixed step (`STEP_END_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepEnd {
    Limit,
    Elastic,
    Inelastic,
    Radiative,
}

/// One element's slice of the mixed split tables: the hard fraction per
/// node row and the `ln T1`, `ln T2` panel cubics at `SOFT_COEFFICIENTS * row`.
pub struct Split<'a> {
    hard_fraction: &'a [f64],
    t1: &'a [f64],
    t2: &'a [f64],
}

impl<'a> Split<'a> {
    /// Borrow one element's rows; `nodes` is its ELSEPA energy-node count.
    #[must_use]
    pub fn new(
        nodes: usize,
        hard_fraction: &'a [f64],
        t1: &'a [f64],
        t2: &'a [f64],
    ) -> Option<Self> {
        let coefficients = nodes.checked_mul(SOFT_COEFFICIENTS)?;
        (nodes >= 2
            && hard_fraction.len() == nodes
            && t1.len() == coefficients
            && t2.len() == coefficients)
            .then_some(Self {
                hard_fraction,
                t1,
                t2,
            })
    }

    /// A panel is entirely hard iff its soft moments vanish.
    pub(crate) fn has_soft_part(&self, row: usize) -> bool {
        self.hard_fraction[row] < 1.0
    }

    /// Hard elastic rate [cm⁻¹] (`mixed_elastic._mixed_hard_rate_scalar`).
    ///
    /// Validation: mixed-elastic-split
    #[must_use]
    pub fn hard_rate(&self, nodes: &[f64], log_rates: &[f64], e_kev: f64) -> f64 {
        self.hard_rate_at(log_rates, bracket_log(nodes, (e_kev * 1e3).ln()))
    }

    fn hard_rate_at(&self, log_rates: &[f64], panel: (usize, f64)) -> f64 {
        crate::elsepa::rate_at(log_rates, panel) * self.hard_fraction[panel.0]
    }

    /// Upper bound [cm⁻¹] of the hard rate on `[low, high]` keV
    /// (`mixed_elastic._hard_rate_bound_scalar`).
    ///
    /// Validation: mixed-elastic-split
    #[must_use]
    pub fn hard_rate_bound(&self, nodes: &[f64], log_rates: &[f64], low: f64, high: f64) -> f64 {
        let [left, right] = [low, high].map(|e| bracket_log(nodes, (e * 1e3).ln()));
        let mut bound = py_max(
            self.hard_rate_at(log_rates, left),
            self.hard_rate_at(log_rates, right),
        );
        let (row_low, row_high) = (left.0, right.0);
        let hf = self.hard_fraction;
        for node in (row_low + 1)..=row_high {
            let rate = log_rates[node].exp() * py_max(hf[node - 1], hf[node]);
            if rate > bound {
                bound = rate;
            }
        }
        bound
    }

    /// Map a uniform onto the hard part `(xi_c, 1)` of the angular quantile
    /// (`mixed_elastic._mixed_hard_quantile_scalar`).
    ///
    /// Validation: mixed-elastic-split
    #[must_use]
    pub fn hard_quantile(&self, nodes: &[f64], uniform: f64, e_kev: f64) -> f64 {
        let (row, _) = bracket_log(nodes, (e_kev * 1e3).ln());
        self.quantile_at(row, uniform)
    }

    pub(crate) fn quantile_at(&self, row: usize, uniform: f64) -> f64 {
        1.0 - self.hard_fraction[row] * (1.0 - uniform)
    }

    /// Inverse soft transport paths `(1/λ1, 1/λ2)` [cm⁻¹]
    /// (`mixed_elastic._mixed_soft_rates_scalar`).
    ///
    /// Validation: mixed-elastic-soft-moments
    #[must_use]
    pub fn soft_rates(&self, nodes: &[f64], log_rates: &[f64], e_kev: f64) -> (f64, f64) {
        let (row, frac) = bracket_log(nodes, (e_kev * 1e3).ln());
        let rate = (log_rates[row] + frac * (log_rates[row + 1] - log_rates[row])).exp();
        let first = soft_moment(self.t1, row, frac);
        let second = soft_moment(self.t2, row, frac);
        (2.0 * rate * first, 6.0 * rate * (first - second))
    }
}

/// Upper bound of a rate linear between the knots of `log_grid`
/// (`mixed_elastic._grid_rate_bound`).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn grid_rate_bound(rate: &[f64], log_grid: &[f64], log_low: f64, log_high: f64) -> Option<f64> {
    let n = log_grid.len();
    let (low, frac_low) = log_grid_frac(log_grid, n, log_low)?;
    let (high, frac_high) = log_grid_frac(log_grid, n, log_high)?;
    let at = |i: usize| rate.get(i).copied();
    let mut bound = py_max(
        at(low)? + frac_low * (at(low + 1)? - at(low)?),
        at(high)? + frac_high * (at(high + 1)? - at(high)?),
    );
    for knot in (low + 1)..=high {
        let value = at(knot)?;
        if value > bound {
            bound = value;
        }
    }
    Some(bound)
}

/// Step length [Å] and what ends it, from each clock's proposal distance
/// (`mixed_elastic._plan_mixed_step`). `bounds` holds the elastic [cm⁻¹],
/// inelastic and radiative [Å⁻¹] rate bounds; a limit wins only when strictly
/// shorter.
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn plan_step(
    [elastic, inelastic, radiative]: [f64; 3],
    bounds: [f64; 3],
    limit: f64,
) -> (f64, StepEnd) {
    let (mut length, mut end) = (elastic, StepEnd::Elastic);
    if inelastic < length {
        (length, end) = (inelastic, StepEnd::Inelastic);
    }
    if radiative < length {
        (length, end) = (radiative, StepEnd::Radiative);
    }
    let hard_total = bounds[0] + (bounds[1] + bounds[2]) * 1e8;
    let cap = py_min(limit, MAX_STEP_HARD_MFP * 1e8 / hard_total);
    if cap < length {
        return (cap, StepEnd::Limit);
    }
    (length, end)
}

/// Lower energy [keV] of a step's hazard window, `max(E (1 - 1.5 C2), E_cut)`.
#[must_use]
pub fn window_low(e_kev: f64, c2: f64, cutoff_kev: f64) -> f64 {
    py_max(e_kev * (1.0 - STEP_LOSS_MARGIN * c2), cutoff_kev)
}

/// A step's length limit [Å]: the layer limit or the `C2` energy-loss limit.
#[must_use]
pub fn step_limit(layer_limit: f64, c2: f64, e_kev: f64, stopping: f64) -> f64 {
    py_min(layer_limit, c2 * e_kev / (-stopping))
}

/// Python's `max(x, 0.0)` for a step's remaining distances.
#[must_use]
pub fn clamp_remaining(x: f64) -> f64 {
    py_max(x, 0.0)
}

/// Two-box artificial soft distribution, PENELOPE-2024 Eqs. (4.30)-(4.32)
/// (`mixed_elastic._sample_hinge_mu`).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn sample_hinge_mu(first: f64, mut second: f64, uniform: f64) -> f64 {
    if first <= 0.0 {
        return 0.0;
    }
    if second < 0.0 {
        second = 0.0;
    }
    let mut mu_0 = (2.0 * first - 3.0 * second) / (1.0 - 2.0 * first);
    if mu_0 < 0.0 {
        mu_0 = 0.0;
    }
    let mut a = 1.0 - 2.0 * first + mu_0;
    if a > 1.0 {
        a = 1.0;
    }
    if uniform < a {
        return mu_0 * uniform / a;
    }
    mu_0 + (1.0 - mu_0) * (uniform - a) / (1.0 - a)
}

/// Polar cosine of the hinge deflection after a `step_ang` Å step with the
/// layer's soft rates (`mixed_elastic._hinge_direction` before its rotation).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn hinge_cosine(step_ang: f64, (soft_1, soft_2): (f64, f64), uniform: f64) -> f64 {
    let (first, second) = hinge_moments(step_ang * 1e-8, soft_1, soft_2);
    1.0 - 2.0 * sample_hinge_mu(first, second, uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bound_considers_both_sides_of_interior_node() {
        let nodes = [1.0_f64, 2.0, 4.0].map(|e| (1e3 * e).ln());
        let rates = [1.0_f64, 4.0, 1.0].map(f64::ln);
        let hard = [1.0, 0.5, 0.5];
        let none = [f64::NEG_INFINITY, 0.0, 0.0, 0.0].repeat(3);
        let tables = Tables::new(&nodes, &rates, [&hard, &none, &none]).unwrap();
        let row = tables.layer(&[0], &[3], 1.0, 1.0, 4.0, 3.0).unwrap();
        assert_eq!(row, [1.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(tables.layer(&[1], &[3], 1.0, 1.0, 4.0, 0.0).is_none());
        assert!(Tables::new(&nodes, &rates, [&hard, &hard, &none]).is_none());
    }

    #[test]
    fn plan_step_takes_the_shortest_proposal_unless_the_cap_is_shorter() {
        let small = [2.0e-9, 3.0e-9, 5.0e-9];
        assert_eq!(
            plan_step([10.0, 20.0, 30.0], small, 1e9),
            (10.0, StepEnd::Elastic)
        );
        assert_eq!(
            plan_step([20.0, 10.0, 30.0], small, 1e9),
            (10.0, StepEnd::Inelastic)
        );
        assert_eq!(
            plan_step([20.0, 30.0, 10.0], small, 1e9),
            (10.0, StepEnd::Radiative)
        );
        // Ties keep the earlier clock; the cap wins only when strictly shorter.
        assert_eq!(
            plan_step([10.0, 10.0, 10.0], small, 10.0),
            (10.0, StepEnd::Elastic)
        );
        let bounds = [2.0, 3.0, 5.0];
        let cap = 4.0 * 1e8 / (2.0 + 8.0 * 1e8);
        assert_eq!(
            plan_step([1e9, 1e9, 1e9], bounds, 1e12),
            (cap, StepEnd::Limit)
        );
        assert_eq!(plan_step([1e9; 3], small, 7.0), (7.0, StepEnd::Limit));
    }

    #[test]
    fn hinge_mu_follows_the_two_box_law() {
        assert_eq!(sample_hinge_mu(0.0, 1.0, 0.5), 0.0);
        let (first, second) = (0.25, 0.1);
        let mu_0 = (2.0 * first - 3.0 * second) / (1.0 - 2.0 * first);
        let a = 1.0 - 2.0 * first + mu_0;
        assert_eq!(sample_hinge_mu(first, second, a), mu_0);
        assert_eq!(sample_hinge_mu(first, second, 1.0), 1.0);
        assert_eq!(
            sample_hinge_mu(first, -0.5, 0.3),
            sample_hinge_mu(first, 0.0, 0.3)
        );
        // No soft deflection keeps the direction.
        assert_eq!(hinge_cosine(1e4, (0.0, 0.0), 0.7), 1.0);
    }

    #[test]
    fn split_rates_bound_and_quantile() {
        let nodes = [1.0_f64, 2.0, 4.0].map(|e| (1e3 * e).ln());
        let rates = [1.0_f64, 4.0, 1.0].map(f64::ln);
        let hard = [1.0, 0.5, 0.25];
        let none = [f64::NEG_INFINITY, 0.0, 0.0, 0.0].repeat(3);
        let split = Split::new(3, &hard, &none, &none).unwrap();
        assert!(Split::new(3, &hard[..2], &none, &none).is_none());
        assert!(!split.has_soft_part(0));
        assert!(split.has_soft_part(1));
        assert_eq!(split.hard_rate(&nodes, &rates, 2.0), 2.0);
        assert_eq!(split.hard_rate_bound(&nodes, &rates, 1.0, 4.0), 4.0);
        assert_eq!(split.hard_quantile(&nodes, 0.0, 3.0), 0.5);
        assert_eq!(split.hard_quantile(&nodes, 1.0, 3.0), 1.0);
        assert_eq!(split.soft_rates(&nodes, &rates, 2.0), (0.0, 0.0));
        let grid = [0.0, 1.0, 2.0];
        let hazard = [1.0, 3.0, 2.0];
        assert_eq!(grid_rate_bound(&hazard, &grid, 0.0, 0.5), Some(2.0));
        assert_eq!(grid_rate_bound(&hazard, &grid, 0.5, 1.5), Some(3.0));
        assert_eq!(grid_rate_bound(&hazard, &grid[..1], 0.0, 0.5), None);
    }

    #[test]
    fn soft_moment_evaluates_the_panel_cubic() {
        let coefficients = [9.0, 9.0, 9.0, 9.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(soft_moment(&coefficients, 1, 0.0), 1.0_f64.exp());
        assert_eq!(soft_moment(&coefficients, 1, 1.0), 10.0_f64.exp());
        let expected = (1.0_f64 + 0.5 * (2.0 + 0.5 * (3.0 + 0.5 * 4.0))).exp();
        assert_eq!(soft_moment(&coefficients, 1, 0.5), expected);
        let none = [f64::NEG_INFINITY, 0.0, 0.0, 0.0];
        assert_eq!(soft_moment(&none, 0, 0.5), 0.0);
    }
}
