//! ELSEPA transport kernels adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (scattering.rs).

/// Clamped interval and log-energy fraction for one packed element.
#[inline]
fn bracket(nodes: &[f64], energy_kev: f64) -> (usize, f64) {
    bracket_log(nodes, (energy_kev * 1e3).ln())
}

#[inline]
pub(crate) fn bracket_log(nodes: &[f64], query: f64) -> (usize, f64) {
    let mut lo = 0;
    let mut hi = nodes.len() - 1;
    if query <= nodes[lo] {
        return (lo, 0.0);
    }
    if query >= nodes[hi] {
        return (hi - 1, 1.0);
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if nodes[mid] <= query {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, (query - nodes[lo]) / (nodes[hi] - nodes[lo]))
}

/// Per-history ELSEPA search state. A collision endpoint can be the next
/// row's start. Check the energy and the current element's grid separately.
#[derive(Default)]
pub(crate) struct Cursor {
    last: Option<(f64, f64)>,
    lower: usize,
}

impl Cursor {
    pub(crate) fn log_ev(&mut self, energy_kev: f64) -> f64 {
        match self.last {
            Some((energy, log)) if energy == energy_kev => log,
            _ => {
                let log = (energy_kev * 1e3).ln();
                self.last = Some((energy_kev, log));
                log
            }
        }
    }

    pub(crate) fn locate(&mut self, nodes: &[f64], energy_kev: f64) -> (usize, f64) {
        let query = self.log_ev(energy_kev);
        let i = self.lower;
        if i + 1 < nodes.len() && nodes[i] <= query && query < nodes[i + 1] {
            return (i, (query - nodes[i]) / (nodes[i + 1] - nodes[i]));
        }
        let result = bracket_log(nodes, query);
        self.lower = result.0;
        result
    }
}

/// Log-log interpolation of the macroscopic elastic rate in cm⁻¹.
/// The two slices contain matching active rows, with at least two nodes.
///
/// Validation: elsepa-elastic-sampling
#[inline]
pub fn rate(nodes: &[f64], log_rates: &[f64], energy_kev: f64) -> f64 {
    rate_at(log_rates, bracket(nodes, energy_kev))
}

#[inline]
pub(crate) fn rate_at(log_rates: &[f64], (lo, fraction): (usize, f64)) -> f64 {
    (log_rates[lo] + fraction * (log_rates[lo + 1] - log_rates[lo])).exp()
}

/// Last CDF panel at or below the draw, using the packed guide window.
#[inline]
fn panel(cdf: &[f64], guide: &[i32], xi: f64) -> Option<usize> {
    let cells = guide.len() - 1;
    let scaled = xi * cells as f64;
    // Rust's saturating float-to-integer cast maps negative values and NaN to
    // zero, matching the first-cell fallback in PyRITE.
    let cell = (scaled as usize).min(cells - 1);
    let mut lo = usize::try_from(guide[cell]).ok()?;
    let end = usize::try_from(guide[cell + 1]).ok()?;
    if lo > end || end >= cdf.len() - 1 {
        return None;
    }
    let mut hi = end + 1;
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if cdf[mid] <= xi {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

/// Invert one validated ELSEPA angular row at a supplied quantile.
#[inline]
pub(crate) fn invert_row(
    cdf: &[f64],
    pdf: &[f64],
    mu: &[f64],
    guide: &[i32],
    xi: f64,
) -> Option<f64> {
    let lo = panel(cdf, guide, xi)?;
    let mu0 = mu[lo];
    let dmu = mu[lo + 1] - mu0;
    let p0 = pdf[lo];
    let p1 = pdf[lo + 1];
    let r = xi - cdf[lo];
    let b = dmu * p0;
    let mut disc = b * b + 2.0 * dmu * (p1 - p0) * r;
    if disc < 0.0 {
        disc = 0.0;
    }
    let denom = b + disc.sqrt();
    let t = if denom > 0.0 { 2.0 * r / denom } else { 0.0 };
    Some(mu0 + t.clamp(0.0, 1.0) * dmu)
}

/// One element's elastic hazard and angular law.
pub struct Element<'a> {
    pub log_energy: &'a [f64],
    pub log_rate: &'a [f64],
    pub angles: Angles<'a>,
}

/// Packed angular rows for one element's active energy grid.
pub struct Angles<'a> {
    nodes: &'a [f64],
    cdf: &'a [f64],
    pdf: &'a [f64],
    mu: &'a [f64],
    guide: &'a [i32],
    guide_width: usize,
}

impl<'a> Angles<'a> {
    /// Borrow matching row-major CDF, PDF and guide tables.
    pub fn new(
        nodes: &'a [f64],
        cdf: &'a [f64],
        pdf: &'a [f64],
        mu: &'a [f64],
        guide: &'a [i32],
        guide_width: usize,
    ) -> Option<Self> {
        if nodes.len() < 2
            || mu.len() < 2
            || guide_width < 2
            || cdf.len() != pdf.len()
            || nodes.len().checked_mul(mu.len())? != cdf.len()
            || nodes.len().checked_mul(guide_width)? != guide.len()
        {
            return None;
        }
        Some(Self {
            nodes,
            cdf,
            pdf,
            mu,
            guide,
            guide_width,
        })
    }

    /// The element's angular rows in the detector-cone kernel's layout.
    pub(crate) fn cone_tables(&self) -> crate::cone_split::ElsepaAngles<'a> {
        crate::cone_split::ElsepaAngles {
            cdf: self.cdf,
            pdf: self.pdf,
            mu: self.mu,
            guide: self.guide,
            guide_width: self.guide_width,
        }
    }

    /// Invert the quadratic CDF from a piecewise-linear angular density.
    #[inline]
    fn invert(&self, row: usize, xi: f64) -> Option<f64> {
        let width = self.mu.len();
        let first = row * width;
        let guide_start = row * self.guide_width;
        let cdf = &self.cdf[first..first + width];
        let guide = &self.guide[guide_start..guide_start + self.guide_width];
        invert_row(cdf, &self.pdf[first..first + width], self.mu, guide, xi)
    }

    /// Interpolate angular quantiles geometrically in log energy for an explicit uniform draw.
    ///
    /// Validation: elsepa-elastic-sampling
    #[inline]
    pub fn cosine(&self, energy_kev: f64, xi: f64) -> Option<f64> {
        self.cosine_at(bracket(self.nodes, energy_kev), xi)
    }

    pub(crate) fn cosine_at(&self, (lo, fraction): (usize, f64), xi: f64) -> Option<f64> {
        let mu0 = self.invert(lo, xi)?;
        let mu1 = self.invert(lo + 1, xi)?;
        Some(1.0 - 2.0 * geometric_mix(mu0, mu1, fraction))
    }
}

/// `mu0^(1-f) mu1^f`, the node quantiles mixed geometrically in `ln E`
/// (`scattering._geometric_quantile_mix`): an end node at `f` 0 or 1, and `0`
/// when a node quantile is `0`.
///
/// Validation: elsepa-elastic-sampling
#[inline]
#[must_use]
pub fn geometric_mix(mu0: f64, mu1: f64, fraction: f64) -> f64 {
    if fraction <= 0.0 {
        return mu0;
    }
    if fraction >= 1.0 {
        return mu1;
    }
    if mu0 <= 0.0 || mu1 <= 0.0 {
        return 0.0;
    }
    mu0 * (fraction * (mu1 / mu0).ln()).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cursor_checks_grid_changes_knots_and_clamping() {
        let mut cursor = Cursor::default();
        let a = [1.0_f64, 2.0, 3.0, 4.0].map(|e| (e * 1e3).ln());
        let b = [1.5_f64, 3.5].map(|e| (e * 1e3).ln());
        for energy in [5.0, 4.0, 3.25, 3.0, 2.5, 2.0, 1.5, 1.0, 0.5] {
            for nodes in [&a[..], &a[..], &b[..], &a[..]] {
                assert_eq!(cursor.locate(nodes, energy), bracket(nodes, energy));
            }
        }
    }

    #[test]
    fn guided_panels_match_full_search_at_cell_edges_and_plateaus() {
        let cdf = [0.0, 0.01, 0.25, 0.25, 0.9, 1.0];
        let guide = [0, 3, 3, 3, 4];
        for xi in [0.0, 0.01, 0.24999, 0.25, 0.5, 0.75, 0.9, 1.0] {
            let expected = cdf[1..cdf.len() - 1].partition_point(|&node| node <= xi);
            assert_eq!(panel(&cdf, &guide, xi), Some(expected));
        }
        assert_eq!(panel(&cdf, &[0, 5], 0.25), None);
    }

    #[test]
    fn geometric_mix_keeps_nodes_and_the_forward_limit() {
        assert_eq!(geometric_mix(0.2, 0.05, 0.0), 0.2);
        assert_eq!(geometric_mix(0.2, 0.05, 1.0), 0.05);
        assert!((geometric_mix(0.2, 0.05, 0.5) - 0.1).abs() < 1e-15);
        assert_eq!(geometric_mix(0.0, 0.05, 0.5), 0.0);
        assert_eq!(geometric_mix(0.0, 0.05, 1.0), 0.05);
    }
}
