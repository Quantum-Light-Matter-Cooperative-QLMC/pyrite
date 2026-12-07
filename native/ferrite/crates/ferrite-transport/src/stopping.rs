//! Collision stopping powers (`montecarlo/transport/stopping.py`).
//!
//! Units: energies and mean excitation energies `J` in keV, stopping powers in
//! keV/Angstrom and negative (energy is lost), per-element coefficients
//! `coeff = n_i Z_i / 0.602214076` with `n_i` in Angstrom^-3.

/// `_BS_PREFACTOR`: 0.1535 MeV cm^2/mol expressed in keV/Angstrom per (mol cm^-3).
pub const BS_PREFACTOR: f64 = 1.535e-6;
/// `_MC2_KEV`: electron rest energy [keV].
pub const MC2_KEV: f64 = 510.998_95;
/// `_LN2`. The Python literal `0.6931471805599453` is this same `f64`.
pub const LN2: f64 = core::f64::consts::LN_2;
/// Joy--Luo prefactor [keV^2/Angstrom per unit coefficient], `7.85e-4`.
const JOY_LUO_PREFACTOR: f64 = 7.85e-4;
/// Joy--Luo argument scale, `1.166`.
const JOY_LUO_SCALE: f64 = 1.166;

/// `(tau, gamma, beta^2)` at kinetic energy `e_kev`.
pub(crate) fn beta(energy: f64) -> f64 {
    let gamma = 1.0 + energy / MC2_KEV;
    (1.0 - 1.0 / (gamma * gamma)).sqrt()
}

#[inline]
fn kinematics(e_kev: f64) -> (f64, f64, f64) {
    let tau = e_kev / MC2_KEV;
    let gamma = 1.0 + tau;
    let beta_sq = 1.0 - 1.0 / (gamma * gamma);
    (tau, gamma, beta_sq)
}

/// Electron term `F^-(tau)` of the Berger--Seltzer formula.
#[inline]
fn f_minus(tau: f64, gamma: f64, beta_sq: f64) -> f64 {
    1.0 - beta_sq + (tau * tau / 8.0 - (2.0 * tau + 1.0) * LN2) / (gamma * gamma)
}

/// One element's Joy--Luo summand `coeff * ln(1.166 (E + k J) / J)`.
#[inline]
fn joy_luo_term(j: f64, k: f64, coeff: f64, e_kev: f64) -> f64 {
    coeff * (JOY_LUO_SCALE * (e_kev + k * j) / j).ln()
}

/// One element's Berger--Seltzer summand `coeff * (ln(...) + F^- - delta)`.
#[inline]
fn bethe_term(j: f64, coeff: f64, tau: f64, f_minus: f64, delta: f64) -> f64 {
    let i_rel = j / MC2_KEV;
    coeff * ((tau * tau * (tau + 2.0) / (2.0 * i_rel * i_rel)).ln() + f_minus - delta)
}

fn packed_row(table: &[f64], width: usize, row: usize, count: usize) -> Option<&[f64]> {
    if width == 0 || count > width {
        return None;
    }
    let start = row.checked_mul(width)?;
    table.get(start..start.checked_add(width)?)?.get(..count)
}

/// Joy--Luo compound stopping power (`_dEds_compound_scalar`).
///
/// Validation: relativistic-bethe-stopping
#[must_use]
pub fn joy_luo_compound(j_kev: &[f64], k: &[f64], coeff: &[f64], e_kev: f64) -> f64 {
    let mut total = 0.0;
    for ((&j, &k), &coeff) in j_kev.iter().zip(k).zip(coeff) {
        total += joy_luo_term(j, k, coeff, e_kev);
    }
    -JOY_LUO_PREFACTOR / e_kev * total
}

/// Berger--Seltzer compound stopping power (`_dEds_bs_compound_scalar`).
///
/// `delta` is the density-effect correction of the medium.
///
/// Validation: relativistic-bethe-stopping
#[must_use]
pub fn bethe_compound(j_kev: &[f64], coeff: &[f64], delta: f64, e_kev: f64) -> f64 {
    let (tau, gamma, beta_sq) = kinematics(e_kev);
    let f_minus = f_minus(tau, gamma, beta_sq);
    let mut total = 0.0;
    for (&j, &coeff) in j_kev.iter().zip(coeff) {
        total += bethe_term(j, coeff, tau, f_minus, delta);
    }
    -BS_PREFACTOR / beta_sq * total
}

/// Berger--Seltzer stopping power for a packed layer (`_dEds_bs_packed_scalar`).
///
/// The element tables are row-major with a shared nonzero `width`.
/// Returns `None` if the row or element count is outside the tables.
#[must_use]
pub fn bethe_packed(
    j_kev: &[f64],
    coeff: &[f64],
    deltas: &[f64],
    width: usize,
    row: usize,
    n_el: usize,
    e_kev: f64,
) -> Option<f64> {
    Some(bethe_compound(
        packed_row(j_kev, width, row, n_el)?,
        packed_row(coeff, width, row, n_el)?,
        *deltas.get(row)?,
        e_kev,
    ))
}

/// Spliced compound stopping power (`_dEds_spliced_compound_scalar`).
///
/// Each element uses Joy--Luo below its own crossover `e_cross_kev` and
/// Berger--Seltzer at and above it; the two sums are combined once, in the
/// Python order.
///
/// Validation: relativistic-bethe-stopping
#[must_use]
pub fn spliced_compound(
    j_kev: &[f64],
    k: &[f64],
    coeff: &[f64],
    e_cross_kev: &[f64],
    delta: f64,
    e_kev: f64,
) -> f64 {
    let (tau, gamma, beta_sq) = kinematics(e_kev);
    let f_minus = f_minus(tau, gamma, beta_sq);
    let mut joy_luo_total = 0.0;
    let mut bethe_total = 0.0;
    for (((&j, &k), &coeff), &e_cross) in j_kev.iter().zip(k).zip(coeff).zip(e_cross_kev) {
        if e_kev < e_cross {
            joy_luo_total += joy_luo_term(j, k, coeff, e_kev);
        } else {
            bethe_total += bethe_term(j, coeff, tau, f_minus, delta);
        }
    }
    -JOY_LUO_PREFACTOR / e_kev * joy_luo_total - BS_PREFACTOR / beta_sq * bethe_total
}

/// Spliced stopping power for a packed layer (`_dEds_spliced_packed_scalar`).
///
/// The element tables are row-major with a shared nonzero `width`.
/// Returns `None` if the row or element count is outside the tables.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn spliced_packed(
    j_kev: &[f64],
    k: &[f64],
    coeff: &[f64],
    e_cross_kev: &[f64],
    delta: f64,
    width: usize,
    row: usize,
    n_el: usize,
    e_kev: f64,
) -> Option<f64> {
    Some(spliced_compound(
        packed_row(j_kev, width, row, n_el)?,
        packed_row(k, width, row, n_el)?,
        packed_row(coeff, width, row, n_el)?,
        packed_row(e_cross_kev, width, row, n_el)?,
        delta,
        e_kev,
    ))
}

/// One element's spliced stopping power (`_dEds_spliced_element_scalar`).
///
/// Deliberately not a one-element [`spliced_compound`]: the products are
/// grouped differently, as in Python, and agree with it only to rounding.
#[must_use]
pub fn spliced_element(j: f64, k: f64, coeff: f64, e_cross: f64, delta: f64, e_kev: f64) -> f64 {
    let (tau, gamma, beta_sq) = kinematics(e_kev);
    if e_kev < e_cross {
        return -JOY_LUO_PREFACTOR / e_kev * coeff * (JOY_LUO_SCALE * (e_kev + k * j) / j).ln();
    }
    let f_minus = f_minus(tau, gamma, beta_sq);
    let i_rel = j / MC2_KEV;
    -BS_PREFACTOR / beta_sq
        * coeff
        * ((tau * tau * (tau + 2.0) / (2.0 * i_rel * i_rel)).ln() + f_minus - delta)
}

/// Log-log interpolation of an SBETHE stopping table (`_dEds_sbethe_scalar`).
///
/// `log_energy_kev` must be ascending and non-empty, with `log_stopping` the
/// matching `ln |dE/ds|` nodes. Energies outside the table clamp to its end
/// nodes; the caller enforces the table domain. A NaN energy returns NaN
/// (Numba reads past the table there).
///
/// Validation: sbethe-corrected-stopping
#[must_use]
pub fn sbethe(log_energy_kev: &[f64], log_stopping: &[f64], e_kev: f64) -> f64 {
    sbethe_with_hint(log_energy_kev, log_stopping, e_kev, None)
}

/// Evaluate SBETHE with the previous lower bracket from this history.
///
/// The active energy nodes must be ordered. Start each history with an
/// out-of-range hint, such as `usize::MAX`.
#[must_use]
pub fn sbethe_with_hint(
    log_energy_kev: &[f64],
    log_stopping: &[f64],
    e_kev: f64,
    hint: Option<&mut usize>,
) -> f64 {
    let log_e = e_kev.ln();
    if log_e.is_nan() {
        return f64::NAN;
    }
    if log_e <= log_energy_kev[0] {
        return -log_stopping[0].exp();
    }
    let last = log_energy_kev.len() - 1;
    if log_e >= log_energy_kev[last] {
        return -log_stopping[last].exp();
    }
    // np.searchsorted(..., side="left"): the first node not below log_e.
    let hi = match hint {
        Some(hint) => {
            *hint = hinted_lower_bracket(log_energy_kev, log_e, *hint);
            *hint + 1
        }
        None => log_energy_kev.partition_point(|&node| node < log_e),
    };
    let lo = hi - 1;
    let fraction = (log_e - log_energy_kev[lo]) / (log_energy_kev[hi] - log_energy_kev[lo]);
    let log_s = log_stopping[lo] + fraction * (log_stopping[hi] - log_stopping[lo]);
    -log_s.exp()
}

/// Specialization of archived `energy_bracket.rs` for SBETHE's left search.
/// Endpoint clamps in the caller guarantee the first node is below the query
/// and the last node is at or above it.
#[inline]
fn hinted_lower_bracket(nodes: &[f64], query: f64, hint: usize) -> usize {
    let (mut lo, mut hi) = (0, nodes.len() - 1);
    if hint < hi {
        if hint == 0 || nodes[hint] < query {
            lo = hint;
            if nodes[hint + 1] < query {
                lo += 1;
            } else {
                hi = hint + 1;
            }
        } else {
            hi = hint;
            if nodes[hint - 1] < query {
                lo = hint - 1;
            }
        }
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if nodes[mid] < query {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Interpolation of a packed SBETHE layer (`_dEds_sbethe_packed_scalar`).
///
/// The tables are row-major with a shared `width`. Returns `None` for an
/// out-of-bounds row or a count outside `1..=width`.
#[must_use]
pub fn sbethe_packed(
    log_energy_kev: &[f64],
    log_stopping: &[f64],
    width: usize,
    row: usize,
    count: usize,
    e_kev: f64,
) -> Option<f64> {
    if count == 0 {
        return None;
    }
    Some(sbethe(
        packed_row(log_energy_kev, width, row, count)?,
        packed_row(log_stopping, width, row, count)?,
        e_kev,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln2_is_the_python_literal() {
        assert_eq!(LN2.to_bits(), 0x3FE6_2E42_FEFA_39EF);
    }

    #[test]
    fn stopping_is_negative_and_continuous_at_crossover() {
        // Carbon-like element: J = 0.078 keV, Z = 6, n = 0.113 / Angstrom^3.
        let (j, z, n) = (0.078, 6.0_f64, 0.113);
        let k = 0.731 + 0.0688 * z.log10();
        let coeff = n / 0.602_214_076 * z;
        // Bisection for the crossover, as `_bs_joy_luo_crossover_keV` does.
        let diff = |e: f64| {
            joy_luo_compound(&[j], &[k], &[coeff], e) - bethe_compound(&[j], &[coeff], 0.0, e)
        };
        let (mut lo, mut hi) = (2.0 * j, 300.0);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if diff(lo) * diff(mid) <= 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let e_cross = 0.5 * (lo + hi);
        let below = spliced_compound(
            &[j],
            &[k],
            &[coeff],
            &[e_cross],
            0.0,
            e_cross * (1.0 - 1e-12),
        );
        let above = spliced_compound(&[j], &[k], &[coeff], &[e_cross], 0.0, e_cross);
        assert!(below < 0.0 && above < 0.0);
        assert!(((below - above) / above).abs() < 1e-9);
    }

    #[test]
    fn sbethe_returns_nodes_exactly() {
        let log_e = [0.0_f64, 2.0_f64.ln(), 4.0_f64.ln()];
        let log_s = [-1.0_f64, -2.0, -2.5];
        assert_eq!(
            sbethe(&log_e, &log_s, 2.0).to_bits(),
            (-(-2.0_f64).exp()).to_bits()
        );
        assert_eq!(
            sbethe(&log_e, &log_s, 0.5).to_bits(),
            (-(-1.0_f64).exp()).to_bits()
        );
        assert_eq!(
            sbethe(&log_e, &log_s, 100.0).to_bits(),
            (-(-2.5_f64).exp()).to_bits()
        );
        assert!(sbethe(&log_e, &log_s, f64::NAN).is_nan());
    }

    #[test]
    fn sbethe_hints_preserve_left_brackets_on_repeated_nodes() {
        // Adapted from the archive's adversarial energy_bracket fixture.
        let log_e = [0.0, 0.0, 1.0, 1.0, 1.0, 2.0, 2.0];
        let log_s = [-1.0, -1.1, -2.0, -2.1, -2.2, -3.0, -3.1];
        for log_query in [0.1_f64, 0.5, 1.0, 1.5, 1.9] {
            let energy = log_query.exp();
            for initial in (0..log_e.len()).chain([usize::MAX]) {
                let mut hint = initial;
                let rate = sbethe_with_hint(&log_e, &log_s, energy, Some(&mut hint));
                assert_eq!(rate.to_bits(), sbethe(&log_e, &log_s, energy).to_bits());
                assert_eq!(hint + 1, log_e.partition_point(|&node| node < energy.ln()));
            }
        }
    }
}
