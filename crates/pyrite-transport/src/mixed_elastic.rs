//! Mixed (class II) elastic scattering kernels with a random hinge
//! (`montecarlo/transport/mixed_elastic.py`).
//!
//! Line-for-line port of the module's `@njit` kernels: every expression keeps
//! the Python operation order and grouping, and Python's `min`/`max` keep
//! their first-argument-on-ties semantics via
//! [`crate::radiative::py_min`] / [`crate::radiative::py_max`]. The energy
//! bracket reuses [`crate::scattering::elsepa_bracket`] and the log-grid
//! fraction [`crate::hard_inelastic::log_grid_frac`]; table lookups return
//! `None` where the Python would raise `IndexError`.

use std::f64::consts::PI;

use pyrite_rng::counter::stream_uniform;

use crate::core_geometry::rotate_direction_scalar;
use crate::hard_inelastic::log_grid_frac;
use crate::radiative::{py_max, py_min};
use crate::scattering::elsepa_bracket;

/// `MIXED_MAX_STEP_HARD_MFP`: PENELOPE's limit on a step, in hard mean free
/// paths (Sec. 4.4).
pub const MIXED_MAX_STEP_HARD_MFP: f64 = 4.0;
/// `MIXED_MAX_STEP_LAYER_FRACTION`: default step limit as a fraction of the
/// layer thickness (#894).
pub const MIXED_MAX_STEP_LAYER_FRACTION: f64 = 0.01;
/// `MIXED_STEP_LOSS_MARGIN`: energy window of a step's hazard bounds, as a
/// multiple of ``C2``.
pub const MIXED_STEP_LOSS_MARGIN: f64 = 1.5;
/// `STEP_END_LIMIT`: a mixed step ends in a limit.
pub const STEP_END_LIMIT: i64 = 0;
/// `STEP_END_ELASTIC`: a mixed step ends in an elastic proposal.
pub const STEP_END_ELASTIC: i64 = 1;
/// `STEP_END_INELASTIC`: a mixed step ends in an inelastic proposal.
pub const STEP_END_INELASTIC: i64 = 2;
/// `STEP_END_RADIATIVE`: a mixed step ends in a radiative proposal.
pub const STEP_END_RADIATIVE: i64 = 3;
/// `MIX_STATE_WORDS`: doubles per history in the CUDA kernel's `mix_state`.
pub const MIX_STATE_WORDS: usize = 7;
/// `_GAUSS_NODES`: `np.polynomial.legendre.leggauss(6)` nodes.
pub const GAUSS_NODES: [f64; 6] = [
    -0.932_469_514_203_152,
    -0.661_209_386_466_264_5,
    -0.238_619_186_083_196_9,
    0.238_619_186_083_196_9,
    0.661_209_386_466_264_5,
    0.932_469_514_203_152,
];
/// `_GAUSS_WEIGHTS`: `np.polynomial.legendre.leggauss(6)` weights.
pub const GAUSS_WEIGHTS: [f64; 6] = [
    0.171_324_492_379_170_38,
    0.360_761_573_048_138_7,
    0.467_913_934_572_691_04,
    0.467_913_934_572_691_04,
    0.360_761_573_048_138_7,
    0.171_324_492_379_170_38,
];

// Constants imported from `pyrite/_mixed_elastic_policy.py`.
/// `MIXED_ELASTIC_MODEL`: case identity of the scheme.
pub const MIXED_ELASTIC_MODEL: &str = "penelope-random-hinge.v3";
/// `MIXED_PARAMETER_MAX`: PENELOPE's accepted range of C1 and C2.
pub const MIXED_PARAMETER_MAX: f64 = 0.2;
/// `MIXED_DEFAULT_C1`: default mean soft deflection bound per hard step.
pub const MIXED_DEFAULT_C1: f64 = 0.05;
/// `MIXED_DEFAULT_C2`: default mean fractional soft energy loss per step.
pub const MIXED_DEFAULT_C2: f64 = 0.05;
/// `MIXED_URBAN_REFUSAL`: the Urban-straggling refusal message.
pub const MIXED_URBAN_REFUSAL: &str = "transport_mode='mixed' does not support Urban straggling yet; use inelastic_model='shell-soft-hard' or turn straggling off";
/// `MIXED_CXR_REFUSAL`: the CXR line-spectrum refusal message.
pub const MIXED_CXR_REFUSAL: &str = "transport_mode='mixed' does not support CXR line spectra: the mixed step cap sets the finite-time line width (#990); use transport_mode='single-scattering', or simulate_trajectories for transport-only mixed runs";

/// Element slot ``(start, length)`` of layer `l`, element `i_el` of the
/// row-major ``n_layers x n_el`` `start`/`length` tables.
fn element_slot(
    start: &[i64],
    length: &[i64],
    l: usize,
    n_el: usize,
    i_el: usize,
) -> Option<(usize, usize)> {
    let idx = l.checked_mul(n_el)?.checked_add(i_el)?;
    let s = usize::try_from(*start.get(idx)?).ok()?;
    let n = usize::try_from(*length.get(idx)?).ok()?;
    Some((s, n))
}

/// Macroscopic hard elastic cross section [1/cm] of one element
/// (`mixed_elastic._mixed_hard_rate_scalar`).
///
/// Validation: mixed-elastic-split
#[must_use]
pub fn mixed_hard_rate_scalar(
    e_kev: f64,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    hard_fraction: &[f64],
    start: usize,
    length: usize,
) -> Option<f64> {
    let (row, f) = elsepa_bracket((e_kev * 1e3).ln(), log_e_flat, start, length)?;
    let rate0 = *log_rate_flat.get(row)?;
    let rate1 = *log_rate_flat.get(row + 1)?;
    let rate = (rate0 + f * (rate1 - rate0)).exp();
    Some(rate * hard_fraction.get(row)?)
}

/// Upper bound [1/cm] of one element's hard rate on ``[E_low, E_high]``
/// (`mixed_elastic._hard_rate_bound_scalar`).
///
/// Validation: mixed-elastic-split
#[must_use]
pub fn hard_rate_bound_scalar(
    e_low: f64,
    e_high: f64,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    hard_fraction: &[f64],
    start: usize,
    length: usize,
) -> Option<f64> {
    let mut bound = py_max(
        mixed_hard_rate_scalar(
            e_low,
            log_e_flat,
            log_rate_flat,
            hard_fraction,
            start,
            length,
        )?,
        mixed_hard_rate_scalar(
            e_high,
            log_e_flat,
            log_rate_flat,
            hard_fraction,
            start,
            length,
        )?,
    );
    let (row_low, _) = elsepa_bracket((e_low * 1e3).ln(), log_e_flat, start, length)?;
    let (row_high, _) = elsepa_bracket((e_high * 1e3).ln(), log_e_flat, start, length)?;
    for node in (row_low + 1)..=row_high {
        let rate = log_rate_flat.get(node)?.exp()
            * py_max(*hard_fraction.get(node - 1)?, *hard_fraction.get(node)?);
        if rate > bound {
            bound = rate;
        }
    }
    Some(bound)
}

/// Upper bound [1/cm] of a layer's hard elastic rate; element bounds add
/// (`mixed_elastic._layer_hard_rate_bound`). `start`/`length` are the
/// row-major ``n_layers x n_el`` tables.
///
/// Validation: mixed-elastic-split
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn layer_hard_rate_bound(
    e_low: f64,
    e_high: f64,
    l: usize,
    n_el: usize,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    hard_fraction: &[f64],
    start: &[i64],
    length: &[i64],
) -> Option<f64> {
    let mut bound = 0.0;
    for i_el in 0..n_el {
        let (s, n) = element_slot(start, length, l, n_el, i_el)?;
        bound += hard_rate_bound_scalar(
            e_low,
            e_high,
            log_e_flat,
            log_rate_flat,
            hard_fraction,
            s,
            n,
        )?;
    }
    Some(bound)
}

/// Upper bound of a rate linear between the knots of `log_grid`
/// (`mixed_elastic._grid_rate_bound`).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn grid_rate_bound(
    rate: &[f64],
    log_grid: &[f64],
    n: usize,
    log_low: f64,
    log_high: f64,
) -> Option<f64> {
    let (low, frac_low) = log_grid_frac(log_grid, n, log_low)?;
    let (high, frac_high) = log_grid_frac(log_grid, n, log_high)?;
    let rate_low = *rate.get(low)?;
    let rate_low_hi = *rate.get(low + 1)?;
    let rate_high = *rate.get(high)?;
    let rate_high_hi = *rate.get(high + 1)?;
    let mut bound = py_max(
        rate_low + frac_low * (rate_low_hi - rate_low),
        rate_high + frac_high * (rate_high_hi - rate_high),
    );
    for knot in (low + 1)..=high {
        let value = *rate.get(knot)?;
        if value > bound {
            bound = value;
        }
    }
    Some(bound)
}

/// Element whose true hard rate at `e_kev` holds `target`; -1 rejects
/// (`mixed_elastic._mixed_hard_element`).
///
/// Validation: mixed-elastic-split
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mixed_hard_element(
    target: f64,
    e_kev: f64,
    l: usize,
    n_el: usize,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    hard_fraction: &[f64],
    start: &[i64],
    length: &[i64],
) -> Option<i64> {
    let mut cumulative = 0.0;
    for i_el in 0..n_el {
        let (s, n) = element_slot(start, length, l, n_el, i_el)?;
        cumulative +=
            mixed_hard_rate_scalar(e_kev, log_e_flat, log_rate_flat, hard_fraction, s, n)?;
        if target < cumulative {
            return Some(i_el as i64);
        }
    }
    Some(-1)
}

/// Step length [Angstrom] and what ends it, from each clock's proposal
/// distance (`mixed_elastic._plan_mixed_step`). `bounds` holds the elastic
/// [1/cm], inelastic and radiative [1/Angstrom] rate bounds. Returns
/// ``(length, end)``.
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn plan_mixed_step(
    elastic: f64,
    inelastic: f64,
    radiative: f64,
    bounds: &[f64],
    limit: f64,
) -> Option<(f64, i64)> {
    let (mut length, mut end) = (elastic, STEP_END_ELASTIC);
    if inelastic < length {
        length = inelastic;
        end = STEP_END_INELASTIC;
    }
    if radiative < length {
        length = radiative;
        end = STEP_END_RADIATIVE;
    }
    let hard_total = *bounds.first()? + (bounds.get(1)? + bounds.get(2)?) * 1e8;
    let cap = py_min(limit, MIXED_MAX_STEP_HARD_MFP * 1e8 / hard_total);
    if cap < length {
        return Some((cap, STEP_END_LIMIT));
    }
    Some((length, end))
}

/// Map a uniform onto the hard part ``(xi_c, 1)`` of the angular quantile
/// (`mixed_elastic._mixed_hard_quantile_scalar`).
///
/// Validation: mixed-elastic-split
#[must_use]
pub fn mixed_hard_quantile_scalar(
    u: f64,
    e_kev: f64,
    log_e_flat: &[f64],
    hard_fraction: &[f64],
    start: usize,
    length: usize,
) -> Option<f64> {
    let (row, _) = elsepa_bracket((e_kev * 1e3).ln(), log_e_flat, start, length)?;
    Some(1.0 - hard_fraction.get(row)? * (1.0 - u))
}

/// Inverse soft transport mean free paths ``(1/lam1, 1/lam2)`` [1/cm] of one
/// element (`mixed_elastic._mixed_soft_rates_scalar`).
///
/// Validation: mixed-elastic-soft-moments
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn mixed_soft_rates_scalar(
    e_kev: f64,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    t1_lo: &[f64],
    t1_hi: &[f64],
    t2_lo: &[f64],
    t2_cross: &[f64],
    t2_hi: &[f64],
    start: usize,
    length: usize,
) -> Option<(f64, f64)> {
    let (row, f) = elsepa_bracket((e_kev * 1e3).ln(), log_e_flat, start, length)?;
    let rate0 = *log_rate_flat.get(row)?;
    let rate1 = *log_rate_flat.get(row + 1)?;
    let rate = (rate0 + f * (rate1 - rate0)).exp();
    let g = 1.0 - f;
    let t1 = g * t1_lo.get(row)? + f * t1_hi.get(row)?;
    let t2 = g * g * t2_lo.get(row)? + 2.0 * f * g * t2_cross.get(row)? + f * f * t2_hi.get(row)?;
    Some((2.0 * rate * t1, 6.0 * rate * (t1 - t2)))
}

/// ``(<mu>, <mu^2>)`` of the soft deflection over a step, PENELOPE-2024
/// Eqs. (4.28)-(4.29) (`mixed_elastic._hinge_moments`).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn hinge_moments(step_cm: f64, soft1_per_cm: f64, soft2_per_cm: f64) -> (f64, f64) {
    let first = -0.5 * (-step_cm * soft1_per_cm).exp_m1();
    let second = first + (-step_cm * soft2_per_cm).exp_m1() / 6.0;
    (first, second)
}

/// Two-box artificial soft distribution, PENELOPE-2024 Eqs. (4.30)-(4.32)
/// (`mixed_elastic._sample_hinge_mu`).
///
/// Validation: mixed-elastic-hinge
#[must_use]
pub fn sample_hinge_mu(first: f64, mut second: f64, u: f64) -> f64 {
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
    if u < a {
        return mu_0 * u / a;
    }
    mu_0 + (1.0 - mu_0) * (u - a) / (1.0 - a)
}

/// Soft inverse transport paths of a layer [1/cm]; element rates add
/// (`mixed_elastic._layer_soft_rates`). `tables` is the module's
/// ``(hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)`` tuple.
///
/// Validation: mixed-elastic-soft-moments
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn layer_soft_rates(
    e_kev: f64,
    l: usize,
    n_el: usize,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    start: &[i64],
    length: &[i64],
    tables: [&[f64]; 6],
) -> Option<(f64, f64)> {
    let [_, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi] = tables;
    let mut soft_1 = 0.0;
    let mut soft_2 = 0.0;
    for i_el in 0..n_el {
        let (s, n) = element_slot(start, length, l, n_el, i_el)?;
        let (rate_1, rate_2) = mixed_soft_rates_scalar(
            e_kev,
            log_e_flat,
            log_rate_flat,
            t1_lo,
            t1_hi,
            t2_lo,
            t2_cross,
            t2_hi,
            s,
            n,
        )?;
        soft_1 += rate_1;
        soft_2 += rate_2;
    }
    Some((soft_1, soft_2))
}

/// Direction after the hinge, from two draws at `draw` on the stream `key`
/// (`mixed_elastic._hinge_direction`). `tables` is the module's
/// ``(hard_fraction, t1_lo, t1_hi, t2_lo, t2_cross, t2_hi)`` tuple.
///
/// Validation: mixed-elastic-hinge
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn hinge_direction(
    dx: f64,
    dy: f64,
    dz: f64,
    step_ang: f64,
    e_kev: f64,
    l: usize,
    n_el: usize,
    log_e_flat: &[f64],
    log_rate_flat: &[f64],
    start: &[i64],
    length: &[i64],
    tables: [&[f64]; 6],
    key: u64,
    draw: u64,
) -> Option<(f64, f64, f64)> {
    let (soft_1, soft_2) = layer_soft_rates(
        e_kev,
        l,
        n_el,
        log_e_flat,
        log_rate_flat,
        start,
        length,
        tables,
    )?;
    let (first, second) = hinge_moments(step_ang * 1e-8, soft_1, soft_2);
    let mu = sample_hinge_mu(first, second, stream_uniform(key, draw));
    let phi = 2.0 * PI * stream_uniform(key, draw.wrapping_add(1));
    Some(rotate_direction_scalar(dx, dy, dz, 1.0 - 2.0 * mu, phi))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_bit_patterns() {
        assert_eq!(MIXED_MAX_STEP_HARD_MFP.to_bits(), 0x4010_0000_0000_0000);
        assert_eq!(
            MIXED_MAX_STEP_LAYER_FRACTION.to_bits(),
            0x3F84_7AE1_47AE_147B
        );
        assert_eq!(MIXED_STEP_LOSS_MARGIN.to_bits(), 0x3FF8_0000_0000_0000);
        assert_eq!(STEP_END_LIMIT, 0);
        assert_eq!(STEP_END_ELASTIC, 1);
        assert_eq!(STEP_END_INELASTIC, 2);
        assert_eq!(STEP_END_RADIATIVE, 3);
        assert_eq!(MIX_STATE_WORDS, 7);
        let nodes_bits: Vec<u64> = GAUSS_NODES.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            nodes_bits,
            [
                0xBFED_D6CA_4E80_A01E,
                0xBFE5_28A0_9655_C95E,
                0xBFCE_8B12_D036_75C5,
                0x3FCE_8B12_D036_75C5,
                0x3FE5_28A0_9655_C95E,
                0x3FED_D6CA_4E80_A01E,
            ]
        );
        let weights_bits: Vec<u64> = GAUSS_WEIGHTS.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            weights_bits,
            [
                0x3FC5_EDF6_01E2_DBF9,
                0x3FD7_16B7_B579_4C1E,
                0x3FDD_F24D_4995_45E8,
                0x3FDD_F24D_4995_45E8,
                0x3FD7_16B7_B579_4C1E,
                0x3FC5_EDF6_01E2_DBF9,
            ]
        );
        // Constants pinned from `pyrite/_mixed_elastic_policy.py`.
        assert_eq!(MIXED_ELASTIC_MODEL, "penelope-random-hinge.v3");
        assert_eq!(MIXED_PARAMETER_MAX.to_bits(), 0x3FC9_9999_9999_999A);
        assert_eq!(MIXED_DEFAULT_C1.to_bits(), 0x3FA9_9999_9999_999A);
        assert_eq!(MIXED_DEFAULT_C2.to_bits(), 0x3FA9_9999_9999_999A);
        assert!(MIXED_URBAN_REFUSAL.starts_with("transport_mode='mixed'"));
        assert!(MIXED_CXR_REFUSAL.contains("CXR line spectra"));
    }

    #[test]
    fn plan_mixed_step_ends() {
        // Small rate bounds: the 4-hard-mfp cap is far away, proposals win.
        let small = [2.0e-9, 3.0e-9, 5.0e-9];
        assert_eq!(
            plan_mixed_step(10.0, 20.0, 30.0, &small, 1.0e9),
            Some((10.0, STEP_END_ELASTIC))
        );
        assert_eq!(
            plan_mixed_step(20.0, 10.0, 30.0, &small, 1.0e9),
            Some((10.0, STEP_END_INELASTIC))
        );
        assert_eq!(
            plan_mixed_step(20.0, 30.0, 10.0, &small, 1.0e9),
            Some((10.0, STEP_END_RADIATIVE))
        );
        // Large rate bounds: the cap wins when strictly shorter than every proposal.
        let bounds = [2.0, 3.0, 5.0];
        let hard_total = 2.0 + (3.0 + 5.0) * 1e8;
        let cap = 4.0 * 1e8 / hard_total;
        assert_eq!(
            plan_mixed_step(1.0e9, 1.0e9, 1.0e9, &bounds, 1.0e12),
            Some((cap, STEP_END_LIMIT))
        );
        // A proposal strictly shorter than the cap still wins.
        assert_eq!(
            plan_mixed_step(0.1, 20.0, 30.0, &bounds, 1.0e12),
            Some((0.1, STEP_END_ELASTIC))
        );
        assert!(plan_mixed_step(10.0, 20.0, 30.0, &[2.0, 3.0], 1.0).is_none());
    }

    #[test]
    fn sample_hinge_mu_two_box() {
        assert_eq!(sample_hinge_mu(0.0, 1.0, 0.5), 0.0);
        assert_eq!(sample_hinge_mu(-1.0, 1.0, 0.5), 0.0);
        // first = 0.25, second = 0.1: mu_0 = (0.5 - 0.3)/(1 - 0.5) = 0.4,
        // a = 1 - 0.5 + 0.4 = 0.9.
        let first = 0.25;
        let second = 0.1;
        let mu_0 = (2.0 * first - 3.0 * second) / (1.0 - 2.0 * first);
        let a = 1.0 - 2.0 * first + mu_0;
        assert!((sample_hinge_mu(first, second, 0.0) - 0.0).abs() < 1e-15);
        assert_eq!(sample_hinge_mu(first, second, a), mu_0);
        assert_eq!(sample_hinge_mu(first, second, 1.0), 1.0);
        // Negative second is clamped to zero.
        assert_eq!(
            sample_hinge_mu(0.25, -0.5, 0.3),
            sample_hinge_mu(0.25, 0.0, 0.3)
        );
    }
}
