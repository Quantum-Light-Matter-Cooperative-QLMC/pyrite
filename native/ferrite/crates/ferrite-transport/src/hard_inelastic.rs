//! Source: Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Hard-inelastic (shell soft/hard) collision kernels
//! (`montecarlo/transport/hard_inelastic.py`).
//!
//! Line-for-line port of the module's `@njit` kernels: every expression keeps
//! the Python operation order and grouping, `x ** 2` / `x ** 3` are unrolled
//! the way Numba's `static_power_impl` unrolls them (`x * x`, `x * (x * x)`),
//! and Python's `min`/`max` keep their first-argument-on-ties semantics via
//! [`crate::radiative::py_min`] / [`crate::radiative::py_max`]. Table lookups
//! return `None` where the Python would raise `IndexError`.

use std::f64::consts::PI;

use ferrite_rng::counter::{splitmix64, stream_key, stream_uniform};

use crate::geometry::rotate;
use crate::radiative::{py_max, py_min};

/// `_MC2_EV = m_e * c * c / e` (scipy.constants), electron rest energy [eV].
pub const MC2_EV: f64 = 510_998.950_691_753_2;
/// `_HARD_STREAM_SALT`: re-hash salt of the per-electron hard-event stream.
pub const HARD_STREAM_SALT: u64 = 0x3C6E_F372_FE94_F82B;
/// `_TRUNCATED_GAUSSIAN_WIDTH`: PENELOPE-2024 Eq. 4.59 truncation factor.
pub const TRUNCATED_GAUSSIAN_WIDTH: f64 = 1.015_387;
/// `_BISECTION_STEPS`: step cap of the bisection CDF inversion.
pub const BISECTION_STEPS: usize = 200;
/// `_NEWTON_STEPS`: step cap of the safeguarded Newton inversion.
pub const NEWTON_STEPS: usize = 200;
/// `_NEWTON_RTOL = 2.0**-50`: relative step size at round-off.
pub const NEWTON_RTOL: f64 = 8.881_784_197_001_252e-16;
/// `POSITRON_BRANCH_OFFSET`: positron-tagged branch codes start here (#276).
pub const POSITRON_BRANCH_OFFSET: i64 = 3;
/// `INELASTIC_MODELS`: the accepted `inelastic_model` values.
pub const INELASTIC_MODELS: [&str; 2] = ["continuous", "shell-soft-hard"];

/// `x ** 2` as Numba's `static_power_impl` unrolls it: `1.0 * (x * x)`.
#[inline]
fn pow2(x: f64) -> f64 {
    x * x
}

/// `x ** 3` as Numba's `static_power_impl` unrolls it: `x * (x * x)`.
#[inline]
fn pow3(x: f64) -> f64 {
    x * (x * x)
}

/// `numpy.mod` for float64 scalars: `fmod`, then adjusted to the divisor's sign.
#[inline]
fn np_mod(x: f64, y: f64) -> f64 {
    let mut m = x % y;
    if m != 0.0 {
        if (y < 0.0) != (m < 0.0) {
            m += y;
        }
    } else {
        m = 0.0_f64.copysign(y);
    }
    m
}

/// Python `not (a > b)`: true unless `a > b` holds, NaN included.
#[inline]
fn not_gt(a: f64, b: f64) -> bool {
    !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Greater))
}

/// Python `not (a < b)`: true unless `a < b` holds, NaN included.
#[inline]
fn not_lt(a: f64, b: f64) -> bool {
    !matches!(a.partial_cmp(&b), Some(std::cmp::Ordering::Less))
}

/// Per-electron hard-event stream key (`hard_inelastic._hard_stream_key_scalar`).
#[inline]
#[must_use]
pub const fn hard_stream_key_scalar(stream_key: u64) -> u64 {
    splitmix64(stream_key ^ HARD_STREAM_SALT)
}

/// Host twin of `hard_stream_key_scalar` over explicit stream keys
/// (`hard_inelastic.hard_keys_from_stream_keys`).
#[must_use]
pub fn hard_keys_from_stream_keys(keys: &[u64]) -> Vec<u64> {
    keys.iter()
        .map(|&key| hard_stream_key_scalar(key))
        .collect()
}

/// Host twin over electrons `[start, start + n)` (`hard_inelastic.hard_stream_keys`).
/// Returns `None` when `start + n` overflows uint64.
#[must_use]
pub fn hard_stream_keys(seed: u64, n: u64, start: u64) -> Option<Vec<u64>> {
    let end = start.checked_add(n)?;
    Some(
        (start..end)
            .map(|e| hard_stream_key_scalar(stream_key(seed, e)))
            .collect(),
    )
}

/// Lower node and fraction of `log_e` on a sorted, possibly uneven grid
/// (`hard_inelastic._log_grid_frac`). Returns `None` when `n` is not a valid
/// grid size for `log_grid` (the Python would index out of range).
#[must_use]
pub fn log_grid_frac(log_grid: &[f64], n: usize, log_e: f64) -> Option<(usize, f64)> {
    log_grid_frac_hinted(log_grid, n, log_e, None)
}

#[inline]
pub(crate) fn log_grid_frac_hinted(
    log_grid: &[f64],
    n: usize,
    log_e: f64,
    hint: Option<&mut usize>,
) -> Option<(usize, f64)> {
    if n < 2 || n > log_grid.len() {
        return None;
    }
    if log_e <= log_grid[0] {
        return Some((0, 0.0));
    }
    if log_e >= log_grid[n - 1] {
        return Some((n - 2, 1.0));
    }
    let lo = crate::energy_bracket::bracket::<true>(&log_grid[..n], log_e, hint);
    let hi = lo + 1;
    Some((lo, (log_e - log_grid[lo]) / (log_grid[hi] - log_grid[lo])))
}

/// Unnormalized ``int_lower^w p_dis(W)/W dW`` of the triangle ``p_dis``
/// (`hard_inelastic._triangle_cdf`).
#[must_use]
pub fn triangle_cdf(peak_end: f64, lower: f64, w: f64) -> f64 {
    peak_end * (w / lower).ln() - (w - lower)
}

/// ``J_0^(-)`` antiderivative of ``F^(-)(E', W)/W^2``
/// (`hard_inelastic._moller_j0`).
#[must_use]
pub fn moller_j0(energy_ev: f64, prime_ev: f64, w: f64) -> f64 {
    let a = pow2(energy_ev / (energy_ev + MC2_EV));
    let rest = prime_ev - w;
    -1.0 / w + 1.0 / rest + (1.0 - a) / prime_ev * (rest / w).ln() + a * w / pow2(prime_ev)
}

/// ``J_0^(+)`` antiderivative of ``F^(+)(E, W)/W^2``, PENELOPE-2024 Eq. 3.112
/// (`hard_inelastic._bhabha_j0`).
///
/// Validation: bhabha-close
#[must_use]
pub fn bhabha_j0(energy_ev: f64, w: f64) -> f64 {
    let gamma = 1.0 + energy_ev / MC2_EV;
    let g = pow2((gamma - 1.0) / gamma);
    let gp1 = gamma + 1.0;
    let b1 = (gamma - 1.0) / (gamma * gamma * gp1) * (2.0 * gp1 * gp1 - 1.0);
    let b2 = g * (3.0 * gp1 * gp1 + 1.0) / (gp1 * gp1);
    let b3 = g * 2.0 * gamma * (gamma - 1.0) / (gp1 * gp1);
    let b4 = g * pow2(gamma - 1.0) / (gp1 * gp1);
    let x = w / energy_ev;
    -1.0 / w + (-b1 * w.ln() + b2 * x - b3 * x * x / 2.0 + b4 * pow3(x) / 3.0) / energy_ev
}

/// ``(branch in 0..2, positron)`` from a possibly positron-tagged branch code
/// (`hard_inelastic._split_branch`).
///
/// Validation: bhabha-close
#[must_use]
pub fn split_branch(branch: i64) -> (i64, bool) {
    if branch >= POSITRON_BRANCH_OFFSET {
        (branch - POSITRON_BRANCH_OFFSET, true)
    } else {
        (branch, false)
    }
}

/// ``(lower, upper, peak_end)`` of one channel's hard loss interval [eV]
/// (`hard_inelastic._hard_loss_bounds`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
#[must_use]
pub fn hard_loss_bounds(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
) -> (f64, f64, f64) {
    let (branch, positron) = split_branch(branch);
    let w_max = if positron {
        energy_ev
    } else {
        0.5 * (energy_ev + ionization_ev)
    };
    if branch == 2 {
        let base = if ionization_ev > 0.0 {
            ionization_ev
        } else {
            resonance_ev
        };
        return (py_max(base, cutoff_ev), w_max, 0.0);
    }
    if ionization_ev == 0.0 {
        return (resonance_ev, resonance_ev, 0.0);
    }
    let mut peak_end = 3.0 * resonance_ev - 2.0 * ionization_ev;
    if energy_ev <= peak_end {
        peak_end = energy_ev;
    }
    let upper = py_min(peak_end, w_max);
    (py_max(ionization_ev, cutoff_ev), upper, peak_end)
}

/// ``(J(w), J'(w))`` of a hard loss law (`hard_inelastic._hard_cdf_density`):
/// kind 0 distant triangle, 1 Moller, 2 Bhabha.
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
#[must_use]
pub fn hard_cdf_density(
    kind: i64,
    energy_ev: f64,
    prime_ev: f64,
    peak_end: f64,
    lower: f64,
    w: f64,
) -> (f64, f64) {
    if kind == 1 {
        let a = pow2(energy_ev / (energy_ev + MC2_EV));
        let rest = prime_ev - w;
        let c1 = (1.0 - a) / prime_ev;
        let value = -1.0 / w + 1.0 / rest + c1 * (rest / w).ln() + a * w / pow2(prime_ev);
        let density = 1.0 / (w * w) + 1.0 / (rest * rest) - c1 * (1.0 / rest + 1.0 / w);
        return (value, density + a / pow2(prime_ev));
    }
    if kind == 2 {
        let gamma = 1.0 + energy_ev / MC2_EV;
        let g = pow2((gamma - 1.0) / gamma);
        let gp1 = gamma + 1.0;
        let b1 = (gamma - 1.0) / (gamma * gamma * gp1) * (2.0 * gp1 * gp1 - 1.0);
        let b2 = g * (3.0 * gp1 * gp1 + 1.0) / (gp1 * gp1);
        let b3 = g * 2.0 * gamma * (gamma - 1.0) / (gp1 * gp1);
        let b4 = g * pow2(gamma - 1.0) / (gp1 * gp1);
        let x = w / energy_ev;
        let series = -b1 * w.ln() + b2 * x - b3 * x * x / 2.0 + b4 * pow3(x) / 3.0;
        let slope = -b1 / w + (b2 - b3 * x + b4 * x * x) / energy_ev;
        return (
            -1.0 / w + series / energy_ev,
            1.0 / (w * w) + slope / energy_ev,
        );
    }
    (
        peak_end * (w / lower).ln() - (w - lower),
        peak_end / w - 1.0,
    )
}

/// Invert one channel's restricted hard loss CDF at uniform `u` [eV], by
/// safeguarded Newton iteration (`hard_inelastic._sample_hard_transfer_eV`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
///
/// Validation: shell-soft-hard-transport
#[must_use]
pub fn sample_hard_transfer_ev(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
    u: f64,
) -> f64 {
    let (lower, upper, peak_end) =
        hard_loss_bounds(energy_ev, ionization_ev, resonance_ev, branch, cutoff_ev);
    let (branch, positron) = split_branch(branch);
    if branch != 2 && ionization_ev == 0.0 {
        return resonance_ev;
    }
    if not_gt(upper, lower) {
        return lower;
    }
    let prime = energy_ev + ionization_ev;
    let kind = if branch == 2 {
        if positron { 2 } else { 1 }
    } else {
        0
    };
    let (base, base_density) = hard_cdf_density(kind, energy_ev, prime, peak_end, lower, lower);
    let (top, _) = hard_cdf_density(kind, energy_ev, prime, peak_end, lower, upper);
    let target = u * (top - base);
    if not_gt(target, 0.0) {
        return lower;
    }
    // Initial guess: the leading -1/W term for close losses, one Newton step
    // from the lower bound for distant ones.
    let mut w = lower + target / base_density;
    if kind != 0 {
        let inverse = 1.0 / lower - target;
        w = if inverse > 0.0 { 1.0 / inverse } else { upper };
    }
    let (mut lo, mut hi) = (lower, upper);
    if not_gt(w, lo) || not_lt(w, hi) {
        w = 0.5 * (lo + hi);
    }
    for _ in 0..NEWTON_STEPS {
        let (value, density) = hard_cdf_density(kind, energy_ev, prime, peak_end, lower, w);
        let residual = value - base - target;
        if residual == 0.0 {
            return w;
        }
        if residual < 0.0 {
            lo = w;
        } else {
            hi = w;
        }
        let mut w_next = w - residual / density;
        if not_gt(w_next, lo) || not_lt(w_next, hi) {
            w_next = 0.5 * (lo + hi);
        }
        if (w_next - w).abs() <= NEWTON_RTOL * w || not_gt(w_next, lo) || not_lt(w_next, hi) {
            return w_next;
        }
        w = w_next;
    }
    w
}

/// Pre-#916 bisection inversion of one channel's restricted hard loss CDF
/// (`hard_inelastic._sample_hard_transfer_eV_bisection`).
///
/// Validation: penelope-shell-hard-loss-sampling, bhabha-close
///
/// Validation: shell-soft-hard-transport
#[must_use]
pub fn sample_hard_transfer_ev_bisection(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    cutoff_ev: f64,
    u: f64,
) -> f64 {
    let (lower, upper, peak_end) =
        hard_loss_bounds(energy_ev, ionization_ev, resonance_ev, branch, cutoff_ev);
    let (branch, positron) = split_branch(branch);
    if branch != 2 && ionization_ev == 0.0 {
        return resonance_ev;
    }
    if not_gt(upper, lower) {
        return lower;
    }
    let prime = energy_ev + ionization_ev;
    let (base, target) = if branch == 2 && positron {
        let base = bhabha_j0(energy_ev, lower);
        (base, u * (bhabha_j0(energy_ev, upper) - base))
    } else if branch == 2 {
        let base = moller_j0(energy_ev, prime, lower);
        (base, u * (moller_j0(energy_ev, prime, upper) - base))
    } else {
        (0.0, u * triangle_cdf(peak_end, lower, upper))
    };
    let (mut lo, mut hi) = (lower, upper);
    for _ in 0..BISECTION_STEPS {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        let value = if branch == 2 && positron {
            bhabha_j0(energy_ev, mid) - base
        } else if branch == 2 {
            moller_j0(energy_ev, prime, mid) - base
        } else {
            triangle_cdf(peak_end, lower, mid)
        };
        if value < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Scalar ``q_min`` [eV²] of a transfer (Geant4 PRM Penelope Eq. 127,
/// `hard_inelastic._qmin_ev_scalar`).
#[must_use]
pub fn qmin_ev_scalar(energy_ev: f64, transfer_ev: f64) -> f64 {
    let p0 = (energy_ev * (energy_ev + 2.0 * MC2_EV)).sqrt();
    let remaining = energy_ev - transfer_ev;
    let p1 = (remaining * (remaining + 2.0 * MC2_EV)).sqrt();
    let dp = transfer_ev * (2.0 * (energy_ev + MC2_EV) - transfer_ev) / (p0 + p1);
    dp * dp / ((dp * dp + MC2_EV * MC2_EV).sqrt() + MC2_EV)
}

/// Shared longitudinal recoil interval of the primary/secondary cosines:
/// ``(resonance, log_lower, log_upper)``, or `None` for the `return 1.0` limits
/// (empty recoil interval or ``resonance >= E``).
fn recoil_interval(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
) -> Option<(f64, f64, f64)> {
    let two_mc2 = 2.0 * MC2_EV;
    let (resonance, q_upper) = if ionization_ev > 0.0 {
        let full_width = 3.0 * resonance_ev - 2.0 * ionization_ev;
        if energy_ev > full_width {
            (resonance_ev, ionization_ev)
        } else {
            (
                (energy_ev + 2.0 * ionization_ev) / 3.0,
                ionization_ev * energy_ev / full_width,
            )
        }
    } else {
        (resonance_ev, resonance_ev)
    };
    if not_lt(resonance, energy_ev) {
        return None;
    }
    let q_lower = qmin_ev_scalar(energy_ev, resonance);
    if not_lt(0.0, q_lower) || not_lt(q_lower, q_upper) {
        return None;
    }
    let log_lower = (q_lower / (q_lower + two_mc2)).ln();
    let log_upper = (q_upper / (q_upper + two_mc2)).ln();
    Some((resonance, log_lower, log_upper))
}

/// Primary polar cosine after a hard collision (`hard_inelastic._hard_primary_cosine`).
///
/// Validation: penelope-shell-hard-recoil
///
/// Validation: shell-soft-hard-transport
#[must_use]
pub fn hard_primary_cosine(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u: f64,
) -> f64 {
    let two_mc2 = 2.0 * MC2_EV;
    let (branch, _) = split_branch(branch);
    if branch == 1 {
        return 1.0;
    }
    if branch == 2 {
        let remaining = energy_ev - transfer_ev;
        return ((remaining / energy_ev * (energy_ev + two_mc2)) / (remaining + two_mc2)).sqrt();
    }
    let Some((resonance, log_lower, log_upper)) =
        recoil_interval(energy_ev, ionization_ev, resonance_ev)
    else {
        return 1.0;
    };
    let log_ratio = (1.0 - u) * log_lower + u * log_upper;
    let recoil = two_mc2 / (-log_ratio).exp_m1();
    let p0_sq = energy_ev * (energy_ev + two_mc2);
    let remaining = energy_ev - resonance;
    let p1_sq = remaining * (remaining + two_mc2);
    let cosine = (p0_sq + p1_sq - recoil * (recoil + two_mc2)) / (2.0 * (p0_sq * p1_sq).sqrt());
    py_min(1.0, py_max(-1.0, cosine))
}

/// Secondary polar cosine of a hard collision (`hard_inelastic._hard_secondary_cosine`).
///
/// Validation: penelope-shell-secondary-direction, shell-secondary-transport
#[must_use]
pub fn hard_secondary_cosine(
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u: f64,
) -> f64 {
    let two_mc2 = 2.0 * MC2_EV;
    let (branch, _) = split_branch(branch);
    if branch == 1 {
        return 0.5;
    }
    if branch == 2 {
        return ((transfer_ev / energy_ev * (energy_ev + two_mc2)) / (transfer_ev + two_mc2))
            .sqrt();
    }
    let Some((resonance, log_lower, log_upper)) =
        recoil_interval(energy_ev, ionization_ev, resonance_ev)
    else {
        return 1.0;
    };
    let log_ratio = (1.0 - u) * log_lower + u * log_upper;
    let recoil = two_mc2 / (-log_ratio).exp_m1();
    let p0_sq = energy_ev * (energy_ev + two_mc2);
    let remaining = energy_ev - resonance;
    let p1_sq = remaining * (remaining + two_mc2);
    let q_sq = recoil * (recoil + two_mc2);
    let cosine = (p0_sq + q_sq - p1_sq) / (2.0 * (p0_sq * q_sq).sqrt());
    py_min(1.0, py_max(-1.0, cosine))
}

/// Laboratory direction of a hard collision's secondary
/// (`hard_inelastic._hard_secondary_direction`).
///
/// Validation: penelope-shell-secondary-direction, shell-secondary-transport
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn hard_secondary_direction(
    dx: f64,
    dy: f64,
    dz: f64,
    energy_ev: f64,
    ionization_ev: f64,
    resonance_ev: f64,
    branch: i64,
    transfer_ev: f64,
    u_q: f64,
    u_phi: f64,
) -> (f64, f64, f64) {
    let cosine = hard_secondary_cosine(
        energy_ev,
        ionization_ev,
        resonance_ev,
        branch,
        transfer_ev,
        u_q,
    );
    let phi = np_mod(2.0 * PI * u_phi + PI, 2.0 * PI);
    let [x, y, z] = rotate([dx, dy, dz], cosine, phi);
    (x, y, z)
}

/// Soft energy loss with the first two soft moments, returning
/// ``(loss, counter)`` (`hard_inelastic._soft_loss_sample_keV`).
///
/// Validation: shell-soft-hard-transport
#[must_use]
pub fn soft_loss_sample_kev(mean: f64, variance: f64, key: u64, mut counter: u64) -> (f64, u64) {
    if mean <= 0.0 {
        return (0.0, counter);
    }
    if variance <= 0.0 {
        return (mean, counter);
    }
    let sigma = variance.sqrt();
    let mean_sq = mean * mean;
    if mean_sq > 9.0 * variance {
        let width = TRUNCATED_GAUSSIAN_WIDTH * sigma;
        loop {
            let u1 = stream_uniform(key, counter);
            counter = counter.wrapping_add(1);
            let u2 = stream_uniform(key, counter);
            counter = counter.wrapping_add(1);
            let z = (-2.0 * (1.0 - u1).ln()).sqrt() * (2.0 * PI * u2).cos();
            let offset = width * z;
            if offset.abs() < 3.0 * sigma {
                return (mean + offset, counter);
            }
        }
    }
    let u = stream_uniform(key, counter);
    counter = counter.wrapping_add(1);
    if mean_sq > 3.0 * variance {
        let half = 3.0_f64.sqrt() * sigma;
        return (mean - half + 2.0 * half * u, counter);
    }
    let weight = (3.0 * variance - mean_sq) / (3.0 * variance + 3.0 * mean_sq);
    let top = (3.0 * variance + 3.0 * mean_sq) / (2.0 * mean);
    if u < weight {
        return (0.0, counter);
    }
    (top * (u - weight) / (1.0 - weight), counter)
}

/// One hard collision of a layer's channels at `e_ev`
/// (`hard_inelastic._sample_hard_collision`). `channel_rate` is the row-major
/// ``n_channels x rate_width`` rate table; `lo`/`f` the grid position. Returns
/// ``(W_keV, code, cos, phi, sec_x, sec_y, sec_z, absorbed)``, or `None` where
/// the Python would index out of range.
///
/// Validation: shell-soft-hard-transport
#[must_use]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn sample_hard_collision<C: Copy + Into<i64>>(
    target: f64,
    e_ev: f64,
    e_end_kev: f64,
    e_cut_kev: f64,
    u_w: f64,
    u_q: f64,
    u_phi: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    channel_rate: &[f64],
    rate_width: usize,
    n_channels: usize,
    lo: usize,
    f: f64,
    channel_u: &[f64],
    channel_w: &[f64],
    channel_branch: &[i64],
    channel_code: &[C],
    cutoff_ev: f64,
    secondaries: bool,
) -> Option<(f64, i64, f64, f64, f64, f64, f64, bool)> {
    if n_channels == 0 || lo.checked_add(1)? >= rate_width {
        return None;
    }
    let rows = n_channels.checked_mul(rate_width)?;
    if channel_rate.len() < rows {
        return None;
    }
    let mut ch = n_channels - 1;
    let mut cumulative = 0.0;
    for k_ch in 0..n_channels {
        let row = k_ch * rate_width;
        let rate_lo = *channel_rate.get(row + lo)?;
        let rate_hi = *channel_rate.get(row + lo + 1)?;
        cumulative += rate_lo + f * (rate_hi - rate_lo);
        if cumulative > target {
            ch = k_ch;
            break;
        }
    }
    let u = *channel_u.get(ch)?;
    let w = *channel_w.get(ch)?;
    let branch = *channel_branch.get(ch)?;
    let mut w_ev = sample_hard_transfer_ev(e_ev, u, w, branch, cutoff_ev, u_w);
    if branch >= POSITRON_BRANCH_OFFSET {
        // W_max = E at the row start can exceed the soft-debited
        // row-end energy only for positrons; absorb, never overdraw.
        w_ev = py_min(w_ev, e_end_kev * 1.0e3);
    }
    let w_kev = w_ev * 1.0e-3;
    let (mut sec_x, mut sec_y, mut sec_z) = (0.0, 0.0, 0.0);
    if secondaries {
        let (sx, sy, sz) =
            hard_secondary_direction(dx, dy, dz, e_ev, u, w, branch, w_ev, u_q, u_phi);
        sec_x = sx;
        sec_y = sy;
        sec_z = sz;
    }
    let code = (*channel_code.get(ch)?).into();
    if e_end_kev - w_kev <= e_cut_kev {
        return Some((w_kev, code, 1.0, 0.0, sec_x, sec_y, sec_z, true));
    }
    let cosine = hard_primary_cosine(e_ev, u, w, branch, w_ev, u_q);
    Some((
        w_kev,
        code,
        cosine,
        2.0 * PI * u_phi,
        sec_x,
        sec_y,
        sec_z,
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mc2_ev_bit_pattern() {
        // scipy.constants m_e * c * c / e, exactly as Python computes it.
        assert_eq!(MC2_EV.to_bits(), 0x411F_305B_CD82_2392);
        assert_eq!(MC2_EV, 510_998.950_691_753_2_f64);
    }

    #[test]
    fn constant_bit_patterns() {
        assert_eq!(HARD_STREAM_SALT, 0x3C6E_F372_FE94_F82B);
        assert_eq!(TRUNCATED_GAUSSIAN_WIDTH.to_bits(), 0x3FF0_3F06_705C_896E);
        assert_eq!(BISECTION_STEPS, 200);
        assert_eq!(NEWTON_STEPS, 200);
        assert_eq!(NEWTON_RTOL.to_bits(), 0x3CD0_0000_0000_0000);
        assert_eq!(POSITRON_BRANCH_OFFSET, 3);
        assert_eq!(INELASTIC_MODELS, ["continuous", "shell-soft-hard"]);
    }

    #[test]
    fn hard_stream_key_matches_splitmix() {
        for key in [0_u64, 1, 0xDEAD_BEEF, u64::MAX] {
            assert_eq!(
                hard_stream_key_scalar(key),
                splitmix64(key ^ HARD_STREAM_SALT)
            );
        }
        let keys = [7_u64, 8, 9];
        assert_eq!(hard_keys_from_stream_keys(&keys).len(), 3);
        let seeded = hard_stream_keys(42, 4, 10).unwrap();
        assert_eq!(seeded.len(), 4);
        for (i, &got) in seeded.iter().enumerate() {
            assert_eq!(got, hard_stream_key_scalar(stream_key(42, 10 + i as u64)));
        }
        assert!(hard_stream_keys(0, u64::MAX, 1).is_none());
    }

    #[test]
    fn log_grid_frac_clamps_and_searches() {
        let grid = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(log_grid_frac(&grid, 4, 0.5), Some((0, 0.0)));
        assert_eq!(log_grid_frac(&grid, 4, 1.0), Some((0, 0.0)));
        assert_eq!(log_grid_frac(&grid, 4, 8.0), Some((2, 1.0)));
        assert_eq!(log_grid_frac(&grid, 4, 9.0), Some((2, 1.0)));
        assert_eq!(log_grid_frac(&grid, 4, 3.0), Some((1, 0.5)));
        assert_eq!(log_grid_frac(&grid, 4, 6.0), Some((2, 0.5)));
        assert!(log_grid_frac(&grid, 1, 1.0).is_none());
        assert!(log_grid_frac(&grid, 5, 1.0).is_none());
    }

    #[test]
    fn loss_bounds_split_branches() {
        // Electron close channel: [max(U, W_c), (E+U)/2].
        let (lo, hi, peak) = hard_loss_bounds(1.0e6, 99.0, 120.0, 2, 50.0);
        assert_eq!(lo, 99.0);
        assert_eq!(hi, 0.5 * (1.0e6 + 99.0));
        assert_eq!(peak, 0.0);
        // Positron-tagged close channel: W_max = E.
        let (_, hi, _) = hard_loss_bounds(1.0e6, 99.0, 120.0, 5, 50.0);
        assert_eq!(hi, 1.0e6);
        // Conduction band: delta at the resonance.
        assert_eq!(
            hard_loss_bounds(1.0e6, 0.0, 16.7, 0, 50.0),
            (16.7, 16.7, 0.0)
        );
        // Distant bound channel clamps the peak at E.
        let (lo, hi, peak) = hard_loss_bounds(100.0, 99.0, 120.0, 0, 50.0);
        assert_eq!(lo, 99.0);
        assert_eq!(peak, 100.0);
        assert_eq!(hi, 99.5);
    }
}
