//! Energy-cutoff step bounds adapted from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (`crates/pyrite-transport/src/cutoff_bound.rs`).
//!
//! Each bound function fills a per-layer bound array and reports whether the
//! fill succeeded; the Numba twins mutate `bound` in place, so the kernels
//! here take it as `&mut [f64]` and the bindings hand over a copy.

/// Rounding margin applied by `widen_cutoff_bound` (`_jit_cutoff_bound.CUTOFF_BOUND_MARGIN`).
pub const CUTOFF_BOUND_MARGIN: f64 = 1e-6;
/// Refused LUT row dynamic range (`_jit_cutoff_bound._LUT_DYNAMIC_RANGE`).
const LUT_DYNAMIC_RANGE: f64 = 1e6;
/// Refused SBETHE log-stopping floor (`_jit_cutoff_bound._SBETHE_MIN_LOG`).
const SBETHE_MIN_LOG: f64 = -700.0;

/// Python `max(a, b)`: `b` when `b > a`, else `a` (first argument on ties and NaN).
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)`: `b` when `b < a`, else `a` (first argument on ties and NaN).
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// `numpy.min` over the slice, NaN-propagating (`_jit_cutoff_bound.add_soft_moment_bound`).
fn np_min(values: &[f64]) -> f64 {
    let mut least = values[0];
    for &c in &values[1..] {
        least = if least.is_nan() || c.is_nan() {
            f64::NAN
        } else {
            py_min(least, c)
        };
    }
    least
}

/// True when the midpoint cutoff solve provably cannot truncate this row
/// (`_jit_cutoff_bound.cutoff_solve_idle`).
#[must_use]
pub fn cutoff_solve_idle(
    lazy: bool,
    bound: f64,
    e_kev: f64,
    e_cut_kev: f64,
    step_ang: f64,
) -> bool {
    let delta = e_kev - e_cut_kev;
    lazy && delta > 0.0 && delta / bound > step_ang
}

/// Fill `bound` with `max |dE/ds|` per layer from the SBETHE log-stopping
/// table, or refuse (`_jit_cutoff_bound.sbethe_cutoff_bound`).
///
/// `log_stopping` is the flat row-major table with `row_len` columns.
#[must_use]
pub fn sbethe_cutoff_bound(
    bound: &mut [f64],
    enabled: bool,
    counts: &[i64],
    log_stopping: &[f64],
    row_len: usize,
) -> bool {
    if !enabled
        || counts.len() != bound.len()
        || bound.len().checked_mul(row_len) != Some(log_stopping.len())
    {
        return false;
    }
    for layer in 0..bound.len() {
        if counts[layer] < 1 || counts[layer] as u64 > row_len as u64 {
            return false;
        }
        let mut high = f64::NEG_INFINITY;
        for i in 0..counts[layer] as usize {
            let value = log_stopping[layer * row_len + i];
            if !(value.is_finite() && value > SBETHE_MIN_LOG) {
                return false;
            }
            high = py_max(high, value);
        }
        bound[layer] = high.exp();
    }
    true
}

/// Fill `bound` with the row maximum of the negative LUT stopping table, or
/// refuse (`_jit_cutoff_bound.lut_cutoff_bound`).
///
/// `lut_deds` is the flat row-major table with `row_len` columns.
#[must_use]
pub fn lut_cutoff_bound(bound: &mut [f64], lut_deds: &[f64], row_len: usize) -> bool {
    if bound.len().checked_mul(row_len) != Some(lut_deds.len()) {
        return false;
    }
    for (layer, slot) in bound.iter_mut().enumerate() {
        let (mut high, mut low) = (0.0, f64::INFINITY);
        for i in 0..row_len {
            let value = lut_deds[layer * row_len + i];
            if !(value.is_finite() && value < 0.0) {
                return false;
            }
            high = py_max(high, -value);
            low = py_min(low, -value);
        }
        let within_range = high <= LUT_DYNAMIC_RANGE * low;
        if !within_range {
            return false;
        }
        *slot = high;
    }
    true
}

/// Add the table soft radiative stopping bound [keV/Angstrom], or refuse
/// (`_jit_cutoff_bound.add_soft_moment_bound`).
#[must_use]
pub fn add_soft_moment_bound(
    ok: bool,
    bound: &mut [f64],
    nel: &[i64],
    plasma: &[f64],
    cutoff_kev: &[f64],
) -> bool {
    let n_layers = nel.len();
    if !ok || bound.len() != n_layers || plasma.len() == n_layers || cutoff_kev.is_empty() {
        return false;
    }
    if n_layers > plasma.len() / 3 || !(plasma.len() - 3 * n_layers).is_multiple_of(5) {
        return false;
    }
    let energy_base = 3 * n_layers;
    let total = (plasma.len() - energy_base) / 5;
    let value_base = energy_base + 2 * total;
    let least_ev = np_min(cutoff_kev) * 1e3;
    for (layer, slot) in bound.iter_mut().enumerate() {
        let start = plasma[n_layers + layer];
        let count = plasma[2 * n_layers + layer];
        if !(start >= 0.0
            && start.fract() == 0.0
            && count >= 2.0
            && count.fract() == 0.0
            && start + count <= total as f64)
        {
            return false;
        }
        let start = start as usize;
        let stop = start + count as usize;
        let first_energy = plasma[energy_base + start];
        if least_ev.is_nan() || first_energy.is_nan() || least_ev < first_energy {
            return false;
        }
        let mut high = 0.0;
        for i in start..stop {
            let value = plasma[value_base + 3 * i];
            if !(value.is_finite() && value >= 0.0) {
                return false;
            }
            high = py_max(high, value);
        }
        *slot += high * 1e-3;
    }
    true
}

/// Apply the rounding margin; refuse a nonfinite or nonpositive bound
/// (`_jit_cutoff_bound.widen_cutoff_bound`).
#[must_use]
pub fn widen_cutoff_bound(ok: bool, bound: &mut [f64]) -> bool {
    if !ok {
        return false;
    }
    for slot in bound.iter_mut() {
        if !((*slot).is_finite() && *slot > 0.0) {
            return false;
        }
        *slot *= 1.0 + CUTOFF_BOUND_MARGIN;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve_idle_matches_the_skip_proof() {
        assert!(cutoff_solve_idle(true, 2.0, 3.0, 1.0, 0.5));
        assert!(!cutoff_solve_idle(false, 2.0, 3.0, 1.0, 0.5));
        assert!(!cutoff_solve_idle(true, 2.0, 1.0, 3.0, 0.5));
        assert!(!cutoff_solve_idle(true, 2.0, 3.0, 1.0, 2.0));
    }

    #[test]
    fn bounds_fill_and_refuse() {
        let mut bound = [0.0; 2];
        let counts = [2_i64, 3];
        let log_stopping = [-1.0, -2.0, -0.5, -3.0, -4.0, -1.5];
        assert!(sbethe_cutoff_bound(
            &mut bound,
            true,
            &counts,
            &log_stopping,
            3
        ));
        assert_eq!(bound[0], (-1.0_f64).exp());
        assert_eq!(bound[1], (-1.5_f64).exp());
        assert!(!sbethe_cutoff_bound(
            &mut bound,
            false,
            &counts,
            &log_stopping,
            3
        ));

        let mut bound = [0.0; 1];
        let lut_deds = [-1.0, -4.0, -2.0];
        assert!(lut_cutoff_bound(&mut bound, &lut_deds, 3));
        assert_eq!(bound[0], 4.0);
        let bad = [-1.0, 1.0, -2.0];
        assert!(!lut_cutoff_bound(&mut bound, &bad, 3));

        assert!(widen_cutoff_bound(true, &mut bound));
        assert!((bound[0] - 4.0 * (1.0 + CUTOFF_BOUND_MARGIN)).abs() < 1e-18);
        bound[0] = 0.0;
        assert!(!widen_cutoff_bound(true, &mut bound));
    }
}
