//! Host (CPU) segment-escape transmission means
//! (`montecarlo/spectrum/segment_escape.py`).
//!
//! `exact_mu` evaluates the folded EPDL attenuation table of
//! `cxr/_escape_mu.py::ExactMuTable` on the CPU, elementwise.
//!
//! `mean_transmission` and `piece_mean_transmission` are ported with the
//! Python operation order kept expression for expression. The mirrors:
//!
//! * `xp.minimum` is `pyrite_reference::minimum`, which reproduces NumPy's
//!   signed-zero tie ordering when the `numpy_signed_zero` site is verified
//!   (the call site gates on it);
//! * `abs`, `expm1` and `exp` are IEEE/libm operations that match the NumPy
//!   float64 ufuncs bit for bit on this build;
//! * `xp.sum(..., axis=-1)` over the contiguous last axis is NumPy's pairwise
//!   sum ([`crate::lattice_share::pairwise_sum`]).
//!
//! The loops run through the `parallel::for_each_*` helpers over disjoint
//! output elements (cached rayon pool at `threads > 1`, plain iterator inline
//! at `threads <= 1`): every iteration writes only its own output, so the
//! result is bit-identical for any thread count.
//!
//! Validation: segment-escape-average

use pyrite_reference::minimum;

use crate::lattice_share::pairwise_sum;
use crate::parallel::{for_each_chunks_mut, for_each_mut};
use crate::recoil::SpectrumHostError;

/// The `d > 1.0e-4` series switch of `mean_transmission`.
pub const SERIES_SWITCH: f64 = 1.0e-4;

/// One element of `mean_transmission`: `exp(-min(tau)) * g(|dtau|)` with
/// `g` the direct ratio above `1e-4` and the series `1 - d/2 + d^2/6` below.
///
/// NumPy twin: `segment_escape.py::mean_transmission`.
#[must_use]
pub fn mean_transmission_element(tau_start: f64, tau_end: f64) -> f64 {
    let lo = minimum(tau_start, tau_end);
    let d = (tau_end - tau_start).abs();
    let safe = if d > SERIES_SWITCH { d } else { 1.0 };
    let ratio = if d > SERIES_SWITCH {
        -(-safe).exp_m1() / safe
    } else {
        1.0 - 0.5 * d + d * d / 6.0
    };
    (-lo).exp() * ratio
}

/// `mean_transmission`: elementwise over the `n` rows, written into `out`.
///
/// NumPy twin: `segment_escape.py::mean_transmission`. The rayon loop over
/// disjoint `out[i]` slots is bit-identical for any `threads`.
///
/// Validation: segment-escape-average
pub fn mean_transmission(
    tau_start: &[f64],
    tau_end: &[f64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    let n = out.len();
    if tau_start.len() != n || tau_end.len() != n {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    for_each_mut(threads, out, |i, slot| {
        *slot = mean_transmission_element(tau_start[i], tau_end[i]);
    });
    Ok(())
}

/// `piece_mean_transmission`: the fraction-weighted sum of
/// `mean_transmission` over each row's `P` pieces, written into `out` as the
/// row-major `(N, M)` array.
///
/// `fraction` is row-major `(N, P)`, `path_start`/`path_end` row-major
/// `(N, P, K)` and `mu` row-major `(N, M, K)`. NumPy twin:
/// `segment_escape.py::piece_mean_transmission`; the per-row piece sum keeps
/// the reference's order (the `p = 0` term first, then `+=`), and each
/// `tau` is the pairwise sum of `path * mu` over the `K` layers. The rayon
/// loop over disjoint `out` rows of `M` entries is bit-identical for any
/// `threads`.
///
/// Validation: segment-escape-average
#[allow(clippy::too_many_arguments)]
pub fn piece_mean_transmission(
    fraction: &[f64],
    path_start: &[f64],
    path_end: &[f64],
    mu: &[f64],
    n: usize,
    p: usize,
    k: usize,
    m: usize,
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    if fraction.len() != n * p
        || path_start.len() != n * p * k
        || path_end.len() != n * p * k
        || mu.len() != n * m * k
        || out.len() != n * m
    {
        return Err(SpectrumHostError::PieceShape);
    }
    for_each_chunks_mut(threads, out, m, |n_idx, row| {
        let frac_row = &fraction[n_idx * p..(n_idx + 1) * p];
        let start_row = &path_start[n_idx * p * k..(n_idx + 1) * p * k];
        let end_row = &path_end[n_idx * p * k..(n_idx + 1) * p * k];
        let mu_row = &mu[n_idx * m * k..(n_idx + 1) * m * k];
        // Per-row scratch for the `path * mu` products, reused over columns
        // and pieces.
        let mut prod_start = vec![0.0; k];
        let mut prod_end = vec![0.0; k];
        for (m_idx, slot) in row.iter_mut().enumerate() {
            let mu_col = &mu_row[m_idx * k..(m_idx + 1) * k];
            *slot = piece_transmission_elem(
                frac_row,
                start_row,
                end_row,
                mu_col,
                &mut prod_start,
                &mut prod_end,
            );
        }
    });
    Ok(())
}

#[inline]
pub(crate) fn piece_transmission_elem(
    frac_row: &[f64],
    start_row: &[f64],
    end_row: &[f64],
    mu: &[f64],
    prod_start: &mut [f64],
    prod_end: &mut [f64],
) -> f64 {
    let k = mu.len();
    let mut total = 0.0;
    for (p, &fraction) in frac_row.iter().enumerate() {
        let start = &start_row[p * k..(p + 1) * k];
        let end = &end_row[p * k..(p + 1) * k];
        for layer in 0..k {
            prod_start[layer] = start[layer] * mu[layer];
            prod_end[layer] = end[layer] * mu[layer];
        }
        let term =
            fraction * mean_transmission_element(pairwise_sum(prod_start), pairwise_sum(prod_end));
        total = if p == 0 { term } else { total + term };
    }
    total
}

/// One element of `ExactMuTable.__call__`: the right-continuous lin-lin
/// `mu(E)` [1/Angstrom] of a folded EPDL table at `energy` [eV].
///
/// `j` is NumPy's `clip(searchsorted(knots, E, side="right") - 1, 0, n - 1)`,
/// where a NaN energy sorts after every knot; the value is
/// `value[j] + (E - knots[j]) * slope[j]` with the reference's two roundings
/// (never fused), `+0` below the first knot, and NaN outside
/// `[e_min, e_max]`. `knots` is ascending and `value`/`slope` share its
/// length, which must be at least one.
///
/// NumPy twin: `cxr/_escape_mu.py::ExactMuTable.__call__` on the CPU
/// (`REAL` float64).
///
/// Validation: narrow-beam-total-attenuation
#[must_use]
pub fn exact_mu_element(
    knots: &[f64],
    value: &[f64],
    slope: &[f64],
    e_min: f64,
    e_max: f64,
    energy: f64,
) -> f64 {
    let right = if energy.is_nan() {
        knots.len()
    } else {
        knots.partition_point(|&knot| knot <= energy)
    };
    let j = right.saturating_sub(1);
    let mu = value[j] + (energy - knots[j]) * slope[j];
    let mu = if energy < knots[0] { 0.0 } else { mu };
    if energy >= e_min && energy <= e_max {
        mu
    } else {
        f64::NAN
    }
}

/// `ExactMuTable.__call__` at every `energy`, written into `out`.
///
/// `knots`, `value` and `slope` share one length of at least two nodes
/// (`GridTooShort` otherwise) and `energy` matches `out` (`RowArrayLengths`).
/// The rayon loop over disjoint `out[i]` slots is bit-identical for any
/// `threads`.
///
/// Validation: narrow-beam-total-attenuation
#[allow(clippy::too_many_arguments)]
pub fn exact_mu(
    knots: &[f64],
    value: &[f64],
    slope: &[f64],
    e_min: f64,
    e_max: f64,
    energy: &[f64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    if knots.len() < 2 {
        return Err(SpectrumHostError::GridTooShort);
    }
    if value.len() != knots.len() || slope.len() != knots.len() || energy.len() != out.len() {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    for_each_mut(threads, out, |i, slot| {
        *slot = exact_mu_element(knots, value, slope, e_min, e_max, energy[i]);
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrite_reference::{Site, with_mask};

    #[test]
    fn exact_mu_brackets_like_searchsorted_right() {
        let knots = [10.0, 20.0, 40.0];
        let value = [1.0, 3.0, 5.0];
        let slope = [0.25, 0.5, -0.125];
        let at = |e: f64| exact_mu_element(&knots, &value, &slope, 1.0, 1.0e11, e);
        // Below the first knot: +0; on a knot: its right-continuous value.
        assert_eq!(at(5.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(at(10.0).to_bits(), 1.0f64.to_bits());
        assert_eq!(at(20.0).to_bits(), 3.0f64.to_bits());
        assert_eq!(
            at(15.0).to_bits(),
            (1.0 + (15.0 - 10.0) * 0.25f64).to_bits()
        );
        // Past the last knot the last interval continues.
        assert_eq!(
            at(48.0).to_bits(),
            (5.0 + (48.0 - 40.0) * -0.125f64).to_bits()
        );
        // Outside the EPDL band, and for NaN, the value is NaN.
        assert!(at(0.5).is_nan() && at(2.0e11).is_nan() && at(f64::NAN).is_nan());
        assert!(at(f64::INFINITY).is_nan() && at(f64::NEG_INFINITY).is_nan());
    }

    #[test]
    fn exact_mu_is_thread_count_independent_and_validates() {
        let knots: Vec<f64> = (0..64).map(|i| 1.0 + f64::from(i) * 1.5).collect();
        let value: Vec<f64> = knots.iter().map(|k| k.sqrt()).collect();
        let slope: Vec<f64> = knots.iter().map(|k| 1.0 / k).collect();
        let energy: Vec<f64> = (0..10_000).map(|i| 0.5 + f64::from(i) * 0.0123).collect();
        let mut one = vec![0.0; energy.len()];
        let mut many = vec![0.0; energy.len()];
        exact_mu(&knots, &value, &slope, 1.0, 1.0e11, &energy, &mut one, 1).unwrap();
        exact_mu(&knots, &value, &slope, 1.0, 1.0e11, &energy, &mut many, 7).unwrap();
        assert!(
            one.iter()
                .zip(&many)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let mut out = vec![0.0; 1];
        assert!(matches!(
            exact_mu(&[1.0], &[1.0], &[0.0], 1.0, 2.0, &[1.5], &mut out, 1),
            Err(SpectrumHostError::GridTooShort)
        ));
        assert!(matches!(
            exact_mu(
                &[1.0, 2.0],
                &[1.0],
                &[0.0, 0.0],
                1.0,
                2.0,
                &[1.5],
                &mut out,
                1
            ),
            Err(SpectrumHostError::RowArrayLengths)
        ));
    }

    #[test]
    fn series_switch_matches_the_pinned_bits() {
        assert_eq!(SERIES_SWITCH.to_bits(), 1.0e-4f64.to_bits());
    }

    #[test]
    fn mean_transmission_both_branches() {
        with_mask(Site::NumpySignedZero.bit(), || {
            // Above the switch: exp(-lo) * (-expm1(-d) / d).
            let got = mean_transmission_element(0.3, 0.5);
            let want = (-0.3f64).exp() * (-(-0.2f64).exp_m1() / 0.2);
            assert_eq!(got.to_bits(), want.to_bits());
            // Below the switch: the series.
            let got = mean_transmission_element(1.0, 1.0 + 1.0e-6);
            let d = 1.0e-6;
            let want = (-1.0f64).exp() * (1.0 - 0.5 * d + d * d / 6.0);
            assert_eq!(got.to_bits(), want.to_bits());
            // Signed-zero tie: minimum(-0.0, 0.0) keeps -0.0, so exp(-(-0.0)) = 1.
            let got = mean_transmission_element(-0.0, 0.0);
            assert_eq!(got, 1.0);
        });
    }

    #[test]
    fn mean_transmission_is_thread_count_invariant() {
        with_mask(Site::NumpySignedZero.bit(), || {
            let a: Vec<f64> = (0..53).map(|i| i as f64 * 0.01).collect();
            let b: Vec<f64> = (0..53).map(|i| (i as f64 * 0.013).sin()).collect();
            let mut reference = vec![0.0; 53];
            mean_transmission(&a, &b, &mut reference, 1).unwrap();
            for threads in [2usize, 7] {
                let mut out = vec![0.0; 53];
                mean_transmission(&a, &b, &mut out, threads).unwrap();
                assert_eq!(out, reference);
            }
        });
    }

    #[test]
    fn piece_sum_keeps_the_reference_order() {
        with_mask(Site::NumpySignedZero.bit(), || {
            // One row, two pieces, one layer.
            let fraction = [0.25, 0.75];
            let path_start = [0.1, 0.4];
            let path_end = [0.2, 0.9];
            let mu = [2.0, 3.0];
            let mut out = vec![0.0; 2];
            piece_mean_transmission(
                &fraction,
                &path_start,
                &path_end,
                &mu,
                1,
                2,
                1,
                2,
                &mut out,
                1,
            )
            .unwrap();
            let t0 = mean_transmission_element(0.1 * 2.0, 0.2 * 2.0);
            let t1 = mean_transmission_element(0.4 * 2.0, 0.9 * 2.0);
            assert_eq!(out[0].to_bits(), (0.25 * t0 + 0.75 * t1).to_bits());
            let u0 = mean_transmission_element(0.1 * 3.0, 0.2 * 3.0);
            let u1 = mean_transmission_element(0.4 * 3.0, 0.9 * 3.0);
            assert_eq!(out[1].to_bits(), (0.25 * u0 + 0.75 * u1).to_bits());
        });
    }
}
