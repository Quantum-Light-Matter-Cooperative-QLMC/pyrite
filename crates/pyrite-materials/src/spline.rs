//! SciPy's not-a-knot cubic and scalar power-basis polynomials.
//!
//! Adapted from SciPy's `_bsplines.py`, `__fitpack.cc`, `dfitpack.c`,
//! `_interpolate.py` and `_ppoly.pyx`, Reference LAPACK's DGBTF2/DGBTRS,
//! and OpenBLAS's DGER and upper DTBSV kernels. See THIRD-PARTY-NOTICES.md.

/// Additional SciPy spline paths used by BremsLib.
pub mod reduced_energy;

use crate::chantler::{fitpack_value, fpbspl};
use pyrite_reference::{Site, fma};

const DEGREE: usize = 3;
const DIAGONAL: usize = 2 * DEGREE;

/// One column of SciPy's LAPACK work array for `kl = ku = 3`.
pub type BandColumn = [f64; 3 * DEGREE + 1];

fn increasing(nodes: &[f64]) -> bool {
    nodes.iter().all(|x| x.is_finite()) && nodes.windows(2).all(|pair| pair[0] < pair[1])
}

/// Form the not-a-knot knots and SciPy's column-major banded collocation matrix.
/// Returns `None` for invalid nodes or non-finite matrix entries.
pub fn collocation(nodes: &[f64]) -> Option<(Vec<f64>, Vec<BandColumn>)> {
    let n = nodes.len();
    if n < DEGREE + 1 || !increasing(nodes) {
        return None;
    }
    let mut knots = Vec::with_capacity(n + DEGREE + 1);
    knots.extend([nodes[0]; DEGREE + 1]);
    knots.extend_from_slice(&nodes[2..n - 2]);
    knots.extend([nodes[n - 1]; DEGREE + 1]);

    let mut band = vec![BandColumn::default(); n];
    let mut span = DEGREE + 1;
    for (row, &x) in nodes.iter().enumerate() {
        span = advance_span(&knots, x, span);
        let mut basis = [0.0; DEGREE + 1];
        fpbspl(
            &knots,
            x,
            span,
            DEGREE,
            &mut basis,
            Site::ScipySplineCollocation,
        );
        let first = span - DEGREE - 1;
        for (offset, weight) in basis.into_iter().enumerate() {
            let column = first + offset;
            if !weight.is_finite() {
                return None;
            }
            band[column][DIAGONAL + row - column] = weight;
        }
    }
    Some((knots, band))
}

// One-based FITPACK span, clamped to the first and last nonempty spans.
// Both callers visit sorted query points.
fn advance_span(knots: &[f64], x: f64, mut span: usize) -> usize {
    while span < knots.len() - DEGREE - 1 && x >= knots[span] {
        span += 1;
    }
    span
}

/// Solve the cubic collocation system with one right-hand side in place.
/// The columns must have zero-initialized fill rows. Returns `None` for
/// mismatched lengths or a singular band matrix.
pub fn solve_band(band: &mut [BandColumn], rhs: &mut [f64]) -> Option<()> {
    if band.len() != rhs.len() {
        return None;
    }
    let pivots = factor_band(band)?;
    // DGBTRS applies the pivots and multipliers in elimination order.
    for (j, pivot) in pivots.into_iter().enumerate() {
        rhs.swap(j, j + pivot);
        let last = (rhs.len() - 1).min(j + DEGREE);
        let scale = -rhs[j];
        axpy(
            scale,
            &band[j][DIAGONAL + 1..][..last - j],
            &mut rhs[j + 1..last + 1],
        );
    }
    // OpenBLAS DTBSV divides first, then updates the preceding entries.
    for (j, column) in band.iter().enumerate().rev() {
        rhs[j] /= column[DIAGONAL];
        let width = j.min(DIAGONAL);
        axpy(
            -rhs[j],
            &column[DIAGONAL - width..DIAGONAL],
            &mut rhs[j - width..j],
        );
    }
    Some(())
}

// DGBTRF dispatches to DGBTF2 at this bandwidth. All fill rows already
// start at zero. JU is the furthest column reached by pivoting.
fn factor_band(band: &mut [BandColumn]) -> Option<Vec<usize>> {
    let n = band.len();
    let mut pivots = Vec::with_capacity(n.saturating_sub(1));
    let mut ju = 0;
    for j in 0..n {
        let km = DEGREE.min(n - j - 1);
        let mut pivot = 0;
        for offset in 1..=km {
            if band[j][DIAGONAL + offset].abs() > band[j][DIAGONAL + pivot].abs() {
                pivot = offset;
            }
        }
        if band[j][DIAGONAL + pivot] == 0.0 {
            return None;
        }
        if km == 0 {
            break;
        }
        pivots.push(pivot);
        ju = ju.max((n - 1).min(j + DEGREE + pivot));
        if pivot != 0 {
            for (offset, column) in band[j..=ju].iter_mut().enumerate() {
                let row = DIAGONAL - offset;
                column.swap(row, row + pivot);
            }
        }

        let (current, trailing) = band[j..].split_first_mut()?;
        let reciprocal = 1.0 / current[DIAGONAL];
        let multipliers = &mut current[DIAGONAL + 1..=DIAGONAL + km];
        for value in &mut *multipliers {
            *value *= reciprocal;
        }
        for (offset, column) in trailing[..ju - j].iter_mut().enumerate() {
            let row = DIAGONAL - offset;
            axpy(-column[row - 1], multipliers, &mut column[row..row + km]);
        }
    }
    Some(pivots)
}

// DGER forms -y once per column, then calls the same short DAXPY kernel
// as DTBSV. That kernel skips the update for either sign of zero.
fn axpy(scale: f64, x: &[f64], y: &mut [f64]) {
    if scale != 0.0 {
        for (&x, y) in x.iter().zip(y) {
            *y = fma(Site::BlasSplineBand, scale, x, *y);
        }
    }
}

/// Fit a scalar cubic B-spline using SciPy's default not-a-knot boundary.
/// Errors name the invalid input or the unsuccessful collocation solve.
pub fn interpolate(nodes: &[f64], values: Vec<f64>) -> Result<(Vec<f64>, Vec<f64>), &'static str> {
    if values.len() != nodes.len() || values.iter().any(|x| !x.is_finite()) {
        return Err("values must be finite and match the length of nodes");
    }
    let (knots, mut band) = collocation(nodes)
        .ok_or("nodes must be finite and strictly increasing with at least four entries and finite basis values")?;
    let mut coefficients = values;
    solve_band(&mut band, &mut coefficients)
        .ok_or("nodes produce a singular collocation matrix")?;
    Ok((knots, coefficients))
}

/// Convert a not-a-knot cubic to SciPy's descending power-basis rows, adding
/// the constant offset before returning the polynomial and its two derivatives.
/// The three coefficient arrays are row-major and retain the repeated knots.
pub fn power_basis(
    knots: &[f64],
    coefficients: &[f64],
    offset: Option<f64>,
) -> Result<[Vec<f64>; 3], &'static str> {
    let n = knots.len().saturating_sub(DEGREE + 1);
    if n < DEGREE + 1
        || !increasing(&knots[DEGREE..=n])
        || knots[..DEGREE].iter().any(|&x| x != knots[DEGREE])
        || knots[n + 1..].iter().any(|&x| x != knots[n])
    {
        return Err("knots must be increasing with four repeats at each endpoint");
    }
    if coefficients.len() != n {
        return Err("coefficients must have length len(knots) - 4");
    }

    let intervals = knots.len() - 1;
    let mut cubic = vec![0.0; 4 * intervals];
    let mut work = coefficients.to_vec();
    // splder reduces the B-spline coefficients in place, left to right.
    // Each stage is also the prefix of the next derivative's calculation.
    for (derivative, divisor) in [1.0, 1.0, 2.0, 6.0].into_iter().enumerate() {
        let degree = DEGREE - derivative;
        let row = degree * intervals;
        let mut span = DEGREE + 1;
        for (out, &x) in cubic[row..row + intervals].iter_mut().zip(knots) {
            span = advance_span(knots, x, span);
            let value = if degree == 0 {
                work[span - DEGREE - 1]
            } else {
                fitpack_value(knots, &work, x, span, degree)
            };
            *out = value / divisor;
        }
        if degree == 0 {
            break;
        }
        for i in 0..work.len() - 1 {
            let width = knots[i + DEGREE + 1] - knots[i + derivative + 1];
            work[i] = degree as f64 * (work[i + 1] - work[i]) / width;
        }
        work.pop();
    }
    if let Some(offset) = offset {
        for value in &mut cubic[DEGREE * intervals..] {
            *value += offset;
        }
    }
    // PPoly.derivative uses one multiplication by the rising factorial.
    let first = derivative_rows(&cubic, intervals, [3.0, 2.0, 1.0]);
    let second = derivative_rows(&cubic, intervals, [6.0, 2.0]);
    Ok([cubic, first, second])
}

fn derivative_rows(
    cubic: &[f64],
    intervals: usize,
    factors: impl IntoIterator<Item = f64>,
) -> Vec<f64> {
    cubic
        .chunks_exact(intervals)
        .zip(factors)
        .flat_map(|(row, factor)| row.iter().map(move |value| value * factor))
        .collect()
}

/// Evaluate a scalar `PPoly` of degree zero through three, with SciPy's
/// ascending-breakpoint interval selection and default extrapolation.
pub fn evaluate(
    breaks: &[f64],
    coefficients: &[f64],
    queries: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if breaks.len() < 2
        || breaks.iter().any(|x| !x.is_finite())
        || breaks.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err("breaks must be finite and nondecreasing with at least two entries");
    }
    let intervals = breaks.len() - 1;
    let rows = coefficients.len() / intervals;
    if !(1..=4).contains(&rows) || !coefficients.len().is_multiple_of(intervals) {
        return Err("coefficients must have one to four rows and len(breaks) - 1 columns");
    }
    Ok(queries
        .iter()
        .map(|&x| {
            if x.is_nan() {
                return f64::NAN;
            }
            let interval = breaks
                .partition_point(|&knot| knot <= x)
                .saturating_sub(1)
                .min(intervals - 1);
            let shift = x - breaks[interval];
            let mut power = 1.0;
            let mut value = 0.0;
            for row in (0..rows).rev() {
                value = fma(
                    Site::ScipyPpoly,
                    coefficients[row * intervals + interval],
                    power,
                    value,
                );
                power *= shift;
            }
            value
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrite_reference::with_mask;

    #[test]
    fn band_solve_swaps_rows_before_forward_substitution() {
        // Dense A = [[0, 2], [3, 4]].
        let mut band = [BandColumn::default(); 2];
        band[0][7] = 3.0;
        band[1][5] = 2.0;
        band[1][6] = 4.0;
        let mut rhs = [4.0, 11.0];
        with_mask(0, || solve_band(&mut band, &mut rhs)).unwrap();
        assert_eq!(rhs, [1.0, 2.0]);
    }

    #[test]
    fn constant_bezier_keeps_all_repeated_intervals() {
        let knots = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0];
        let coefficients = [2.0; 4];
        with_mask(Site::ScipyFitpack.bit(), || {
            let [cubic, first, second] = power_basis(&knots, &coefficients, Some(14.0)).unwrap();
            assert_eq!(&cubic[..21], &[0.0; 21]);
            assert_eq!(&cubic[21..], &[16.0; 7]);
            assert_eq!(first, [0.0; 21]);
            assert_eq!(second, [0.0; 14]);
        });
    }

    #[test]
    fn evaluation_selects_right_interval_and_configured_rounding() {
        let breaks = [0.0, 1.0, 1.0, 2.0, 2.0];
        with_mask(0, || {
            let values = evaluate(&breaks, &[1.0, 2.0, 3.0, 4.0], &[-1.0, 1.0, 2.0]).unwrap();
            assert_eq!(values, [1.0, 3.0, 4.0]);
        });

        let a = 1.0 + f64::EPSILON;
        let b = 1.0 - f64::EPSILON;
        let eval = || evaluate(&[0.0, 2.0], &[a, -1.0], &[b]).unwrap()[0];
        assert_eq!(with_mask(0, eval).to_bits(), 0);
        assert_eq!(
            with_mask(Site::ScipyPpoly.bit(), eval),
            -f64::EPSILON.powi(2)
        );
    }
}
