//! Scalar SciPy spline paths used by BremsLib refinement.
//!
//! Adapted from SciPy's `_cubic.py`, `_bsplines.py`, `__fitpack.cc` and
//! `__fitpack.h`, Reference LAPACK's DGTSV and DLARTG, and the small
//! OpenBLAS dense solves. See THIRD-PARTY-NOTICES.md.

use super::{DEGREE, evaluate, increasing, interpolate};
use crate::chantler::{back_subtract, fpbspl};
use pyrite_reference::{Site, fma, numpy_scalar_square};

const WIDTH: usize = DEGREE + 1;

/// The three diagonals and the right-hand side of a DGTSV solve in place.
pub fn solve_tridiagonal(
    lower: &mut [f64],
    diagonal: &mut [f64],
    upper: &mut [f64],
    rhs: &mut [f64],
) -> Result<(), &'static str> {
    let n = diagonal.len();
    if n == 0 || lower.len() != n - 1 || upper.len() != n - 1 {
        return Err("diagonals must have lengths n-1, n, n-1 with n >= 1");
    }
    if rhs.len() != n {
        return Err("rhs must match diagonal");
    }
    let site = Site::LapackSplineTridiagonal;
    for i in 0..n - 1 {
        if diagonal[i].abs() >= lower[i].abs() {
            if diagonal[i] == 0.0 {
                return Err("diagonal gives a singular system");
            }
            let factor = lower[i] / diagonal[i];
            diagonal[i + 1] = fma(site, -factor, upper[i], diagonal[i + 1]);
            rhs[i + 1] = fma(site, -factor, rhs[i], rhs[i + 1]);
            if i + 2 < n {
                lower[i] = 0.0;
            }
        } else {
            let factor = diagonal[i] / lower[i];
            diagonal[i] = lower[i];
            let next = diagonal[i + 1];
            diagonal[i + 1] = fma(site, -factor, next, upper[i]);
            upper[i] = next;
            if i + 2 < n {
                lower[i] = upper[i + 1];
                upper[i + 1] = -factor * lower[i];
            }
            rhs.swap(i, i + 1);
            rhs[i + 1] = fma(site, -factor, rhs[i], rhs[i + 1]);
        }
    }
    if diagonal[n - 1] == 0.0 {
        return Err("diagonal gives a singular system");
    }
    rhs[n - 1] /= diagonal[n - 1];
    for i in (0..n - 1).rev() {
        let mut value = fma(site, -upper[i], rhs[i + 1], rhs[i]);
        if i + 2 < n {
            value = fma(site, -lower[i], rhs[i + 2], value);
        }
        rhs[i] = value / diagonal[i];
    }
    Ok(())
}

// DGETRF's OpenBLAS GETF2 kernel works one column at a time. DGETRS
// applies the pivots, a unit lower triangular solve, and an upper solve.
fn solve_general3(mut columns: [[f64; 3]; 3], mut rhs: [f64; 3]) -> [f64; 3] {
    let site = Site::BlasSplineDense;
    let mut pivots = [0; 3];
    for j in 0..3 {
        let (previous, current) = columns.split_at_mut(j);
        let column = &mut current[0];
        for (i, &pivot) in pivots[..j].iter().enumerate() {
            column.swap(i, pivot);
        }
        if j == 2 {
            column[1] -= previous[0][1] * column[0];
        }
        for i in j..3 {
            for (k, old) in previous.iter().enumerate() {
                column[i] = fma(site, -old[i], column[k], column[i]);
            }
        }
        let mut pivot = j;
        for i in j + 1..3 {
            if column[i].abs() > column[pivot].abs() {
                pivot = i;
            }
        }
        pivots[j] = pivot;
        column.swap(j, pivot);
        for old in previous {
            old.swap(j, pivot);
        }
        let reciprocal = 1.0 / column[j];
        for value in &mut column[j + 1..] {
            *value *= reciprocal;
        }
    }
    for (j, pivot) in pivots.into_iter().enumerate() {
        rhs.swap(j, pivot);
    }
    for (j, column) in columns.iter().enumerate() {
        for i in j + 1..3 {
            rhs[i] = fma(site, -column[i], rhs[j], rhs[i]);
        }
    }
    for (j, column) in columns.iter().enumerate().rev() {
        rhs[j] /= column[j];
        for i in 0..j {
            rhs[i] = fma(site, -column[i], rhs[j], rhs[i]);
        }
    }
    rhs
}

// With both spacings exactly one, SciPy detects a symmetric positive
// definite system. DPOTRF factors it and DPOTRS solves U**T and then U.
fn solve_symmetric3(rhs: [f64; 3]) -> [f64; 3] {
    let site = Site::BlasSplineCholesky;
    let middle = 3.0_f64.sqrt().recip();
    let last = (1.0 - middle * middle).sqrt().recip();
    let y0 = rhs[0];
    let y1 = (rhs[1] - y0) * middle;
    let y2 = fma(site, -middle, y1, rhs[2]) * last;
    let s2 = y2 * last;
    let s1 = fma(site, -middle, s2, y1) * middle;
    [y0 - s1, s1, s2]
}

/// Solve the exact 3-node not-a-knot derivative system with the supplied RHS.
pub fn solve_cubic_three(widths: [f64; 2], rhs: [f64; 3]) -> [f64; 3] {
    let [left, right] = widths;
    if left == 1.0 && right == 1.0 {
        solve_symmetric3(rhs)
    } else {
        solve_general3(
            [
                [1.0, right, 0.0],
                [1.0, 2.0 * (left + right), 1.0],
                [0.0, left, 1.0],
            ],
            rhs,
        )
    }
}

fn cubic_derivatives(
    nodes: &[f64],
    widths: &[f64],
    slopes: &[f64],
) -> Result<Vec<f64>, &'static str> {
    let n = nodes.len();
    if n == 2 {
        return Ok(vec![slopes[0]; 2]);
    }
    if n == 3 {
        let [h0, h1] = [widths[0], widths[1]];
        let [s0, s1] = [slopes[0], slopes[1]];
        return Ok(
            solve_cubic_three([h0, h1], [2.0 * s0, 3.0 * (h0 * s1 + h1 * s0), 2.0 * s1]).to_vec(),
        );
    }

    let mut diagonal = vec![0.0; n];
    let mut upper = vec![0.0; n - 1];
    let mut lower = vec![0.0; n - 1];
    let mut rhs = vec![0.0; n];
    for i in 1..n - 1 {
        let left = widths[i - 1];
        let right = widths[i];
        diagonal[i] = 2.0 * (left + right);
        upper[i] = left;
        lower[i - 1] = right;
        rhs[i] = 3.0 * (right * slopes[i - 1] + left * slopes[i]);
    }
    let left_span = nodes[2] - nodes[0];
    let right_span = nodes[n - 1] - nodes[n - 3];
    let first = widths[0];
    let last = widths[n - 2];
    diagonal[0] = widths[1];
    upper[0] = left_span;
    diagonal[n - 1] = widths[n - 3];
    lower[n - 2] = right_span;
    rhs[0] = ((first + 2.0 * left_span) * widths[1] * slopes[0]
        + numpy_scalar_square(first) * slopes[1])
        / left_span;
    rhs[n - 1] = (numpy_scalar_square(last) * slopes[n - 3]
        + (2.0 * right_span + last) * widths[n - 3] * slopes[n - 2])
        / right_span;
    solve_tridiagonal(&mut lower, &mut diagonal, &mut upper, &mut rhs)?;
    Ok(rhs)
}

/// Evaluate SciPy's scalar not-a-knot CubicSpline, with default extrapolation.
pub fn cubic_spline(
    nodes: &[f64],
    values: &[f64],
    queries: &[f64],
) -> Result<Vec<f64>, &'static str> {
    if nodes.len() < 2 || !increasing(nodes) {
        return Err("nodes must be finite and strictly increasing with at least two entries");
    }
    validate_samples(nodes, values)?;
    let widths: Vec<_> = nodes.windows(2).map(|p| p[1] - p[0]).collect();
    let slopes: Vec<_> = values
        .windows(2)
        .zip(&widths)
        .map(|(p, h)| (p[1] - p[0]) / h)
        .collect();
    let s = cubic_derivatives(nodes, &widths, &slopes)?;
    let intervals = widths.len();
    let mut coeffs = vec![0.0; 4 * intervals];
    for i in 0..intervals {
        let h = widths[i];
        let t = (s[i] + s[i + 1] - 2.0 * slopes[i]) / h;
        coeffs[i] = t / h;
        coeffs[intervals + i] = (slopes[i] - s[i]) / h - t;
        coeffs[2 * intervals + i] = s[i];
        coeffs[3 * intervals + i] = values[i];
    }
    if s.iter().any(|x| !x.is_finite()) {
        return Err("nodes and values must give finite spline derivatives");
    }
    evaluate(nodes, &coeffs, queries)
}

fn validate_samples(nodes: &[f64], values: &[f64]) -> Result<(), &'static str> {
    if values.len() != nodes.len() || values.iter().any(|x| !x.is_finite()) {
        return Err("values must be finite and match the length of nodes");
    }
    Ok(())
}

fn knot_count(knots: &[f64]) -> Result<usize, &'static str> {
    let n = knots.len().saturating_sub(WIDTH);
    if n < WIDTH
        || knots.iter().any(|v| !v.is_finite())
        || knots.windows(2).any(|p| p[0] > p[1])
        || knots[DEGREE] >= knots[n]
    {
        return Err("knots must be finite and sorted with nonempty cubic support");
    }
    Ok(n)
}

fn basis(knots: &[f64], n: usize, x: f64) -> (usize, [f64; WIDTH]) {
    let span = knots[WIDTH..n].partition_point(|&knot| knot <= x) + WIDTH;
    let mut weights = [0.0; WIDTH];
    fpbspl(
        knots,
        x,
        span,
        DEGREE,
        &mut weights,
        Site::ScipySplineCollocation,
    );
    (span - WIDTH, weights)
}

/// Evaluate a real scalar cubic BSpline in basis order, with default extrapolation.
pub fn bspline_evaluate(
    knots: &[f64],
    coefficients: &[f64],
    queries: &[f64],
) -> Result<Vec<f64>, &'static str> {
    let n = knot_count(knots)?;
    if coefficients.len() < n {
        return Err("coefficients must have at least len(knots) - 4 entries");
    }
    Ok(queries
        .iter()
        .map(|&x| {
            if x.is_nan() {
                return f64::NAN;
            }
            let (start, weights) = basis(knots, n, x);
            coefficients[start..start + WIDTH]
                .iter()
                .zip(weights)
                .fold(0.0, |acc, (&c, w)| {
                    fma(Site::ScipyBsplineEvaluate, c, w, acc)
                })
        })
        .collect())
}

/// LAPACK DLARTG's safely scaled Givens parameters `(cos, sin, radius)`.
pub fn givens(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        return (1.0, 0.0, f);
    }
    if f == 0.0 {
        return (0.0, 1.0_f64.copysign(g), g.abs());
    }
    let safe_min = f64::MIN_POSITIVE;
    let safe_max = safe_min.recip();
    let min = safe_min.sqrt();
    let max = (safe_max / 2.0).sqrt();
    let fa = f.abs();
    let ga = g.abs();
    let (fs, gs, scale) = if fa > min && fa < max && ga > min && ga < max {
        (f, g, 1.0)
    } else {
        let scale = fa.max(ga).clamp(safe_min, safe_max);
        (f / scale, g / scale, scale)
    };
    let d = fma(Site::LapackSplineGivens, fs, fs, gs * gs).sqrt();
    let radius = d.copysign(f);
    (fs.abs() / d, gs / radius, radius * scale)
}

// SciPy's C++ rotation uses (c*a + s*b, -s*a + c*b), including which
// product is rounded before the second fused accumulation.
fn rotate(c: f64, s: f64, a: f64, b: f64) -> (f64, f64) {
    let site = Site::ScipySplineQr;
    (fma(site, c, a, s * b), fma(site, -s, a, c * b))
}

/// Reduce packed cubic basis rows and their weighted RHS with Dierckx QR.
pub fn qr_reduce(
    packed: &mut [[f64; WIDTH]],
    offsets: &[usize],
    n: usize,
    rhs: &mut [f64],
) -> Result<(), &'static str> {
    if n < WIDTH || n > packed.len() {
        return Err("packed must have at least n rows, with n >= 4");
    }
    if offsets.len() != packed.len() || offsets.iter().any(|&o| o > n - WIDTH) {
        return Err("offsets must contain one valid column offset per packed row");
    }
    if rhs.len() != packed.len() {
        return Err("rhs must match the packed row count");
    }
    for (i, &first) in offsets.iter().enumerate() {
        let stop = i.min(n);
        for j in first..stop {
            let (c, s, r) = givens(packed[j][0], packed[i][0]);
            packed[j][0] = r;
            for l in 1..WIDTH {
                (packed[j][l], packed[i][l - 1]) = rotate(c, s, packed[j][l], packed[i][l]);
            }
            packed[i][DEGREE] = 0.0;
            (rhs[j], rhs[i]) = rotate(c, s, rhs[j], rhs[i]);
        }
    }
    Ok(())
}

/// Solve the upper-banded QR system in Dierckx's subtraction order.
pub fn qr_back(packed: &[[f64; WIDTH]], n: usize, rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
    if n < WIDTH || n > packed.len() {
        return Err("packed must have at least n rows, with n >= 4");
    }
    if rhs.len() != packed.len() {
        return Err("rhs must match the packed row count");
    }
    let mut coefficients = vec![0.0; n];
    for i in (0..n).rev() {
        let end = n.min(i + WIDTH);
        let row = &packed[i];
        if row[0] == 0.0 {
            return Err("knots or weights give a singular QR system");
        }
        let terms = row[1..end - i].iter().zip(&coefficients[i + 1..end]);
        coefficients[i] = back_subtract(Site::ScipySplineBack, rhs[i], terms) / row[0];
    }
    Ok(coefficients)
}

/// Fit a weighted scalar cubic with SciPy's packed QR least-squares method.
pub fn least_squares(
    nodes: &[f64],
    values: &[f64],
    knots: &[f64],
    weights: &[f64],
) -> Result<Vec<f64>, &'static str> {
    let n = knot_count(knots)?;
    if nodes.len() < n
        || nodes.iter().any(|v| !v.is_finite())
        || nodes.windows(2).any(|p| p[0] > p[1])
        || nodes[0] < knots[DEGREE]
        || nodes[nodes.len() - 1] > knots[n]
    {
        return Err(
            "nodes must be finite and sorted within the support of knots, with at least len(knots) - 4 entries",
        );
    }
    validate_samples(nodes, values)?;
    if weights.len() != nodes.len() || weights.iter().any(|x| !x.is_finite()) {
        return Err("weights must be finite and match the length of nodes");
    }
    let (offsets, mut packed): (Vec<_>, Vec<_>) = nodes
        .iter()
        .zip(weights)
        .map(|(&x, &w)| {
            let (offset, row) = basis(knots, n, x);
            (offset, row.map(|b| b * w))
        })
        .unzip();
    let mut rhs: Vec<_> = values.iter().zip(weights).map(|(&y, &w)| y * w).collect();
    qr_reduce(&mut packed, &offsets, n, &mut rhs)?;
    qr_back(&packed, n, &rhs)
}

/// Compute the inserted SDCS values of one BremsLib row.
///
/// The caller selects the low-energy linear branch and supplies only a
/// usable Born row. Knot columns are fixed by BremsLib's 13-node grid.
pub fn sub_nodes(
    nodes: &[f64],
    values: &[f64],
    born: Option<(&[f64], &[f64])>,
    inserted: &[f64],
    linear: bool,
) -> Result<Vec<f64>, &'static str> {
    const SDCS_KNOTS: [usize; 9] = [0, 1, 3, 5, 6, 7, 9, 11, 12];
    const RATIO_KNOTS: [usize; 7] = [0, 2, 4, 5, 7, 8, 9];
    const RATIO_COUNT: usize = 10;
    if nodes.len() != 13 {
        return Err("nodes must have 13 BremsLib reduced-energy entries");
    }
    if values.len() != nodes.len() {
        return Err("values must match the length of nodes");
    }
    if linear {
        return Ok(inserted
            .iter()
            .map(|&x| {
                let w = x / nodes[1];
                (1.0 - w) * values[0] + w * values[1]
            })
            .collect());
    }
    let mut queries = nodes[..2].to_vec();
    queries.extend_from_slice(inserted);
    let fit = if let Some((born_nodes, born_values)) = born {
        let (knots, coefficients) = interpolate(born_nodes, born_values.to_vec())
            .map_err(|_| "born_nodes and born_values must form a finite cubic spline")?;
        let head = &nodes[..RATIO_COUNT];
        let born_head = bspline_evaluate(&knots, &coefficients, head)?;
        let ratio: Vec<_> = values.iter().zip(born_head).map(|(&v, b)| v / b).collect();
        let ratio_fit = relative_fit(head, &ratio, &RATIO_KNOTS, &queries)?;
        let born_fit = bspline_evaluate(&knots, &coefficients, &queries)?;
        ratio_fit
            .into_iter()
            .zip(born_fit)
            .map(|(r, b)| r * b)
            .collect()
    } else {
        relative_fit(nodes, values, &SDCS_KNOTS, &queries)?
    };
    let first_residual = values[0] - fit[0];
    let second_residual = values[1] - fit[1];
    Ok(fit[2..]
        .iter()
        .zip(inserted)
        .map(|(&v, &x)| {
            let w = x / nodes[1];
            v + (1.0 - w) * first_residual + w * second_residual
        })
        .collect())
}

fn relative_fit(
    nodes: &[f64],
    values: &[f64],
    knot_columns: &[usize],
    queries: &[f64],
) -> Result<Vec<f64>, &'static str> {
    let mut knots = vec![nodes[knot_columns[0]]; DEGREE];
    knots.extend(knot_columns.iter().map(|&i| nodes[i]));
    knots.extend([knots[knots.len() - 1]; DEGREE]);
    let weights: Vec<_> = values.iter().map(|y| 1.0 / y.abs()).collect();
    let coefficients = least_squares(nodes, values, &knots, &weights)?;
    bspline_evaluate(&knots, &coefficients, queries)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrite_reference::with_mask;

    #[test]
    fn cubic_spline_has_linear_and_parabolic_special_cases() {
        with_mask(0, || {
            let queries = [-1.0, 0.25, 1.5, 3.0];
            let linear = cubic_spline(&[0.0, 2.0], &[1.0, -3.0], &queries).unwrap();
            assert_eq!(linear, [3.0, 0.5, -2.0, -5.0]);
            for nodes in [[0.0, 1.0, 2.0], [0.0, 0.5, 2.0]] {
                let y = nodes.map(|x| x * x - 1.0);
                let result = cubic_spline(&nodes, &y, &queries).unwrap();
                for (&value, x) in result.iter().zip(queries) {
                    let tolerance = 16.0 * f64::EPSILON * (1.0 + x * x);
                    assert!(
                        (value - (x * x - 1.0)).abs() < tolerance,
                        "parabola on {nodes:?} at {x}: {value}"
                    );
                }
            }
        });
    }

    #[test]
    fn tridiagonal_solve_handles_pivot_fill() {
        with_mask(0, || {
            let mut lower = [2.0, 6.0];
            let mut diagonal = [1.0, 4.0, 7.0];
            let mut upper = [3.0, 5.0];
            let mut rhs = [7.0, 25.0, 33.0];
            solve_tridiagonal(&mut lower, &mut diagonal, &mut upper, &mut rhs).unwrap();
            assert_eq!(lower[0], 5.0);
            for (&actual, expected) in rhs.iter().zip([1.0, 2.0, 3.0]) {
                assert!((actual - expected).abs() < 8.0 * f64::EPSILON);
            }
        });
    }

    #[test]
    fn qr_back_preserves_configured_cancellation() {
        let mut packed = [[1.0, 0.0, 0.0, 0.0]; 4];
        packed[2][1] = 1.0 + f64::EPSILON;
        let rhs = [0.0, 0.0, 1.0, 1.0 - f64::EPSILON];
        let back = || qr_back(&packed, 4, &rhs).unwrap()[2];
        assert_eq!(with_mask(0, back).to_bits(), 0);
        assert_eq!(
            with_mask(Site::ScipySplineBack.bit(), back),
            f64::EPSILON.powi(2)
        );
    }

    #[test]
    fn weighted_cubic_reproduces_a_line_at_interpolation_and_extrapolation_points() {
        with_mask(0, || {
            let knots = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            let x = [0.0, 0.125, 0.375, 0.75, 1.0];
            let y = x.map(|v| 1.0 - 2.0 * v);
            let weights = [1.0, 0.5, 1.75, 2.0, 1.3];
            let c = least_squares(&x, &y, &knots, &weights).unwrap();
            let queries = [1.125, 0.0, 0.5, -0.125, 1.0];
            let values = bspline_evaluate(&knots, &c, &queries).unwrap();
            for (&value, query) in values.iter().zip(queries) {
                assert!((value - (1.0 - 2.0 * query)).abs() < 8.0 * f64::EPSILON);
            }
        });
    }
}
