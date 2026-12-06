//! Weighted BremsLib spline setup from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Sources: pyrite-materials/src/spline/reduced_energy.rs and chantler.rs.
//! The packed cubic basis and QR follow SciPy's FITPACK/Dierckx implementation.
//! Givens rotations follow Reference LAPACK DLARTG. See the wheel license files.

const DEGREE: usize = 3;
const WIDTH: usize = DEGREE + 1;

fn fpbspl(t: &[f64], x: f64, l: usize, degree: usize, h: &mut [f64]) {
    let mut hh = [0.0; DEGREE];
    h[0] = 1.0;
    for j in 1..=degree {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li - 1] != t[lj - 1] {
                let f = hh[i - 1] / (t[li - 1] - t[lj - 1]);
                h[i - 1] += f * (t[li - 1] - x);
                h[i] = f * (x - t[lj - 1]);
            } else {
                h[i] = 0.0;
            }
        }
    }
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
    fpbspl(knots, x, span, DEGREE, &mut weights);
    (span - WIDTH, weights)
}

/// Evaluate a real scalar cubic BSpline in basis order, with default extrapolation.
fn bspline_evaluate(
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
                .fold(0.0, |acc, (&c, w)| c * w + acc)
        })
        .collect())
}

/// LAPACK DLARTG's safely scaled Givens parameters `(cos, sin, radius)`.
fn givens(f: f64, g: f64) -> (f64, f64, f64) {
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
    let d = (fs * fs + gs * gs).sqrt();
    let radius = d.copysign(f);
    (fs.abs() / d, gs / radius, radius * scale)
}

// SciPy's C++ rotation uses (c*a + s*b, -s*a + c*b), using separate multiply and add operations.
fn rotate(c: f64, s: f64, a: f64, b: f64) -> (f64, f64) {
    (c * a + s * b, -s * a + c * b)
}

/// Reduce packed cubic basis rows and their weighted RHS with Dierckx QR.
fn qr_reduce(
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
fn qr_back(packed: &[[f64; WIDTH]], n: usize, rhs: &[f64]) -> Result<Vec<f64>, &'static str> {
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
        coefficients[i] = terms.fold(rhs[i], |acc, (&a, &b)| acc - a * b) / row[0];
    }
    Ok(coefficients)
}

/// Fit a weighted scalar cubic with SciPy's packed QR least-squares method.
fn least_squares(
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
/// The caller handles linear rows and supplies evaluated Born SDCS on
/// the ratio grid and the combined endpoint and inserted queries. Knot columns are fixed by BremsLib's 13-node grid.
pub fn sub_nodes(
    nodes: &[f64],
    values: &[f64],
    born: Option<(&[f64], &[f64])>,
    inserted: &[f64],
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
    let mut queries = nodes[..2].to_vec();
    queries.extend_from_slice(inserted);
    let fit = if let Some((born_head, born_fit)) = born {
        if born_head.len() != RATIO_COUNT || born_fit.len() != queries.len() {
            return Err("Born evaluations must match the fit nodes and queries");
        }
        let head = &nodes[..RATIO_COUNT];
        let ratio: Vec<_> = values.iter().zip(born_head).map(|(&v, &b)| v / b).collect();
        let ratio_fit = relative_fit(head, &ratio, &RATIO_KNOTS, &queries)?;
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

    #[test]
    fn weighted_cubic_reproduces_a_line_at_interpolation_and_extrapolation_points() {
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
    }
}
