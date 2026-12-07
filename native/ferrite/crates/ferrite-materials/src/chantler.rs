//! Chantler anomalous-dispersion lookups: the Rust twin of xraydb 4.6.1's
//! `XrayDB._from_chantler` for the `f1` and `f2` columns of one element.
//!
//! The `f1` column is the cubic interpolating spline through the element's
//! (window-trimmed) Chantler nodes, built and evaluated by SciPy 1.18.1's
//! FITPACK C translation at tag `v1.18.1` (`scipy/interpolate/src/dfitpack.c`:
//! `curfit`/`fpcurf` on the `s = 0` path only, plus `fpbspl`, `fpgivs`,
//! `fprota`, `fpback` and `splev` with `ext = 0`). The `f2` column is
//! `exp(interp(log(E), log(te), log(ty)))` with NumPy 2.5.5's `arr_interp`
//! (`numpy/_core/src/multiarray/compiled_base.c`, default `left`/`right`).
//!
//! Adapted from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Use unfused FITPACK/interpolation and scalar libm. The Python caller checks
//! those choices against its actual NumPy, SciPy and xraydb before dispatch.

/// Spline degree of `UnivariateSpline`'s default (`k = 3`).
const K: usize = 3;
/// Spline order `k1 = k + 1`.
const K1: usize = K + 1;
/// `k2 = k1 + 1`.
const K2: usize = K1 + 1;
/// `_from_chantler`'s floor for `abs(ty) < 1e-99`.
const FLOOR: f64 = 1e-99;
/// `_from_chantler` clips energies above 1 MeV to this value.
const MAX_ENERGY_EV: f64 = 1e6;

/// Input-validation error for the Chantler lookups.
#[derive(Debug)]
pub enum ChantlerError {
    /// The query array is empty, so the reference's `max(energy)` would raise.
    EmptyEnergies,
    /// A query energy is NaN or -inf, which the reference cannot bracket.
    NonFiniteEnergy,
    /// The node arrays differ in length.
    NodeLength,
    /// The trimmed window of nodes is not strictly increasing and positive
    /// (the spline and `log` preconditions the reference enforces).
    InvalidNodes,
    /// No node lies at or below the smallest query energy, so the reference's
    /// `max(np.where(te <= emin)[0])` would raise.
    NoNodeBelowEmin,
    /// The trimmed window holds fewer nodes than the spline order.
    WindowTooSmall,
}

impl ChantlerError {
    /// Python exception message for invalid numerical inputs.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::EmptyEnergies => "energies must not be empty",
            Self::NonFiniteEnergy => "energies must be finite or +inf",
            Self::NodeLength => "nodes_e, nodes_f1 and nodes_f2 must have the same length",
            Self::InvalidNodes => {
                "the trimmed window of nodes_e must be strictly increasing and positive"
            }
            Self::NoNodeBelowEmin => "no Chantler node at or below the minimum energy",
            Self::WindowTooSmall => "the trimmed window has fewer nodes than the spline order",
        }
    }
}

impl core::fmt::Display for ChantlerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for ChantlerError {}

/// xraydb's `_from_chantler(element, energy, column)` for both the `f1` and
/// `f2` columns at once: returns `(f1, f2)` for the query `energies`.
///
/// `nodes_e`, `nodes_f1` and `nodes_f2` are one element's full Chantler node
/// arrays. The 1 MeV clip, the `[nemin, nemax]` window trim (three nodes below
/// `min(energy)` and three above `max(energy)`), the `1e-99` floor, the
/// FITPACK interpolating spline for `f1` and the log-log interpolation for
/// `f2` are all applied here, so the caller passes the raw table and the raw
/// query energies, exactly as `_from_chantler` receives them.
pub fn chantler_f1f2(
    energies: &[f64],
    nodes_e: &[f64],
    nodes_f1: &[f64],
    nodes_f2: &[f64],
) -> Result<(Vec<f64>, Vec<f64>), ChantlerError> {
    if energies.is_empty() {
        return Err(ChantlerError::EmptyEnergies);
    }
    if nodes_e.len() != nodes_f1.len() || nodes_e.len() != nodes_f2.len() {
        return Err(ChantlerError::NodeLength);
    }
    // `energy[np.where(energy > 1.e6)] = 1.e6` precedes `min`/`max`.
    let mut query = Vec::with_capacity(energies.len());
    for &energy in energies {
        if energy.is_nan() || energy == f64::NEG_INFINITY {
            return Err(ChantlerError::NonFiniteEnergy);
        }
        query.push(if energy > MAX_ENERGY_EV {
            MAX_ENERGY_EV
        } else {
            energy
        });
    }
    let emin = query.iter().copied().fold(f64::INFINITY, f64::min);
    let emax = query.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // `nemin = max(0, -3 + max(np.where(te <= emin)[0]))`,
    // `nemax = min(len(te), 3 + max(np.where(te <= emax)[0]))`, and the slice
    // `te[nemin:nemax+1]` clamps at the end of the table.
    let Some(low) = nodes_e.iter().rposition(|&node| node <= emin) else {
        return Err(ChantlerError::NoNodeBelowEmin);
    };
    let Some(high) = nodes_e.iter().rposition(|&node| node <= emax) else {
        return Err(ChantlerError::NoNodeBelowEmin);
    };
    let lo = low.saturating_sub(3);
    let hi = (high + K1).min(nodes_e.len());
    if hi - lo < K1 {
        return Err(ChantlerError::WindowTooSmall);
    }
    let te = &nodes_e[lo..hi];
    // The trimmed window is what `UnivariateSpline(te, ty, s=0)` validates
    // (strictly increasing) and what `log(te)` needs (positive); a table with
    // repeated nodes, like Cs's, makes the reference raise on windows that
    // contain them.
    if te[0] <= 0.0 || !te.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(ChantlerError::InvalidNodes);
    }
    let floor = |nodes: &[f64]| -> Vec<f64> {
        nodes
            .iter()
            .map(|&value| if value.abs() < FLOOR { FLOOR } else { value })
            .collect()
    };
    let ty1 = floor(&nodes_f1[lo..hi]);
    let ty2 = floor(&nodes_f2[lo..hi]);

    // f1: UnivariateSpline(te, ty, s=0)(energy) -- FITPACK curfit + splev.
    let (knots, coeffs) = curfit_interpolating(te, &ty1)?;
    let f1 = splev_ext0(&knots, &coeffs, &query);

    // f2: exp(interp(log(energy), log(te), log(ty))).
    let log_query: Vec<f64> = query.iter().map(|&e| e.ln()).collect();
    let log_te: Vec<f64> = te.iter().map(|&e| e.ln()).collect();
    let log_ty: Vec<f64> = ty2.iter().map(|&v| v.ln()).collect();
    let mut cursor = query.windows(2).all(|pair| pair[0] <= pair[1]).then_some(0);
    let f2 = log_query
        .iter()
        .map(|&e| numpy_interp(e, &log_te, &log_ty, cursor.as_mut()).exp())
        .collect();
    Ok((f1, f2))
}

/// FITPACK `curfit`/`fpcurf` on the `s = 0` path: the interpolating spline of
/// degree `K` through `(x, y)`, as its knot vector and B-spline coefficients
/// (`n = m + k1` of each, with `c` zero-padded to the knot length).
fn curfit_interpolating(x: &[f64], y: &[f64]) -> Result<(Vec<f64>, Vec<f64>), ChantlerError> {
    let m = x.len();
    if m < K1 {
        return Err(ChantlerError::WindowTooSmall);
    }
    let nest = m + K1;
    let n = nest;
    let mut t = vec![0.0; nest];
    // Interior knots for interpolation. The endpoint knots repeat K1 times.
    t[K1..m].copy_from_slice(&x[K / 2 + 1..m - K / 2 - 1]);
    t[..K1].fill(x[0]);
    t[m..].fill(x[m - 1]);
    let nk1 = n - K1;
    // Observation matrix a (column-major, leading dimension nest) and right-hand side z.
    let mut z = vec![0.0; nk1];
    let mut a = vec![0.0; nest * K1];
    let mut l = K1;
    for it in 1..=m {
        let xi = x[it - 1];
        let mut yi = y[it - 1];
        // Search for knot interval t(l) <= xi < t(l+1).
        while l < nk1 && xi >= t[l] {
            l += 1;
        }
        let mut h = [0.0; K1];
        fpbspl(&t, xi, l, K, &mut h);
        // Rotate the new row of the observation matrix into triangle.
        for i in 1..=K1 {
            let j = l - K1 + i;
            let piv = h[i - 1];
            if piv == 0.0 {
                continue;
            }
            let mut ccos = 0.0;
            let mut ssin = 0.0;
            fpgivs(piv, &mut a[j - 1], &mut ccos, &mut ssin);
            fprota(ccos, ssin, &mut yi, &mut z[j - 1]);
            if i == K1 {
                break;
            }
            for i1 in (i + 1)..=K1 {
                let column = i1 - i;
                fprota(ccos, ssin, &mut h[i1 - 1], &mut a[(j - 1) + column * nest]);
            }
        }
    }
    // Back substitution for the B-spline coefficients (n == nmax returns here).
    let mut c = vec![0.0; nest];
    fpback(&a, &z, nk1, K1, &mut c, nest);
    Ok((t, c))
}

/// FITPACK `fpbspl`: the `degree + 1` non-zero B-splines at
/// `t(l) <= x < t(l+1)`, stored in `h[0..=K]`.
/// The C++ Dierckx collocation recurrence uses the same arithmetic.
#[allow(clippy::assign_op_pattern, reason = "Keep the FITPACK operand order")]
fn fpbspl(t: &[f64], x: f64, l: usize, degree: usize, h: &mut [f64]) {
    let mut hh = [0.0; K];
    h[0] = 1.0;
    for j in 1..=degree {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li - 1] != t[lj - 1] {
                let f = hh[i - 1] / (t[li - 1] - t[lj - 1]);
                h[i - 1] = f * (t[li - 1] - x) + h[i - 1];
                h[i] = f * (x - t[lj - 1]);
            } else {
                h[i] = 0.0;
            }
        }
    }
}

/// FITPACK `fpgivs`: the parameters of a Givens transformation, updating the
/// pivot `ww` in place.
fn fpgivs(piv: f64, ww: &mut f64, cos: &mut f64, sin: &mut f64) {
    let one = 1.0;
    let store = piv.abs();
    let dd = if store >= *ww {
        let inner = (*ww / piv) * (*ww / piv) + one;
        store * inner.sqrt()
    } else {
        let inner = (piv / *ww) * (piv / *ww) + one;
        *ww * inner.sqrt()
    };
    *cos = *ww / dd;
    *sin = piv / dd;
    *ww = dd;
}

/// FITPACK `fprota`: apply a Givens rotation to the pair `(a, b)`.
fn fprota(c: f64, s: f64, a: &mut f64, b: &mut f64) {
    let temp = c * *a - s * *b;
    *b = c * *b + s * *a;
    *a = temp;
}

/// FITPACK `fpback`: back substitution of the triangular observation matrix
/// into the coefficient vector `c`.
fn fpback(a: &[f64], z: &[f64], n: usize, k: usize, c: &mut [f64], nest: usize) {
    for i in (0..n).rev() {
        let end = n.min(i + k);
        let terms = (1..end - i).map(|j| (&a[i + j * nest], &c[i + j]));
        c[i] = terms.fold(z[i], |value, (&row, &coefficient)| {
            -coefficient * row + value
        }) / a[i];
    }
}

/// FITPACK `splev` with `ext = 0`: evaluate the spline `(t, c)` of degree `K`
/// at every query point, extrapolating outside the knot interval.
fn splev_ext0(t: &[f64], c: &[f64], x: &[f64]) -> Vec<f64> {
    let n = t.len();
    let k1 = K1;
    let k2 = K2;
    let nk1 = n - k1;
    // ext = 0 never clamps, so tb/te only bound the search below.
    let mut l = k1;
    let mut l1 = l + 1;
    let mut y = vec![0.0; x.len()];
    for (out, &arg) in y.iter_mut().zip(x) {
        // Search for knot interval t(l) <= arg < t(l+1). `l1 == l + 1` holds
        // throughout, so `l` stays within [k1, nk1] and every index is valid.
        while l1 != k2 && arg < t[l - 1] {
            l1 = l;
            l -= 1;
        }
        while l != nk1 && arg >= t[l1 - 1] {
            l = l1;
            l1 = l + 1;
        }
        *out = fitpack_value(t, c, arg, l, K);
    }
    y
}

/// FITPACK's weighted sum at a known one-based span. In `splder`, the span
/// still refers to the full cubic knot vector and the coefficients are reduced.
fn fitpack_value(t: &[f64], c: &[f64], x: f64, span: usize, degree: usize) -> f64 {
    let mut h = [0.0; K1];
    fpbspl(t, x, span, degree, &mut h);
    let first = span - K1;
    c[first..=first + degree]
        .iter()
        .zip(h)
        .fold(0.0, |sum, (&coefficient, basis)| coefficient * basis + sum)
}

/// NumPy 2.5.5's `arr_interp` with default `left`/`right` (the end values):
/// linear interpolation of `values` at `query` over the ascending `nodes`.
fn numpy_interp(query: f64, nodes: &[f64], values: &[f64], cursor: Option<&mut usize>) -> f64 {
    if query <= nodes[0] {
        return values[0];
    }
    let last = nodes.len() - 1;
    if query >= nodes[last] {
        return values[last];
    }
    // Reflection energies are sorted. Advance the same span across adjacent
    // queries without changing NumPy's interpolation arithmetic or knot hits.
    let j = if let Some(index) = cursor {
        while nodes[*index + 1] <= query {
            *index += 1;
        }
        *index
    } else {
        nodes.partition_point(|&node| node <= query) - 1
    };
    if nodes[j] == query {
        return values[j];
    }
    let slope = (values[j + 1] - values[j]) / (nodes[j + 1] - nodes[j]);
    let mut result = slope * (query - nodes[j]) + values[j];
    if result.is_nan() {
        result = slope * (query - nodes[j + 1]) + values[j + 1];
        if result.is_nan() && values[j] == values[j + 1] {
            result = values[j];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorted_cursor_matches_unsorted_interpolation() {
        let nodes = [1., 2., 3., 4., 5., 6.];
        let f1 = [-1., -0.3, -2.1, 0.5, 0.2, 0.65];
        let f2 = [0.02, 0.025, 0.032, 0.65, 0.62, 0.6];
        let q = [1.1, 2.1, 2.2, 3.1, 4.2, 4.8, 5.1, 7.9];
        let (x, y) = chantler_f1f2(&q, &nodes, &f1, &f2).unwrap();
        let mut reversed = q;
        reversed.reverse();
        let (mut a, mut b) = chantler_f1f2(&reversed, &nodes, &f1, &f2).unwrap();
        a.reverse();
        b.reverse();
        assert_eq!(x, a);
        assert_eq!(y, b);
    }

    #[test]
    fn rejects_invalid_inputs_and_clips_the_upper_range() {
        let nodes = [1., 2., 3., 4., 5.];
        let f1 = [0., 1., 2., 3., 4.];
        let f2 = [1.; 5];
        for q in [&[][..], &[0.5], &[f64::NAN], &[f64::NEG_INFINITY]] {
            assert!(chantler_f1f2(q, &nodes, &f1, &f2).is_err());
        }
        let (a, b) = chantler_f1f2(&[1e6, 2e6, f64::INFINITY], &nodes, &f1, &f2).unwrap();
        assert_eq!(a, vec![a[0]; 3]);
        assert_eq!(b, vec![b[0]; 3]);
    }
}
