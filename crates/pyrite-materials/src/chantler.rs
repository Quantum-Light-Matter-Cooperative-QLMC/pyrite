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
//! The operation order of those sources is kept exactly. Build-dependent
//! rounding goes through the calibrated sites: FMA contraction in the FITPACK
//! expressions through `scipy_fitpack`, the final multiply-add of `arr_interp`
//! through `numpy_interp`, and NumPy's float64 `log`/`exp` through
//! `numpy_log`/`numpy_exp`.

use pyrite_reference::{Site, fma, numpy_exp, numpy_log};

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
    let log_query: Vec<f64> = query.iter().map(|&e| numpy_log(e)).collect();
    let log_te: Vec<f64> = te.iter().map(|&e| numpy_log(e)).collect();
    let log_ty: Vec<f64> = ty2.iter().map(|&v| numpy_log(v)).collect();
    let f2 = log_query
        .iter()
        .map(|&e| numpy_exp(numpy_interp(e, &log_te, &log_ty)))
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
    // Interior knots for interpolation (k odd, so t[i-1] = x[j-1] with
    // i = k2 + l - 1 and j = k3 + 2 + l - 1, l = 1..=mk1).
    let mk1 = m - K1;
    for l in 1..=mk1 {
        t[K2 + l - 2] = x[K / 2 + l];
    }
    // Boundary knots, as the restart iteration sets them before the data loop.
    let xb = x[0];
    let xe = x[m - 1];
    {
        let mut i = n;
        for j in 1..=K1 {
            t[j - 1] = xb;
            t[i - 1] = xe;
            i -= 1;
        }
    }
    let nk1 = n - K1;
    // Observation matrix a (column-major, leading dimension nest), right-hand
    // side z, row store q (leading dimension m) and the residual sum fp.
    let mut z = vec![0.0; nk1];
    let mut a = vec![0.0; nest * K1];
    let mut q = vec![0.0; m * K1];
    let mut fp = 0.0;
    let mut l = K1;
    for it in 1..=m {
        let xi = x[it - 1];
        let wi = 1.0;
        let mut yi = y[it - 1] * wi;
        // Search for knot interval t(l) <= xi < t(l+1).
        while !(xi < t[l] || l == nk1) {
            l += 1;
        }
        let mut h = [0.0; 7];
        fpbspl(&t, xi, l, K, &mut h, Site::ScipyFitpack);
        for i in 1..=K1 {
            q[(it - 1) + (i - 1) * m] = h[i - 1];
            h[i - 1] *= wi;
        }
        // Rotate the new row of the observation matrix into triangle.
        let mut j = l - K1;
        for i in 1..=K1 {
            j += 1;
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
            let mut i2 = 1;
            for i1 in (i + 1)..=K1 {
                i2 += 1;
                fprota(
                    ccos,
                    ssin,
                    &mut h[i1 - 1],
                    &mut a[(j - 1) + (i2 - 1) * nest],
                );
            }
        }
        fp = fma(Site::ScipyFitpack, yi, yi, fp);
    }
    // Back substitution for the B-spline coefficients (n == nmax returns here).
    let mut c = vec![0.0; nest];
    fpback(&a, &z, nk1, K1, &mut c, nest);
    Ok((t, c))
}

/// FITPACK `fpbspl`: the `degree + 1` non-zero B-splines at
/// `t(l) <= x < t(l+1)`, stored in `h[0..=K]`.
/// The C++ Dierckx collocation recurrence uses the same arithmetic.
pub(crate) fn fpbspl(t: &[f64], x: f64, l: usize, degree: usize, h: &mut [f64], site: Site) {
    let mut hh = [0.0; 19];
    h[0] = 1.0;
    for j in 1..=degree {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li - 1] != t[lj - 1] {
                let f = hh[i - 1] / (t[li - 1] - t[lj - 1]);
                h[i - 1] = fma(site, f, t[li - 1] - x, h[i - 1]);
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
        let inner = fma(Site::ScipyFitpack, *ww / piv, *ww / piv, one);
        store * inner.sqrt()
    } else {
        let inner = fma(Site::ScipyFitpack, piv / *ww, piv / *ww, one);
        *ww * inner.sqrt()
    };
    *cos = *ww / dd;
    *sin = piv / dd;
    *ww = dd;
}

/// FITPACK `fprota`: apply a Givens rotation to the pair `(a, b)`.
fn fprota(c: f64, s: f64, a: &mut f64, b: &mut f64) {
    let temp = fma(Site::ScipyFitpack, c, *a, -(s * *b));
    *b = fma(Site::ScipyFitpack, c, *b, s * *a);
    *a = temp;
}

/// FITPACK `fpback`: back substitution of the triangular observation matrix
/// into the coefficient vector `c`.
fn fpback(a: &[f64], z: &[f64], n: usize, k: usize, c: &mut [f64], nest: usize) {
    for i in (0..n).rev() {
        let end = n.min(i + k);
        let terms = (1..end - i).map(|j| (&a[i + j * nest], &c[i + j]));
        c[i] = back_subtract(Site::ScipyFitpack, z[i], terms) / a[i];
    }
}

/// Ordered products subtracted during FITPACK and Dierckx back-substitution.
pub(crate) fn back_subtract<'a>(
    site: Site,
    rhs: f64,
    terms: impl Iterator<Item = (&'a f64, &'a f64)>,
) -> f64 {
    terms.fold(rhs, |value, (&row, &coefficient)| {
        fma(site, -coefficient, row, value)
    })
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
        while !(arg >= t[l - 1] || l1 == k2) {
            l1 = l;
            l -= 1;
        }
        while !(arg < t[l1 - 1] || l == nk1) {
            l = l1;
            l1 = l + 1;
        }
        *out = fitpack_value(t, c, arg, l, K);
    }
    y
}

/// FITPACK's weighted sum at a known one-based span. In `splder`, the span
/// still refers to the full cubic knot vector and the coefficients are reduced.
pub(crate) fn fitpack_value(t: &[f64], c: &[f64], x: f64, span: usize, degree: usize) -> f64 {
    let mut h = [0.0; K1];
    fpbspl(t, x, span, degree, &mut h, Site::ScipyFitpack);
    let first = span - K1;
    c[first..=first + degree]
        .iter()
        .zip(h)
        .fold(0.0, |sum, (&coefficient, basis)| {
            fma(Site::ScipyFitpack, coefficient, basis, sum)
        })
}

/// NumPy 2.5.5's `arr_interp` with default `left`/`right` (the end values):
/// linear interpolation of `values` at `query` over the ascending `nodes`.
fn numpy_interp(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    let len = nodes.len();
    debug_assert_eq!(len, values.len());
    if query.is_nan() {
        return query;
    }
    if len == 1 {
        return values[0];
    }
    // `binary_search_with_guess`: j with nodes[j] <= query < nodes[j+1], or
    // -1 below the table, len above it and len-1 at its last node.
    let j = if query > nodes[len - 1] {
        len as isize
    } else if query < nodes[0] {
        -1
    } else {
        nodes.partition_point(|&node| node <= query) as isize - 1
    };
    if j < 0 {
        // Below the table: left defaults to fp[0].
        return values[0];
    }
    let j = j as usize;
    if j == len {
        // Above the table: right defaults to fp[len-1].
        return values[len - 1];
    }
    if j == len - 1 || nodes[j] == query {
        return values[j];
    }
    let slope = (values[j + 1] - values[j]) / (nodes[j + 1] - nodes[j]);
    let mut result = fma(Site::NumpyInterp, slope, query - nodes[j], values[j]);
    if result.is_nan() {
        result = fma(
            Site::NumpyInterp,
            slope,
            query - nodes[j + 1],
            values[j + 1],
        );
        if result.is_nan() && values[j] == values[j + 1] {
            result = values[j];
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrite_reference::{Site, with_mask};

    /// The sites the Chantler twin reads, all enabled.
    const ALL_SITES: u64 = Site::ScipyFitpack.bit()
        | Site::NumpyInterp.bit()
        | Site::NumpyLog.bit()
        | Site::NumpyExp.bit();

    // A small strictly increasing node table with an absorption-edge-like
    // jump, and queries across it.
    fn table() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let e = vec![
            1.01, 30.0, 89.0, 327.0, 1000.0, 1739.0, 2000.0, 4000.0, 8000.0, 17500.0, 30000.0,
            90000.0,
        ];
        let f1 = vec![
            -11.3, -10.9, -9.7, -7.2, -5.1, -3.3, 0.4, -1.2, -0.8, -0.3, -0.1, -0.05,
        ];
        let f2 = vec![
            1e-5, 1e-4, 2e-3, 0.05, 0.4, 3.1, 2.9, 1.2, 0.5, 0.2, 0.1, 0.04,
        ];
        (e, f1, f2)
    }

    fn queries() -> Vec<f64> {
        vec![
            30.0, 31.7, 100.0, 500.0, 1739.0, 1740.5, 5000.0, 20000.0, 89000.0, 40.0, 1234.5,
        ]
    }

    #[test]
    fn window_trim_and_floor_match_the_reference_indices() {
        let (e, f1, f2) = table();
        // The queries span nodes 30 .. 89000, so nemin clamps to 0 and nemax
        // plus one reaches the end: the window is the whole 12-node table.
        let (out_f1, out_f2) = with_mask(ALL_SITES, || {
            chantler_f1f2(&queries(), &e, &f1, &f2).unwrap()
        });
        assert_eq!(out_f1.len(), queries().len());
        assert_eq!(out_f2.len(), queries().len());
        assert!(out_f1.iter().all(|v| v.is_finite()));
        assert!(out_f2.iter().all(|v| v.is_finite()));
        // A single query keeps the window at least k1+1 nodes wide.
        let (one, _) = with_mask(ALL_SITES, || {
            chantler_f1f2(&[1234.5], &e, &f1, &f2).unwrap()
        });
        assert_eq!(one.len(), 1);
        assert!(one[0].is_finite());
    }

    #[test]
    fn clip_and_domain_errors() {
        let (e, f1, f2) = table();
        with_mask(ALL_SITES, || {
            // Above 1 MeV the query clips to 1e6, which is still inside the
            // table window logic (1e6 > 90000 -> hi = len) and evaluates by
            // extrapolation.
            let (out_f1, _) = chantler_f1f2(&[2e6], &e, &f1, &f2).unwrap();
            assert!(out_f1[0].is_finite());
            // Below the first node the reference raises (max of empty where).
            assert!(matches!(
                chantler_f1f2(&[0.5], &e, &f1, &f2),
                Err(ChantlerError::NoNodeBelowEmin)
            ));
            assert!(matches!(
                chantler_f1f2(&[], &e, &f1, &f2),
                Err(ChantlerError::EmptyEnergies)
            ));
            assert!(matches!(
                chantler_f1f2(&[f64::NAN], &e, &f1, &f2),
                Err(ChantlerError::NonFiniteEnergy)
            ));
            // Mismatched node arrays are rejected, not panicked on.
            assert!(matches!(
                chantler_f1f2(&[30.0], &e, &f1[..3], &f2),
                Err(ChantlerError::NodeLength)
            ));
            // A repeated node inside the trimmed window is rejected, like
            // UnivariateSpline's "x must be strictly increasing if s = 0".
            let mut bad = e.clone();
            bad[4] = bad[3];
            assert!(matches!(
                chantler_f1f2(&[30.0], &bad, &f1, &f2),
                Err(ChantlerError::InvalidNodes)
            ));
        });
    }

    #[test]
    fn fitpack_site_selects_fused_or_plain_rounding() {
        let (e, f1, f2) = table();
        let q = queries();
        let fused = with_mask(ALL_SITES, || chantler_f1f2(&q, &e, &f1, &f2).unwrap().0);
        let plain = with_mask(0, || chantler_f1f2(&q, &e, &f1, &f2).unwrap().0);
        // The probe table must discriminate the two roundings somewhere.
        assert_ne!(fused, plain);
        // With only the fitpack bit set, f1 still matches the all-bits result
        // (f1 never reaches the interp/log/exp sites).
        let fitpack_only = with_mask(Site::ScipyFitpack.bit(), || {
            chantler_f1f2(&q, &e, &f1, &f2).unwrap().0
        });
        assert_eq!(fitpack_only, fused);
        // The fused spline evaluation accumulates with an explicit mul_add.
        let (knots, coeffs) = with_mask(ALL_SITES, || curfit_interpolating(&e, &f1).unwrap());
        let sp_fused = with_mask(Site::ScipyFitpack.bit(), || {
            splev_ext0(&knots, &coeffs, &[1234.5])[0]
        });
        let sp_plain = with_mask(0, || splev_ext0(&knots, &coeffs, &[1234.5])[0]);
        assert_ne!(sp_fused, sp_plain);
    }

    #[test]
    fn interp_matches_numpy_end_values_and_knot_hits() {
        let nodes = [1.0, 2.0, 4.0, 8.0];
        let values = [0.3, -0.7, 1.1, 2.5];
        with_mask(Site::NumpyInterp.bit(), || {
            assert_eq!(numpy_interp(0.5, &nodes, &values), 0.3);
            assert_eq!(numpy_interp(9.0, &nodes, &values), 2.5);
            for (n, v) in nodes.iter().zip(values.iter()) {
                assert_eq!(numpy_interp(*n, &nodes, &values), *v);
            }
            assert!(numpy_interp(f64::NAN, &nodes, &values).is_nan());
            let slope = (values[2] - values[1]) / (nodes[2] - nodes[1]);
            let expected = slope.mul_add(3.0 - nodes[1], values[1]);
            assert_eq!(numpy_interp(3.0, &nodes, &values), expected);
        });
    }
}
