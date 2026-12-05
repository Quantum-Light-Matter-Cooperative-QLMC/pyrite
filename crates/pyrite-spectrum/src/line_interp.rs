//! Fused CPU line bracket and table gather of the batched CXR scorer
//! (`montecarlo/spectrum/cxr/_batched.py::_line_bracket`,
//! `montecarlo/spectrum/cxr/_kernels.py::_interp_index`,
//! `_log_interp_fraction`, `_interp_gather2d`, `_interp_gather1d` and
//! `_interp_elemental_mu`).
//!
//! `line_bracket` computes `(k_mag, E_res, keep, idx, frac, log_frac, below,
//! above)` in one pass over the `(rows, N_g)` pair grid; `interp_index` is its
//! bracket half alone (the in-medium root loop of `_in_medium_kinematics`);
//! `line_gather` turns one shared bracket into `(chi_re, chi_im, u_re, u_im,
//! mu)` and `gather1d` gathers one 1-D table (`delta_tab`).
//!
//! Parity rules are the crate-wide ones: every expression keeps the NumPy
//! operation order and grouping (no `mul_add`, no fast-math, `delta**2` as the
//! multiply NumPy's power ufunc evaluates it as), `np.searchsorted(side="left")`
//! as a lower bound with NaN sorted to the end, and the bounding
//! `minimum`/`maximum` of `pyrite_reference`, which follow the calibrated
//! `NumpySignedZero` site (NaN-propagating, opposite-signed zeros ordered
//! -0.0 < +0.0; see `pyrite_materials::attenuation`). `np.sum(values, axis=0)` over the element
//! axis of a C-order `(n_mu, ...)` array is a sequential outer-axis reduction,
//! not pairwise, so `mu` accumulates element 0, 1, ... in order from `0.0`.
//!
//! `f64::sqrt` lowers to the same hardware square root NumPy's float64 `sqrt`
//! ufunc uses. `f64::exp` and `f64::ln_1p` lower to the same platform libm
//! calls as NumPy's float64 `exp`/`log1p` on this build (no SVML); on other
//! platforms NumPy's float64 `exp`/`log1p` may dispatch to SIMD loops
//! (e.g. an SVML-enabled build) and differ in the last bit -- this machine is
//! the reference, as for the rest of the crate.
//!
//! The loops run through `parallel::run_parallel`: a cached rayon pool when
//! `threads > 1`, the calling thread when `threads <= 1`. Every iteration
//! writes only its own output element and keeps every intermediate in
//! per-iteration locals, so the outputs never depend on the thread count.

use crate::parallel::run_parallel;
use crate::table_search::TableSearch;
use pyrite_reference::{maximum, minimum};
use rayon::prelude::*;

/// Input-validation error of a line-interp kernel; the `pyrite-py` binding
/// maps it to a `ValueError`.
#[derive(Debug)]
pub enum LineInterpError {
    /// The tabulation grid has fewer than two nodes.
    GridTooShort,
    /// The pair arrays of one kernel disagree in length.
    PairLengths,
    /// A broadcast input (e.g. `grad2`) does not fit the pair grid.
    BroadcastShape,
    /// A table's flat length is not a whole number of rows, or the tables of
    /// one gather disagree.
    TableShape,
    /// A `table_row` entry names a row outside the coupling tables.
    TableRowOutOfRange,
    /// A bracket index falls outside `[1, n_tab - 1]`.
    IndexOutOfRange,
}

impl LineInterpError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::GridTooShort => "the tabulation grid must hold at least two nodes",
            Self::PairLengths => "the pair arrays must share one length",
            Self::BroadcastShape => "a broadcast input must be a scalar or match the pair grid",
            Self::TableShape => "a table's length must be a whole number of rows of n_tab columns",
            Self::TableRowOutOfRange => "table_row names a row outside the coupling tables",
            Self::IndexOutOfRange => "a bracket index falls outside [1, n_tab - 1]",
        }
    }
}

impl core::fmt::Display for LineInterpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for LineInterpError {}

/// `np.searchsorted(grid, x, side="left")` clipped to `[1, n - 1]`, exactly as
/// `_interp_index` computes `idx`: the lower bound (the count of grid nodes
/// strictly below `x`) with NaN sorted to the end, then `np.clip(..., 1, n-1)`.
fn searchsorted_left_clipped(grid: &[f64], x: f64) -> i64 {
    TableSearch::plain(grid).left_clipped(x)
}

/// A table `bracket_elem` searches: a plain slice (binary search) or a
/// [`TableSearch`] (its exact bucket index when built); both give the same
/// bracket.
pub(crate) trait SortedTable {
    /// The ascending table.
    fn nodes(&self) -> &[f64];
    /// `np.clip(np.searchsorted(nodes, x, side="left"), 1, n - 1)`.
    fn left_clipped(&self, x: f64) -> i64;
}

impl SortedTable for [f64] {
    fn nodes(&self) -> &[f64] {
        self
    }

    fn left_clipped(&self, x: f64) -> i64 {
        searchsorted_left_clipped(self, x)
    }
}

impl SortedTable for Vec<f64> {
    fn nodes(&self) -> &[f64] {
        self
    }

    fn left_clipped(&self, x: f64) -> i64 {
        searchsorted_left_clipped(self, x)
    }
}

impl SortedTable for TableSearch<'_> {
    fn nodes(&self) -> &[f64] {
        self.grid()
    }

    fn left_clipped(&self, x: f64) -> i64 {
        TableSearch::left_clipped(self, x)
    }
}

/// The per-element twin of `_interp_index`: the clipped `searchsorted` bracket
/// index, the blend fraction and the endpoint masks of one `x` against the
/// ascending 1-D `table`. Shared by `interp_index` and the fused in-medium
/// root of `cxr_block`, so both compute the identical bracket.
#[inline]
pub(crate) fn bracket_elem<T: SortedTable + ?Sized>(table: &T, x: f64) -> (i64, f64, bool, bool) {
    let grid = table.nodes();
    let n_tab = grid.len();
    let ix = table.left_clipped(x);
    let lo = (ix - 1) as usize;
    let hi = ix as usize;
    (
        ix,
        (x - grid[lo]) / (grid[hi] - grid[lo]),
        x <= grid[0],
        x >= grid[n_tab - 1],
    )
}

/// The per-element twin of `_interp_gather1d`: the blend `f0 + frac * (f1 - f0)`
/// with the endpoint `where`s applied in order (below first, then above)
/// against the 1-D table `f`. Shared by `gather1d` and the fused in-medium
/// root of `cxr_block`.
#[inline]
pub(crate) fn gather1d_elem(idx: i64, frac: f64, below: bool, above: bool, f: &[f64]) -> f64 {
    let n_tab = f.len();
    let b = idx as usize;
    let f0 = f[b - 1];
    let y = f0 + frac * (f[b] - f0);
    let y = if below { f[0] } else { y };
    if above { f[n_tab - 1] } else { y }
}

/// The flat index of element `(r, c)` of a `(rows, cols)` pair grid inside a
/// broadcast input of shape `(b_rows, b_cols)`, each of which is 1 or the
/// pair grid's extent.
#[inline]
fn broadcast_index(r: usize, c: usize, b_rows: usize, b_cols: usize) -> usize {
    let rr = if b_rows == 1 { 0 } else { r };
    let cc = if b_cols == 1 { 0 } else { c };
    debug_assert!(rr < b_rows && cc < b_cols);
    rr * b_cols + cc
}

/// Check a broadcast input against the `(rows, cols)` pair grid.
fn check_broadcast(len: usize, b_rows: usize, b_cols: usize, rows: usize, cols: usize) -> bool {
    len == b_rows * b_cols && (b_rows == 1 || b_rows == rows) && (b_cols == 1 || b_cols == cols)
}

#[inline]
pub(crate) fn line_energy_elem(om: f64, d: f64, g2: f64, hbarc: f64) -> (f64, f64) {
    // NumPy evaluates delta**2 as a multiply.
    let inner = 1.0 - 2.0 * d + d * d * g2;
    let arg = if g2 == 0.0 { 1.0 } else { inner };
    (om * arg.sqrt(), hbarc * om)
}

#[inline]
pub(crate) fn energy_allowed(e_res: f64, cxr: bool, lo_keep: f64, hi_keep: f64) -> bool {
    cxr & (e_res > lo_keep) & (e_res > 10.0) & (e_res < hi_keep)
}

pub(crate) fn log_spans(e_tab: &[f64], n: usize) -> Option<Vec<f64>> {
    // Evaluate the same denominator just once per interval for large blocks.
    (n >= e_tab.len()).then(|| {
        (0..e_tab.len())
            .map(|hi| {
                let lo = hi.saturating_sub(1);
                ((e_tab[hi] - e_tab[lo]) / e_tab[lo]).ln_1p()
            })
            .collect()
    })
}

#[inline]
pub(crate) fn log_fraction_elem(
    e_tab: &[f64],
    spans: Option<&[f64]>,
    hi: usize,
    energy: f64,
) -> f64 {
    let x0 = e_tab[hi - 1];
    let x1 = e_tab[hi];
    let bounded = minimum(maximum(energy, x0), x1);
    let span = match spans {
        Some(table) => table[hi],
        None => ((x1 - x0) / x0).ln_1p(),
    };
    ((bounded - x0) / x0).ln_1p() / span
}

/// The eight outputs of `line_bracket` as separate row-major arrays over the
/// `(rows, cols)` pair grid.
#[derive(Debug)]
pub struct LineBracket {
    /// `k_mag`: the refracted photon wavenumber magnitude.
    pub k_mag: Vec<f64>,
    /// `E_res`: the resonance energy `hbarc * omega_res`.
    pub e_res: Vec<f64>,
    /// `keep`: the spectral keep mask.
    pub keep: Vec<bool>,
    /// `idx`: the clipped `searchsorted` bracket index (NumPy `intp`, i64 here).
    pub idx: Vec<i64>,
    /// `frac`: the linear blend fraction.
    pub frac: Vec<f64>,
    /// `log_frac`: the `log1p` log-energy blend fraction.
    pub log_frac: Vec<f64>,
    /// `below`: `E_res <= grid[0]`.
    pub below: Vec<bool>,
    /// `above`: `E_res >= grid[-1]`.
    pub above: Vec<bool>,
}

/// `_batched._line_bracket` NumPy fallback: the refracted `|k|`, `E_res`, the
/// keep mask and the shared interpolation bracket in one pass.
///
/// `omega_res` and `delta` are the flat row-major `(rows, cols)` pair arrays;
/// `grad2`/`grad2_shape` and `cxr_electron`/`cxr_shape` broadcast against
/// them (each extent 1 or the pair grid's). `e_tab` is the ascending 1-D
/// tabulation grid with at least two nodes.
///
/// NumPy twins: `cxr/_batched.py::_line_bracket`, `cxr/_kernels.py::_interp_index`
/// and `_log_interp_fraction`. Every expression keeps the NumPy order; the
/// loop runs through `parallel::run_parallel` and writes only its own output
/// element, so the result is bit-identical for any thread count.
#[allow(clippy::too_many_arguments)]
pub fn line_bracket(
    omega_res: &[f64],
    delta: &[f64],
    grad2: &[f64],
    grad2_shape: (usize, usize),
    cxr_electron: &[bool],
    cxr_shape: (usize, usize),
    e_tab: &[f64],
    hbarc: f64,
    lo_keep: f64,
    hi_keep: f64,
    cols: usize,
    threads: usize,
) -> Result<LineBracket, LineInterpError> {
    let n = omega_res.len();
    if delta.len() != n {
        return Err(LineInterpError::PairLengths);
    }
    // `is_multiple_of(0)` is true only for `n == 0`, so this covers `cols == 0`.
    if !n.is_multiple_of(cols) {
        return Err(LineInterpError::PairLengths);
    }
    let rows = n.checked_div(cols).unwrap_or(0);
    if !check_broadcast(grad2.len(), grad2_shape.0, grad2_shape.1, rows, cols) {
        return Err(LineInterpError::BroadcastShape);
    }
    if !check_broadcast(cxr_electron.len(), cxr_shape.0, cxr_shape.1, rows, cols) {
        return Err(LineInterpError::BroadcastShape);
    }
    if e_tab.len() < 2 {
        return Err(LineInterpError::GridTooShort);
    }
    let search = TableSearch::new(e_tab, n);
    let log_span = log_spans(e_tab, n);
    let mut bracket = LineBracket {
        k_mag: vec![0.0; n],
        e_res: vec![0.0; n],
        keep: vec![false; n],
        idx: vec![0; n],
        frac: vec![0.0; n],
        log_frac: vec![0.0; n],
        below: vec![false; n],
        above: vec![false; n],
    };
    // Each output is written in place, in parallel: no interleaved buffer to
    // split afterwards on one thread.
    let outputs = (
        bracket.k_mag.par_iter_mut(),
        bracket.e_res.par_iter_mut(),
        bracket.keep.par_iter_mut(),
        bracket.idx.par_iter_mut(),
        bracket.frac.par_iter_mut(),
        bracket.log_frac.par_iter_mut(),
        bracket.below.par_iter_mut(),
        bracket.above.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs.into_par_iter().enumerate().for_each(
            |(i, (k_mag, e_res_out, keep, idx, frac, log_frac, below, above))| {
                let r = i / cols;
                let c = i % cols;
                let g2 = grad2[broadcast_index(r, c, grad2_shape.0, grad2_shape.1)];
                let (k, e_res) = line_energy_elem(omega_res[i], delta[i], g2, hbarc);
                *k_mag = k;
                *e_res_out = e_res;
                let cxr = cxr_electron[broadcast_index(r, c, cxr_shape.0, cxr_shape.1)];
                *keep = energy_allowed(e_res, cxr, lo_keep, hi_keep);
                let (ix, f, blw, abv) = bracket_elem(&search, e_res);
                *idx = ix;
                *frac = f;
                *below = blw;
                *above = abv;
                *log_frac = log_fraction_elem(e_tab, log_span.as_deref(), ix as usize, e_res);
            },
        );
    });
    Ok(bracket)
}

/// The four outputs of `interp_index`, one element per position of the flat
/// `x` array.
#[derive(Debug)]
pub struct IndexBracket {
    /// The clipped `searchsorted` bracket index (NumPy `intp`, i64 here).
    pub idx: Vec<i64>,
    /// `(x - grid[idx-1]) / (grid[idx] - grid[idx-1])`.
    pub frac: Vec<f64>,
    /// `x <= grid[0]`.
    pub below: Vec<bool>,
    /// `x >= grid[-1]`.
    pub above: Vec<bool>,
}

/// `cxr/_kernels.py::_interp_index`: the clipped `searchsorted` bracket, the
/// blend fraction and the endpoint masks of `x` against the ascending 1-D
/// `grid`.
///
/// NumPy twin: `cxr/_kernels.py::_interp_index`. The loop runs through
/// `parallel::run_parallel` and writes only its own output element, so the
/// result is bit-identical for any thread count.
pub fn interp_index(
    x: &[f64],
    grid: &[f64],
    threads: usize,
) -> Result<IndexBracket, LineInterpError> {
    let n = x.len();
    if grid.len() < 2 {
        return Err(LineInterpError::GridTooShort);
    }
    let search = TableSearch::new(grid, n);
    let mut bracket = IndexBracket {
        idx: vec![0; n],
        frac: vec![0.0; n],
        below: vec![false; n],
        above: vec![false; n],
    };
    // Each output is written in place, in parallel.
    let outputs = (
        bracket.idx.par_iter_mut(),
        bracket.frac.par_iter_mut(),
        bracket.below.par_iter_mut(),
        bracket.above.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs
            .into_par_iter()
            .enumerate()
            .for_each(|(i, (idx, frac, below, above))| {
                (*idx, *frac, *below, *above) = bracket_elem(&search, x[i]);
            });
    });
    Ok(bracket)
}

/// The five gathered tables of `line_gather` as separate row-major arrays
/// over the `(rows, cols)` pair grid.
#[derive(Debug)]
pub struct LineTables {
    /// `chi_re` at each resonance energy.
    pub chi_re: Vec<f64>,
    /// `chi_im` at each resonance energy.
    pub chi_im: Vec<f64>,
    /// `u_re` at each resonance energy.
    pub u_re: Vec<f64>,
    /// `u_im` at each resonance energy.
    pub u_im: Vec<f64>,
    /// `mu`: the summed elemental attenuation at each resonance energy.
    pub mu: Vec<f64>,
}

/// The `_interp_gather2d` blend: `f0 + frac * (f1 - f0)` with the endpoint
/// `where`s applied in order (below first, then above).
#[inline]
#[allow(clippy::too_many_arguments)]
fn gather2d(
    tab: &[f64],
    lo: usize,
    hi: usize,
    base: usize,
    n_tab: usize,
    f: f64,
    below: bool,
    above: bool,
) -> f64 {
    let f0 = tab[lo];
    let y = f0 + f * (tab[hi] - f0);
    let y = if below { tab[base] } else { y };
    if above { tab[base + n_tab - 1] } else { y }
}

#[inline]
pub(crate) fn gather_mu_elem(
    log_mu_tab: &[f64],
    n_tab: usize,
    b: usize,
    lf: f64,
    blw: bool,
    abv: bool,
) -> f64 {
    // `np.sum(values, axis=0)` over the element axis is sequential.
    let mut mu = 0.0;
    for tab in log_mu_tab.chunks_exact(n_tab) {
        let f0 = tab[b - 1];
        let log_mu = if blw {
            tab[0]
        } else if abv {
            tab[n_tab - 1]
        } else {
            f0 + lf * (tab[b] - f0)
        };
        mu += log_mu.exp();
    }
    mu
}

/// `_interp_gather_cxr_tables` NumPy fallback: the four 2-D coupling gathers
/// and the elemental `log_mu` gather-plus-`exp`-plus-sum from one shared
/// bracket, in one pass.
///
/// `idx`/`frac`/`log_frac`/`below`/`above` are the flat row-major
/// `(rows, cols)` bracket arrays (`cols == table_row.len()`); the coupling
/// tables are flat row-major `(n_rows, n_tab)` arrays and `log_mu_tab` a flat
/// row-major `(n_mu, n_tab)` one; `table_row[g]` names the table row column
/// `g` reads.
///
/// NumPy twins: `cxr/_kernels.py::_interp_gather2d` and `_interp_elemental_mu`.
/// The `mu` sum is the sequential outer-axis reduction of
/// `np.sum(values, axis=0)` (element 0, 1, ... from `0.0`), not pairwise. The
/// loop runs through `parallel::run_parallel` and writes only its own output
/// element, so the result is bit-identical for any thread count.
#[allow(clippy::too_many_arguments)]
pub fn line_gather(
    idx: &[i64],
    frac: &[f64],
    log_frac: &[f64],
    below: &[bool],
    above: &[bool],
    chi_re_tab: &[f64],
    chi_im_tab: &[f64],
    u_re_tab: &[f64],
    u_im_tab: &[f64],
    n_tab: usize,
    log_mu_tab: &[f64],
    n_mu: usize,
    table_row: &[i32],
    cols: usize,
    threads: usize,
) -> Result<LineTables, LineInterpError> {
    let n = idx.len();
    if frac.len() != n || log_frac.len() != n || below.len() != n || above.len() != n {
        return Err(LineInterpError::PairLengths);
    }
    if !n.is_multiple_of(cols) {
        return Err(LineInterpError::PairLengths);
    }
    if table_row.len() != cols {
        return Err(LineInterpError::PairLengths);
    }
    if n_tab < 2 {
        return Err(LineInterpError::GridTooShort);
    }
    for tab in [chi_re_tab, chi_im_tab, u_re_tab, u_im_tab] {
        if tab.len() % n_tab != 0 {
            return Err(LineInterpError::TableShape);
        }
    }
    let n_rows = chi_re_tab.len() / n_tab;
    if chi_im_tab.len() != chi_re_tab.len()
        || u_re_tab.len() != chi_re_tab.len()
        || u_im_tab.len() != chi_re_tab.len()
    {
        return Err(LineInterpError::TableShape);
    }
    if log_mu_tab.len() != n_mu * n_tab {
        return Err(LineInterpError::TableShape);
    }
    if table_row
        .iter()
        .any(|&row| row < 0 || row as usize >= n_rows)
    {
        return Err(LineInterpError::TableRowOutOfRange);
    }
    if idx.iter().any(|&v| v < 1 || v > (n_tab - 1) as i64) {
        return Err(LineInterpError::IndexOutOfRange);
    }
    let mut tables = LineTables {
        chi_re: vec![0.0; n],
        chi_im: vec![0.0; n],
        u_re: vec![0.0; n],
        u_im: vec![0.0; n],
        mu: vec![0.0; n],
    };
    // Each output is written in place, in parallel.
    let outputs = (
        tables.chi_re.par_iter_mut(),
        tables.chi_im.par_iter_mut(),
        tables.u_re.par_iter_mut(),
        tables.u_im.par_iter_mut(),
        tables.mu.par_iter_mut(),
    );
    run_parallel(threads, || {
        outputs.into_par_iter().enumerate().for_each(
            |(i, (chi_re, chi_im, u_re, u_im, mu_out))| {
                let g = i % cols;
                let base = table_row[g] as usize * n_tab;
                let b = idx[i] as usize;
                let lo = base + b - 1;
                let hi = base + b;
                let f = frac[i];
                let blw = below[i];
                let abv = above[i];
                *chi_re = gather2d(chi_re_tab, lo, hi, base, n_tab, f, blw, abv);
                *chi_im = gather2d(chi_im_tab, lo, hi, base, n_tab, f, blw, abv);
                *u_re = gather2d(u_re_tab, lo, hi, base, n_tab, f, blw, abv);
                *u_im = gather2d(u_im_tab, lo, hi, base, n_tab, f, blw, abv);
                *mu_out = gather_mu_elem(log_mu_tab, n_tab, b, log_frac[i], blw, abv);
            },
        );
    });
    Ok(tables)
}

/// `cxr/_kernels.py::_interp_gather1d`: the single-table gather+blend of the
/// shared bracket against the 1-D table `f` (the `delta_tab` column).
///
/// The loop runs through `parallel::run_parallel` and writes only its own
/// output element, so the result is bit-identical for any thread count.
pub fn gather1d(
    idx: &[i64],
    frac: &[f64],
    below: &[bool],
    above: &[bool],
    f: &[f64],
    threads: usize,
) -> Result<Vec<f64>, LineInterpError> {
    let n = idx.len();
    if frac.len() != n || below.len() != n || above.len() != n {
        return Err(LineInterpError::PairLengths);
    }
    let n_tab = f.len();
    if n_tab < 2 {
        return Err(LineInterpError::GridTooShort);
    }
    if idx.iter().any(|&v| v < 1 || v > (n_tab - 1) as i64) {
        return Err(LineInterpError::IndexOutOfRange);
    }
    let mut out = vec![0.0; n];
    run_parallel(threads, || {
        out.par_iter_mut().enumerate().for_each(|(i, o)| {
            *o = gather1d_elem(idx[i], frac[i], below[i], above[i], f);
        });
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyrite_reference::{Site, with_mask};

    fn grid() -> Vec<f64> {
        vec![1.0, 2.0, 4.0, 8.0, 16.0]
    }

    #[test]
    fn searchsorted_matches_numpy_ordering() {
        let g = grid();
        // side="left" lower bound; NaN sorts to the end; then clip to [1, 4].
        assert_eq!(searchsorted_left_clipped(&g, f64::NAN), 4);
        assert_eq!(searchsorted_left_clipped(&g, f64::NEG_INFINITY), 1);
        assert_eq!(searchsorted_left_clipped(&g, 0.5), 1);
        assert_eq!(searchsorted_left_clipped(&g, 1.0), 1); // clipped from 0
        assert_eq!(searchsorted_left_clipped(&g, 2.0), 1); // exact hit: side="left"
        assert_eq!(searchsorted_left_clipped(&g, 3.0), 2);
        assert_eq!(searchsorted_left_clipped(&g, 16.0), 4);
        assert_eq!(searchsorted_left_clipped(&g, 100.0), 4); // clipped from 5
        assert_eq!(searchsorted_left_clipped(&g, -0.0), 1);
    }

    #[test]
    fn minimum_maximum_match_numpy_semantics() {
        with_mask(Site::NumpySignedZero.bit(), || {
            assert!(minimum(-0.0, 0.0).is_sign_negative());
            assert!(minimum(0.0, -0.0).is_sign_negative());
            assert!(maximum(-0.0, 0.0).is_sign_positive());
            assert!(maximum(0.0, -0.0).is_sign_positive());
            assert!(minimum(f64::NAN, 1.0).is_nan());
            assert!(minimum(1.0, f64::NAN).is_nan());
            assert!(maximum(f64::NAN, 1.0).is_nan());
            assert!(maximum(1.0, f64::NAN).is_nan());
            assert_eq!(minimum(1.0, 2.0), 1.0);
            assert_eq!(maximum(1.0, 2.0), 2.0);
        });
    }

    #[test]
    fn bracket_is_thread_count_invariant() {
        with_mask(Site::NumpySignedZero.bit(), || {
            let g = grid();
            let n = 64;
            let omega: Vec<f64> = (0..n).map(|i| 0.5 + i as f64 * 0.25).collect();
            let delta: Vec<f64> = (0..n).map(|i| 1.0e-6 * (i as f64 - 20.0)).collect();
            let cxr = vec![true; n];
            // Two grad2 variants: all zeros (the guard branch) and a mix with a
            // zero and a NaN.
            let grad2_zero = vec![0.0; n];
            let mut grad2_some: Vec<f64> = (0..n).map(|i| i as f64 * 0.01).collect();
            grad2_some[3] = 0.0;
            grad2_some[5] = f64::NAN;
            for g2 in [&grad2_zero[..], &grad2_some[..]] {
                let mut reference: Option<LineBracket> = None;
                for threads in [1usize, 2, 7] {
                    let got = line_bracket(
                        &omega,
                        &delta,
                        g2,
                        (1, n),
                        &cxr,
                        (1, n),
                        &g,
                        1.0,
                        0.5,
                        20.0,
                        n,
                        threads,
                    )
                    .expect("valid inputs");
                    match &reference {
                        None => reference = Some(got),
                        Some(want) => {
                            // Bit comparison: the NaN grad2 element is NaN in both.
                            assert_eq!(
                                got.k_mag.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                want.k_mag.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            assert_eq!(got.e_res, want.e_res);
                            assert_eq!(got.keep, want.keep);
                            assert_eq!(got.idx, want.idx);
                            assert_eq!(
                                got.frac.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                want.frac.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                            assert_eq!(
                                got.log_frac.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                                want.log_frac
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>()
                            );
                            assert_eq!(got.below, want.below);
                            assert_eq!(got.above, want.above);
                        }
                    }
                }
            }
            let got = line_bracket(
                &omega,
                &delta,
                &grad2_some,
                (1, n),
                &cxr,
                (1, n),
                &g,
                1.0,
                0.5,
                20.0,
                n,
                1,
            )
            .expect("valid inputs");
            // The grad2 == 0.0 element takes the 1.0 branch: k_mag == omega * 1.0.
            assert_eq!(got.k_mag[3], omega[3] * 1.0f64.sqrt());
            // NaN grad2 propagates through the else branch.
            assert!(got.k_mag[5].is_nan());
        });
    }

    #[test]
    fn gather_matches_blend_and_sequential_mu() {
        let n_tab = 5;
        let chi_re: Vec<f64> = (0..2 * n_tab).map(|i| i as f64 * 0.5).collect();
        let chi_im: Vec<f64> = (0..2 * n_tab).map(|i| -(i as f64)).collect();
        let u_re: Vec<f64> = (0..2 * n_tab).map(|i| 2.0 * i as f64).collect();
        let u_im: Vec<f64> = (0..2 * n_tab).map(|i| 0.25 * i as f64).collect();
        let n_mu = 3;
        let log_mu: Vec<f64> = (0..n_mu * n_tab).map(|i| -3.0 + 0.1 * i as f64).collect();
        let table_row = vec![1i32, 0, 1];
        let cols = 3;
        let idx = vec![1i64, 3, 4, 2, 2, 4];
        let frac: Vec<f64> = (0..6).map(|i| 0.1 * i as f64).collect();
        let log_frac: Vec<f64> = (0..6).map(|i| 0.05 * i as f64).collect();
        let below = vec![true, false, false, false, false, false];
        let above = vec![false, false, false, false, false, true];
        let mut reference: Option<LineTables> = None;
        for threads in [1usize, 2, 7] {
            let got = line_gather(
                &idx, &frac, &log_frac, &below, &above, &chi_re, &chi_im, &u_re, &u_im, n_tab,
                &log_mu, n_mu, &table_row, cols, threads,
            )
            .expect("valid inputs");
            match &reference {
                None => reference = Some(got),
                Some(want) => {
                    assert_eq!(got.chi_re, want.chi_re);
                    assert_eq!(got.chi_im, want.chi_im);
                    assert_eq!(got.u_re, want.u_re);
                    assert_eq!(got.u_im, want.u_im);
                    assert_eq!(got.mu, want.mu);
                }
            }
        }
        let want = reference.expect("a reference run");
        // below[0]: the endpoint where picks table column 0 of row 1.
        assert_eq!(want.chi_re[0], chi_re[n_tab]);
        // above[5]: the endpoint where picks the last column of row 1.
        assert_eq!(want.u_im[5], u_im[2 * n_tab - 1]);
        // below[0] overrides every element to exp(log_mu_tab[element, 0]), so
        // mu is the sequential sum of those exponentials from 0.0.
        let mut mu0 = 0.0;
        for el in 0..n_mu {
            mu0 += log_mu[el * n_tab].exp();
        }
        assert_eq!(want.mu[0], mu0);
    }

    #[test]
    fn gather1d_blend_and_endpoints() {
        let f = vec![10.0, 20.0, 40.0, 80.0];
        let idx = vec![1i64, 2, 3];
        let frac = vec![0.25, 0.5, 0.75];
        let below = vec![true, false, false];
        let above = vec![false, false, true];
        let mut reference: Option<Vec<f64>> = None;
        for threads in [1usize, 2, 7] {
            let got = gather1d(&idx, &frac, &below, &above, &f, threads).expect("valid inputs");
            match &reference {
                None => reference = Some(got),
                Some(want) => assert_eq!(&got, want),
            }
        }
        let got = reference.expect("a reference run");
        assert_eq!(got[0], 10.0);
        assert_eq!(got[1], 20.0 + 0.5 * (40.0 - 20.0));
        assert_eq!(got[2], 80.0);
    }

    #[test]
    fn invalid_inputs_are_errors_not_panics() {
        let g = grid();
        assert!(matches!(
            interp_index(&[1.0], &[1.0], 1),
            Err(LineInterpError::GridTooShort)
        ));
        assert!(matches!(
            line_bracket(
                &[1.0, 2.0],
                &[1.0],
                &[0.0],
                (1, 1),
                &[true],
                (1, 1),
                &g,
                1.0,
                0.0,
                2.0,
                2,
                1
            ),
            Err(LineInterpError::PairLengths)
        ));
        assert!(matches!(
            line_bracket(
                &[1.0, 2.0],
                &[1.0, 2.0],
                &[0.0, 0.0, 0.0],
                (1, 3),
                &[true],
                (1, 1),
                &g,
                1.0,
                0.0,
                2.0,
                2,
                1
            ),
            Err(LineInterpError::BroadcastShape)
        ));
        let tabs = vec![0.0; 2 * 5];
        assert!(matches!(
            line_gather(
                &[1],
                &[0.5],
                &[0.25],
                &[false],
                &[false],
                &tabs,
                &tabs,
                &tabs,
                &tabs,
                5,
                &tabs,
                2,
                &[2],
                1,
                1
            ),
            Err(LineInterpError::TableRowOutOfRange)
        ));
        assert!(matches!(
            line_gather(
                &[9],
                &[0.5],
                &[0.25],
                &[false],
                &[false],
                &tabs,
                &tabs,
                &tabs,
                &tabs,
                5,
                &tabs,
                2,
                &[0],
                1,
                1
            ),
            Err(LineInterpError::IndexOutOfRange)
        ));
        assert!(matches!(
            gather1d(&[0], &[0.5], &[false], &[false], &g, 1),
            Err(LineInterpError::IndexOutOfRange)
        ));
    }
}
