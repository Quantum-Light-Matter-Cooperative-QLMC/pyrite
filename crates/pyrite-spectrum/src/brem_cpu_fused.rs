//! Fused BremsLib bremsstrahlung CPU reduction kernels
//! (`montecarlo/spectrum/_brem_cpu_fused.py`).
//!
//! Bit-exact port of the Numba kernels `_lower_node`, `_scaled_along`,
//! `_cross_section`, `_transmission`, `_reduced`, `_spectrum_tile` and
//! `_band_rows`. Per-cell arithmetic follows the portable expressions
//! operation for operation: nothing is reassociated, simplified or factored,
//! and Rust never fuses a multiply and an add on its own (no `mul_add`, no
//! fast-math exists in Rust). `f64::hypot`, `f64::exp`, `f64::exp_m1` and
//! `f64::abs` lower to the same platform libm calls Numba's `np.hypot`,
//! `np.exp`, `np.expm1` and `abs` lower to, so results are machine-dependent
//! exactly as the Numba results are. Python's `max`/`min` keep their
//! NaN/-0.0 semantics (`py_max`/`py_min` below), and the `prange` loops run
//! through the `parallel::for_each_mut` helper over disjoint output slices
//! (cached rayon pool at `threads > 1`, plain iterator inline at
//! `threads <= 1`): each iteration of `_spectrum_tile` (over photon bins) and
//! of `_band_rows` (over rows) writes only its own `out` element and keeps
//! every sum in per-iteration locals, so no value is reduced across iterations
//! and the result is bit-identical for any thread count.
//!
//! Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression

use std::fmt;

use crate::parallel::for_each_mut;

/// `_MB_CM2` = 1.0e-27 (one millibarn in cm²), pinned by its exact bit pattern.
pub const MB_CM2: f64 = f64::from_bits(0x3a53_ce9a_36f2_3c10);

/// `_ELECTRON_REST_EV` = 510998.95, pinned by its exact bit pattern.
pub const ELECTRON_REST_EV: f64 = f64::from_bits(0x411f_305b_cccc_cccd);

/// `_FOUR_PI` = 4.0 * np.pi, pinned by its exact bit pattern.
pub const FOUR_PI: f64 = f64::from_bits(0x4029_21fb_5444_2d18);

/// Python `max(a, b)`: `b` only when `b > a`, so NaN stays `a` and -0.0
/// compares as 0.0, exactly as CPython's two-argument `max`.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python `min(a, b)`: `b` only when `b < a`, so NaN stays `a`.
fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Input-validation error of a bremsstrahlung kernel; the `pyrite-py` binding
/// maps it to a `ValueError`.
#[derive(Debug)]
pub enum BremError {
    /// The `rows` arrays disagree with the declared shapes.
    RowsShape,
    /// The node grid holds fewer than two nodes.
    NodeGridTooSmall,
    /// No layers in `path_start`/`path_end`.
    NoLayers,
    /// The `table` arrays disagree with the element/node counts.
    TableShape,
    /// An element/row/bin index is out of range.
    IndexRange,
    /// The lower node bracket is outside the node grid.
    LowerNodeRange,
    /// `values` does not hold the `(el, r)` node row.
    ValuesShape,
    /// `weight` is not an `(n_el, n_rows)` array.
    WeightShape,
    /// `layer_mu` is not an `(n_layers, n_e)` array.
    LayerMuShape,
    /// `band_q` does not match the grid length.
    BandQShape,
    /// `out` does not match the expected length.
    OutLength,
    /// `first`/`stop` lie outside the row range.
    TileRange,
}

impl BremError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::RowsShape => "rows arrays must match the (n_el, n_rows[, n_nodes]) shapes",
            Self::NodeGridTooSmall => "the k/T node grid must hold at least two nodes",
            Self::NoLayers => "path_start and path_end must hold at least one layer",
            Self::TableShape => "table arrays must match the (n_el, n_nodes) and n_el shapes",
            Self::IndexRange => "element, row or bin index out of range",
            Self::LowerNodeRange => "lower node outside the k/T node grid",
            Self::ValuesShape => "values does not hold the (el, r) node row",
            Self::WeightShape => "weight must be an (n_el, n_rows) array",
            Self::LayerMuShape => "layer_mu must be an (n_layers, n_E) array",
            Self::BandQShape => "band_q must match the E_grid length",
            Self::OutLength => "out must match the expected length",
            Self::TileRange => "first and stop must lie within the row range",
        }
    }
}

impl fmt::Display for BremError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for BremError {}

/// The Numba `rows` tuple of `_brem_cpu_fused.py`, borrowed row-major:
/// `(T_keV, fraction, top_lo, top_hi, lower_values, upper_values, start, end)`.
#[derive(Clone, Copy, Debug)]
pub struct Rows<'a> {
    /// `rows[0]`: incident kinetic energies `T_keV`, `n_rows` entries.
    pub t_kev: &'a [f64],
    /// `rows[1]`: `ln T` blend fraction, row-major `(n_el, n_rows)`.
    pub fraction: &'a [f64],
    /// `rows[2]`: held top node of the lower energy row, `(n_el, n_rows)`.
    pub top_lo: &'a [f64],
    /// `rows[3]`: held top node of the upper energy row, `(n_el, n_rows)`.
    pub top_hi: &'a [f64],
    /// `rows[4]`: lower-row node values, `(n_el, n_rows, n_nodes)`.
    pub lower_values: &'a [f64],
    /// `rows[5]`: upper-row node values, `(n_el, n_rows, n_nodes)`.
    pub upper_values: &'a [f64],
    /// `rows[6]`: `path_start`, row-major `(n_rows, n_layers)`.
    pub start: &'a [f64],
    /// `rows[7]`: `path_end`, row-major `(n_rows, n_layers)`.
    pub end: &'a [f64],
    /// Element count (`weight.shape[0]`).
    pub n_el: usize,
    /// Row count (`weight.shape[1]`).
    pub n_rows: usize,
    /// `k/T` node count per element (`nominal.shape[1]`).
    pub n_nodes: usize,
    /// Layer count (`layer_mu.shape[0]`).
    pub n_layers: usize,
}

impl Rows<'_> {
    /// Check every array length against the declared shapes.
    pub fn validate(&self) -> Result<(), BremError> {
        let n_el = self.n_el;
        let n_rows = self.n_rows;
        let n_nodes = self.n_nodes;
        let n_layers = self.n_layers;
        let el_rows = n_el.checked_mul(n_rows).ok_or(BremError::RowsShape)?;
        let el_rows_nodes = el_rows.checked_mul(n_nodes).ok_or(BremError::RowsShape)?;
        let rows_layers = n_rows.checked_mul(n_layers).ok_or(BremError::RowsShape)?;
        if self.t_kev.len() != n_rows
            || self.fraction.len() != el_rows
            || self.top_lo.len() != el_rows
            || self.top_hi.len() != el_rows
            || self.lower_values.len() != el_rows_nodes
            || self.upper_values.len() != el_rows_nodes
            || self.start.len() != rows_layers
            || self.end.len() != rows_layers
        {
            return Err(BremError::RowsShape);
        }
        if n_nodes < 2 {
            return Err(BremError::NodeGridTooSmall);
        }
        if n_layers < 1 {
            return Err(BremError::NoLayers);
        }
        Ok(())
    }
}

/// The Numba `table` tuple of `_brem_cpu_fused.py`, borrowed row-major:
/// `(nominal, Z, plasma_eV)`.
#[derive(Clone, Copy, Debug)]
pub struct Table<'a> {
    /// `table[0]`: nominal `k/T` nodes, row-major `(n_el, n_nodes)`.
    pub nominal: &'a [f64],
    /// `table[1]`: atomic numbers, `n_el` entries.
    pub z: &'a [f64],
    /// `table[2]`: plasma energy in eV (the scalar third tuple element).
    pub plasma_ev: f64,
}

/// Check the `table` arrays against the element and node counts.
fn validate_table(table: &Table<'_>, n_el: usize, n_nodes: usize) -> Result<(), BremError> {
    let len = n_el.checked_mul(n_nodes).ok_or(BremError::TableShape)?;
    if table.z.len() != n_el || table.nominal.len() != len {
        return Err(BremError::TableShape);
    }
    Ok(())
}

/// The `(el, r)` base offset into a row-major `(n_el, n_rows, n_nodes)` array.
fn row_base(el: usize, r: usize, n_rows: usize, n_nodes: usize) -> Option<usize> {
    el.checked_mul(n_rows)?.checked_add(r)?.checked_mul(n_nodes)
}

/// `_lower_node`: `searchsorted(nominal[1:-1], reduced, side="right")` by
/// bisection. A grid shorter than two nodes yields 0, as the Numba twin's
/// `hi = shape[0] - 2 < 0` loop does.
///
/// Numba twin: `_brem_cpu_fused.py::_lower_node`.
#[must_use]
pub fn lower_node(reduced: f64, nominal: &[f64]) -> usize {
    let mut lo = 0usize;
    let mut hi = nominal.len().saturating_sub(2);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if nominal[mid + 1] <= reduced {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `_scaled_along`: `_along_reduced_energy` for one element row at one `k/T`
/// node bracket. `values` is the row-major `(n_el, n_rows, n_nodes)` array,
/// `nominal` the element's own `(n_nodes,)` node grid.
///
/// Numba twin: `_brem_cpu_fused.py::_scaled_along`.
#[allow(clippy::too_many_arguments)]
pub fn scaled_along(
    reduced: f64,
    lower: usize,
    top: f64,
    values: &[f64],
    el: usize,
    r: usize,
    nominal: &[f64],
    n_rows: usize,
    n_nodes: usize,
) -> Result<f64, BremError> {
    if n_nodes < 2 || nominal.len() != n_nodes {
        return Err(BremError::NodeGridTooSmall);
    }
    if lower + 2 > n_nodes {
        return Err(BremError::LowerNodeRange);
    }
    let base = row_base(el, r, n_rows, n_nodes).ok_or(BremError::ValuesShape)?;
    if base
        .checked_add(n_nodes)
        .is_none_or(|end| end > values.len())
    {
        return Err(BremError::ValuesShape);
    }
    Ok(scaled_along_cell(
        reduced,
        lower,
        top,
        &values[base..base + n_nodes],
        nominal,
    ))
}

/// `_scaled_along` cell, with `values` already the `(el, r)` node row.
// The if-chain mirrors the Python clamp exactly (NaN passes through, -0.0
// stays -0.0), so `f64::clamp` is deliberately not used.
#[allow(clippy::manual_clamp)]
fn scaled_along_cell(reduced: f64, lower: usize, top: f64, values: &[f64], nominal: &[f64]) -> f64 {
    let x0 = nominal[lower];
    let x1 = if lower == nominal.len() - 2 {
        top
    } else {
        nominal[lower + 1]
    };
    let mut fraction = (reduced - x0) / (x1 - x0);
    if fraction < 0.0 {
        fraction = 0.0;
    } else if fraction > 1.0 {
        fraction = 1.0;
    }
    let v0 = values[lower];
    v0 + fraction * (values[lower + 1] - v0)
}

/// `_reduced`: `k/T` of row `r`, or `-1` outside the physical `0 < k <= T`.
///
/// Numba twin: `_brem_cpu_fused.py::_reduced`.
pub fn reduced(r: usize, k: f64, rows: &Rows<'_>) -> Result<f64, BremError> {
    rows.validate()?;
    if r >= rows.n_rows {
        return Err(BremError::IndexRange);
    }
    Ok(reduced_cell(r, k, rows))
}

/// `_reduced` cell on a validated `rows`.
fn reduced_cell(r: usize, k: f64, rows: &Rows<'_>) -> f64 {
    let reduced = k / py_max(rows.t_kev[r] * 1.0e3, 1.0e-30);
    if k > 0.0 && reduced <= 1.0 {
        return reduced;
    }
    -1.0
}

/// `_cross_section`: portable `4 pi d2sigma/(dk dOmega)` [cm²/eV/sr] of
/// element `el`, row `r`.
///
/// Numba twin: `_brem_cpu_fused.py::_cross_section`.
///
/// Validation: bremslib-angular-model, dielectric-suppression
pub fn cross_section(
    el: usize,
    r: usize,
    k: f64,
    reduced: f64,
    rows: &Rows<'_>,
    table: &Table<'_>,
) -> Result<f64, BremError> {
    rows.validate()?;
    validate_table(table, rows.n_el, rows.n_nodes)?;
    if el >= rows.n_el || r >= rows.n_rows {
        return Err(BremError::IndexRange);
    }
    let base = row_base(el, r, rows.n_rows, rows.n_nodes).ok_or(BremError::ValuesShape)?;
    Ok(cross_section_cell(base, el, r, k, reduced, rows, table))
}

/// `_cross_section` cell on validated inputs; `base` is the `(el, r)` offset
/// into the `(n_el, n_rows, n_nodes)` value arrays, which `rows.validate`
/// plus the range checks make overflow-free.
fn cross_section_cell(
    base: usize,
    el: usize,
    r: usize,
    k: f64,
    reduced: f64,
    rows: &Rows<'_>,
    table: &Table<'_>,
) -> f64 {
    let n_nodes = rows.n_nodes;
    let grid = &table.nominal[el * n_nodes..(el + 1) * n_nodes];
    let lower = lower_node(reduced, grid);
    let lo = scaled_along_cell(
        reduced,
        lower,
        rows.top_lo[el * rows.n_rows + r],
        &rows.lower_values[base..base + n_nodes],
        grid,
    );
    let hi = scaled_along_cell(
        reduced,
        lower,
        rows.top_hi[el * rows.n_rows + r],
        &rows.upper_values[base..base + n_nodes],
        grid,
    );
    let scaled = lo + rows.fraction[el * rows.n_rows + r] * (hi - lo);
    let mut dsig = FOUR_PI * (scaled * MB_CM2 * table.z[el] * table.z[el] / py_max(k, 1.0e-30));
    if table.plasma_ev > 0.0 {
        let scale = (1.0 + rows.t_kev[r] * 1.0e3 / ELECTRON_REST_EV) * table.plasma_ev;
        let ratio = k / k.hypot(scale);
        dsig *= ratio * ratio;
    }
    dsig
}

/// `_transmission`: `segment_escape.mean_transmission` of row `r` at bin `e`;
/// `layer_mu` is the row-major `(n_layers, n_e)` attenuation array.
///
/// Numba twin: `_brem_cpu_fused.py::_transmission`.
///
/// Validation: segment-escape-average
pub fn transmission(
    r: usize,
    e: usize,
    rows: &Rows<'_>,
    layer_mu: &[f64],
    n_e: usize,
) -> Result<f64, BremError> {
    rows.validate()?;
    check_layer_mu(layer_mu, rows.n_layers, n_e)?;
    if r >= rows.n_rows || e >= n_e {
        return Err(BremError::IndexRange);
    }
    Ok(transmission_cell(r, e, rows, layer_mu, n_e))
}

/// Check `layer_mu` against the layer and bin counts.
fn check_layer_mu(layer_mu: &[f64], n_layers: usize, n_e: usize) -> Result<usize, BremError> {
    if n_e == 0 {
        return if layer_mu.is_empty() {
            Ok(0)
        } else {
            Err(BremError::LayerMuShape)
        };
    }
    let n_mu = layer_mu.len() / n_e;
    if n_mu != n_layers || n_mu * n_e != layer_mu.len() {
        return Err(BremError::LayerMuShape);
    }
    Ok(n_mu)
}

/// `_transmission` cell on validated inputs.
fn transmission_cell(r: usize, e: usize, rows: &Rows<'_>, layer_mu: &[f64], n_e: usize) -> f64 {
    let n_layers = rows.n_layers;
    let start = &rows.start[r * n_layers..(r + 1) * n_layers];
    let end = &rows.end[r * n_layers..(r + 1) * n_layers];
    let mut tau0 = start[0] * layer_mu[e];
    let mut tau1 = end[0] * layer_mu[e];
    for layer in 1..n_layers {
        tau0 += start[layer] * layer_mu[layer * n_e + e];
        tau1 += end[layer] * layer_mu[layer * n_e + e];
    }
    let lo_tau = py_min(tau0, tau1);
    let d = (tau1 - tau0).abs();
    let ratio = if d > 1.0e-4 {
        -(-d).exp_m1() / d
    } else {
        1.0 - 0.5 * d + d * d / 6.0
    };
    (-lo_tau).exp() * ratio
}

/// `_spectrum_tile`: `out[e] = out[e] + sum_{r in [first, stop)} sum_el
/// weight[el, r] * (dsig * transmission)` per photon bin `e`.
///
/// Numba twin: `_brem_cpu_fused.py::_spectrum_tile`
/// (`@njit(parallel=True, cache=True)`). The `prange` over photon bins runs
/// through `parallel::for_each_mut` — a cached rayon pool when `threads > 1`,
/// a plain iterator on the calling thread when `threads <= 1`: each iteration
/// reads only its own `out[e]`, keeps `acc` in a per-iteration local and
/// writes only `out[e]`, so no value is reduced across iterations and the
/// result is bit-identical for any thread count.
///
/// `weight` is the row-major `(n_el, n_rows)` array, `layer_mu` the
/// row-major `(n_layers, n_e)` array, `out` the `(n_e,)` spectrum updated in
/// place.
///
/// Validation: bremslib-angular-model
#[allow(clippy::too_many_arguments)]
pub fn spectrum_tile(
    rows: &Rows<'_>,
    weight: &[f64],
    first: usize,
    stop: usize,
    e_grid: &[f64],
    layer_mu: &[f64],
    table: &Table<'_>,
    out: &mut [f64],
    threads: usize,
) -> Result<(), BremError> {
    rows.validate()?;
    validate_table(table, rows.n_el, rows.n_nodes)?;
    let n_el = rows.n_el;
    let n_rows = rows.n_rows;
    let n_nodes = rows.n_nodes;
    let n_e = e_grid.len();
    if weight.len() != n_el.checked_mul(n_rows).ok_or(BremError::WeightShape)? {
        return Err(BremError::WeightShape);
    }
    check_layer_mu(layer_mu, rows.n_layers, n_e)?;
    if out.len() != n_e {
        return Err(BremError::OutLength);
    }
    if first > n_rows || stop > n_rows {
        return Err(BremError::TileRange);
    }
    for_each_mut(threads, out, |e, out_e| {
        let k = e_grid[e];
        let mut acc = *out_e;
        for r in first..stop {
            let reduced = reduced_cell(r, k, rows);
            if reduced < 0.0 {
                continue;
            }
            let transmission = transmission_cell(r, e, rows, layer_mu, n_e);
            for el in 0..n_el {
                let base = (el * n_rows + r) * n_nodes;
                let dsig = cross_section_cell(base, el, r, k, reduced, rows, table);
                acc += weight[el * n_rows + r] * (dsig * transmission);
            }
        }
        *out_e = acc;
    });
    Ok(())
}

/// `_band_rows`: `out[r] = out[r] + sum_el weight[el, r] * acc[el]` with
/// `acc[el] = sum_E dsig * transmission * band_q[e]` per row `r`.
///
/// Numba twin: `_brem_cpu_fused.py::_band_rows`
/// (`@njit(parallel=True, cache=True)`). The `prange` over rows runs through
/// `parallel::for_each_mut` — a cached rayon pool when `threads > 1`, a plain
/// iterator on the calling thread when `threads <= 1`: each iteration writes
/// only its own `out[r]` and keeps `acc` and `total` in per-iteration locals,
/// so no value is reduced across iterations and the result is bit-identical
/// for any thread count.
///
/// `weight` is the row-major `(n_el, n_rows)` array, `band_q` and `e_grid`
/// the `(n_e,)` arrays, `layer_mu` the row-major `(n_layers, n_e)` array,
/// `out` the `(n_rows,)` band array updated in place.
///
/// Validation: bremslib-angular-model
#[allow(clippy::too_many_arguments)]
pub fn band_rows(
    rows: &Rows<'_>,
    weight: &[f64],
    band_q: &[f64],
    e_grid: &[f64],
    layer_mu: &[f64],
    table: &Table<'_>,
    out: &mut [f64],
    threads: usize,
) -> Result<(), BremError> {
    rows.validate()?;
    validate_table(table, rows.n_el, rows.n_nodes)?;
    let n_el = rows.n_el;
    let n_rows = rows.n_rows;
    let n_nodes = rows.n_nodes;
    let n_e = e_grid.len();
    if weight.len() != n_el.checked_mul(n_rows).ok_or(BremError::WeightShape)? {
        return Err(BremError::WeightShape);
    }
    if band_q.len() != n_e {
        return Err(BremError::BandQShape);
    }
    check_layer_mu(layer_mu, rows.n_layers, n_e)?;
    if out.len() != n_rows {
        return Err(BremError::OutLength);
    }
    for_each_mut(threads, out, |r, out_r| {
        let mut acc = vec![0.0; n_el];
        for e in 0..n_e {
            let k = e_grid[e];
            let reduced = reduced_cell(r, k, rows);
            if reduced < 0.0 {
                continue;
            }
            let transmission = transmission_cell(r, e, rows, layer_mu, n_e);
            for (el, acc_el) in acc.iter_mut().enumerate() {
                let base = (el * n_rows + r) * n_nodes;
                let dsig = cross_section_cell(base, el, r, k, reduced, rows, table);
                *acc_el += dsig * transmission * band_q[e];
            }
        }
        let mut total = *out_r;
        for el in 0..n_el {
            total += weight[el * n_rows + r] * acc[el];
        }
        *out_r = total;
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grid() -> Vec<f64> {
        // The staged 18-node k/T grid of `pyrite._bremslib_table`.
        [
            0.0, 0.004, 0.01, 0.02, 0.035, 0.06, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
            0.975, 1.0,
        ]
        .to_vec()
    }

    fn rows_fixture(n_el: usize, n_rows: usize, n_layers: usize) -> (Vec<f64>, Rows<'static>) {
        let n_nodes = 18;
        // The `table` nominal grid, tiled per element.
        let mut nominal = Vec::with_capacity(n_el * n_nodes);
        for _ in 0..n_el {
            nominal.extend(grid());
        }
        let t_kev: Vec<f64> = (0..n_rows).map(|r| 10.0 + 17.0 * r as f64).collect();
        let fraction = vec![0.25; n_el * n_rows];
        let top_lo = vec![0.9999; n_el * n_rows];
        let top_hi = vec![0.99995; n_el * n_rows];
        let lower_values: Vec<f64> = (0..n_el * n_rows * n_nodes)
            .map(|i| 1.0e-3 * (i as f64 + 1.0))
            .collect();
        let upper_values: Vec<f64> = (0..n_el * n_rows * n_nodes)
            .map(|i| 2.0e-3 * (i as f64 + 1.0))
            .collect();
        let start = vec![0.5; n_rows * n_layers];
        let end = vec![0.7; n_rows * n_layers];
        let buf = (
            t_kev,
            fraction,
            top_lo,
            top_hi,
            lower_values,
            upper_values,
            start,
            end,
        );
        // Leak the buffers so the fixture can borrow them; test-only.
        let leaked: &'static mut _ = Box::leak(Box::new(buf));
        let rows = Rows {
            t_kev: &leaked.0,
            fraction: &leaked.1,
            top_lo: &leaked.2,
            top_hi: &leaked.3,
            lower_values: &leaked.4,
            upper_values: &leaked.5,
            start: &leaked.6,
            end: &leaked.7,
            n_el,
            n_rows,
            n_nodes,
            n_layers,
        };
        (nominal, rows)
    }

    #[test]
    fn constants_hold_the_python_bits() {
        assert_eq!(MB_CM2.to_bits(), 0x3a53_ce9a_36f2_3c10);
        assert_eq!(ELECTRON_REST_EV.to_bits(), 0x411f_305b_cccc_cccd);
        assert_eq!(FOUR_PI.to_bits(), 0x4029_21fb_5444_2d18);
        // 4.0 * np.pi is exact, so FOUR_PI / 4.0 is np.pi.
        assert_eq!((FOUR_PI / 4.0).to_bits(), 0x4009_21fb_5444_2d18);
    }

    /// `f64::nextafter` equivalent for finite values.
    fn next_after(x: f64, toward: f64) -> f64 {
        if x == toward {
            return x;
        }
        if x == 0.0 {
            return if toward < 0.0 {
                -0.0
            } else {
                f64::from_bits(1)
            };
        }
        if x < toward {
            f64::from_bits(x.to_bits() + 1)
        } else {
            f64::from_bits(x.to_bits() - 1)
        }
    }

    #[test]
    fn lower_node_matches_searchsorted_right() {
        let nominal = grid();
        let inner = &nominal[1..nominal.len() - 1];
        let mut reduced_values = vec![-1.0, 0.0, f64::NAN, 2.0];
        for &node in &nominal {
            reduced_values.push(node);
            reduced_values.push(next_after(node, f64::INFINITY));
            reduced_values.push(next_after(node, f64::NEG_INFINITY));
        }
        for &x in &reduced_values {
            let expected = inner.iter().filter(|&&v| v <= x).count();
            assert_eq!(lower_node(x, &nominal), expected, "reduced = {x}");
        }
        assert_eq!(lower_node(0.5, &nominal[..1]), 0); // short grid: no loop
    }

    #[test]
    fn scaled_along_clamps_and_holds_the_top_node() {
        let nominal = grid();
        let values: Vec<f64> = (0..18).map(|i| 10.0 + i as f64).collect();
        // lower = 16 is the last bracket: x1 is the held top node.
        let v = scaled_along_cell(0.99, 16, 0.999, &values, &nominal);
        let fraction = (0.99 - 0.975) / (0.999 - 0.975);
        assert_eq!(v, values[16] + fraction * (values[17] - values[16]));
        // Clamping below/above the bracket.
        assert_eq!(
            scaled_along_cell(-1.0, 3, 1.0, &values, &nominal),
            values[3]
        );
        assert_eq!(scaled_along_cell(2.0, 3, 1.0, &values, &nominal), values[4]);
        // Public wrapper validates.
        let all = vec![0.0; 2 * 3 * 18];
        assert_eq!(
            scaled_along(0.5, 18, 1.0, &all, 0, 0, &nominal, 3, 18)
                .unwrap_err()
                .message(),
            BremError::LowerNodeRange.message()
        );
        assert_eq!(
            scaled_along(0.5, 0, 1.0, &all[..10], 0, 0, &nominal, 3, 18)
                .unwrap_err()
                .message(),
            BremError::ValuesShape.message()
        );
    }

    #[test]
    fn reduced_honours_the_physical_mask() {
        let (_, rows) = rows_fixture(2, 3, 1);
        // T_keV[0] = 10 -> T_eV = 1.0e4.
        assert_eq!(reduced(0, 1.0e4, &rows).unwrap(), 1.0); // k = T is physical
        assert_eq!(reduced(0, 1.0e4 + 1.0, &rows).unwrap(), -1.0); // k > T
        assert_eq!(reduced(0, 0.0, &rows).unwrap(), -1.0); // k = 0
        assert_eq!(reduced(0, -5.0, &rows).unwrap(), -1.0); // k < 0
        let tiny = reduced(0, 1.0e-300, &rows).unwrap();
        assert!(tiny > 0.0 && tiny <= 1.0);
        assert_eq!(
            reduced(3, 1.0, &rows).unwrap_err().message(),
            BremError::IndexRange.message()
        );
    }

    #[test]
    fn transmission_switches_at_d_1e_4() {
        let (_, rows) = rows_fixture(1, 2, 1);
        // One layer, layer_mu = 1: tau0 = start[r, 0], tau1 = end[r, 0].
        let mu = [1.0, 1.0];
        // d = 1e-4 exactly: the series branch (d > 1e-4 is false), lo_tau = 0.
        let rows_exact = Rows {
            start: &[0.0, 0.0],
            end: &[1.0e-4, 0.0],
            ..rows
        };
        let d = 1.0e-4_f64;
        let ratio = 1.0 - 0.5 * d + d * d / 6.0;
        assert_eq!(transmission_cell(0, 0, &rows_exact, &mu, 2), ratio);
        // d just above 1e-4: the expm1 branch.
        let rows_above = Rows {
            start: &[0.0, 0.0],
            end: &[1.0000000001e-4, 0.0],
            ..rows
        };
        let d2 = 1.0000000001e-4_f64;
        assert_eq!(
            transmission_cell(0, 0, &rows_above, &mu, 2),
            -(-d2).exp_m1() / d2
        );
        // d = 0: ratio is exactly 1, lo_tau = 0.5.
        let rows_zero = Rows {
            start: &[0.5, 0.0],
            end: &[0.5, 0.0],
            ..rows
        };
        assert_eq!(
            transmission_cell(0, 0, &rows_zero, &mu, 2),
            (-0.5_f64).exp()
        );
        // Two layers sum in layer order.
        let (_, rows2) = rows_fixture(1, 2, 2);
        let mu2 = [1.0, 2.0, 3.0, 4.0];
        let want = {
            let tau0: f64 = 0.5 * 1.0 + 0.5 * 3.0;
            let tau1: f64 = 0.7 * 1.0 + 0.7 * 3.0;
            let lo = py_min(tau0, tau1);
            let d = (tau1 - tau0).abs();
            (-lo).exp() * (-(-d).exp_m1() / d)
        };
        assert_eq!(transmission_cell(0, 0, &rows2, &mu2, 2), want);
        assert_eq!(
            transmission(0, 2, &rows, &mu, 2).unwrap_err().message(),
            BremError::IndexRange.message()
        );
        assert_eq!(
            transmission(0, 0, &rows, &[1.0], 2).unwrap_err().message(),
            BremError::LayerMuShape.message()
        );
    }

    #[test]
    fn cross_section_scales_and_applies_the_tm_factor() {
        let (nominal, rows) = rows_fixture(2, 3, 1);
        let table = Table {
            nominal: &nominal,
            z: &[6.0, 7.0],
            plasma_ev: 0.0,
        };
        let dsig = cross_section(1, 2, 5.0e3, 0.5, &rows, &table).unwrap();
        // Recompute the exact expression for the fixture.
        let grid = &nominal[18..36];
        let lower = lower_node(0.5, grid);
        let base = row_base(1, 2, 3, 18).unwrap();
        let lo = scaled_along_cell(
            0.5,
            lower,
            rows.top_lo[5],
            &rows.lower_values[base..base + 18],
            grid,
        );
        let hi = scaled_along_cell(
            0.5,
            lower,
            rows.top_hi[5],
            &rows.upper_values[base..base + 18],
            grid,
        );
        let scaled = lo + rows.fraction[5] * (hi - lo);
        let want = FOUR_PI * (scaled * MB_CM2 * 7.0 * 7.0 / 5.0e3);
        assert_eq!(dsig, want);
        // Ter-Mikaelian on: dsig * (k / hypot(k, scale))^2.
        let tm = Table {
            plasma_ev: 30.0,
            ..table
        };
        let got = cross_section(1, 2, 5.0e3, 0.5, &rows, &tm).unwrap();
        let scale = (1.0 + rows.t_kev[2] * 1.0e3 / ELECTRON_REST_EV) * 30.0;
        let ratio = 5.0e3 / 5.0e3_f64.hypot(scale);
        assert_eq!(got, want * (ratio * ratio));
        assert_eq!(
            cross_section(2, 0, 1.0, 0.5, &rows, &table)
                .unwrap_err()
                .message(),
            BremError::IndexRange.message()
        );
    }

    #[test]
    fn spectrum_tile_and_band_rows_accumulate_in_order() {
        let (nominal, rows) = rows_fixture(2, 4, 2);
        let table = Table {
            nominal: &nominal,
            z: &[6.0, 7.0],
            plasma_ev: 0.0,
        };
        let weight = vec![1.0e24; 2 * 4];
        let e_grid = vec![1.0e3, 5.0e3, 1.0e4];
        let layer_mu = vec![0.1, 0.2, 0.3, 0.4, 0.05, 0.15];
        let band_q = vec![1.0, 0.0, 2.0];
        let mut out = vec![10.0, 20.0, 30.0];
        spectrum_tile(
            &rows, &weight, 1, 3, &e_grid, &layer_mu, &table, &mut out, 1,
        )
        .unwrap();
        // Hand-computed first bin over rows 1..3, both elements, in order.
        let mut acc = 10.0;
        for r in 1..3 {
            let reduced = reduced_cell(r, 1.0e3, &rows);
            if reduced < 0.0 {
                continue;
            }
            let tr = transmission_cell(r, 0, &rows, &layer_mu, 3);
            for el in 0..2 {
                let base = (el * 4 + r) * 18;
                let dsig = cross_section_cell(base, el, r, 1.0e3, reduced, &rows, &table);
                acc += weight[el * 4 + r] * (dsig * tr);
            }
        }
        assert_eq!(out[0], acc);
        // Full recomputation of bin 1.
        let mut acc1 = 20.0;
        for r in 1..3 {
            let reduced = reduced_cell(r, 5.0e3, &rows);
            if reduced < 0.0 {
                continue;
            }
            let tr = transmission_cell(r, 1, &rows, &layer_mu, 3);
            for el in 0..2 {
                let base = (el * 4 + r) * 18;
                let dsig = cross_section_cell(base, el, r, 5.0e3, reduced, &rows, &table);
                acc1 += weight[el * 4 + r] * (dsig * tr);
            }
        }
        assert_eq!(out[1], acc1);

        let mut band = vec![1.0, 2.0, 3.0, 4.0];
        band_rows(
            &rows, &weight, &band_q, &e_grid, &layer_mu, &table, &mut band, 1,
        )
        .unwrap();
        // Any thread count gives bit-identical results (disjoint `out` slots).
        let mut band_par = vec![1.0, 2.0, 3.0, 4.0];
        band_rows(
            &rows,
            &weight,
            &band_q,
            &e_grid,
            &layer_mu,
            &table,
            &mut band_par,
            7,
        )
        .unwrap();
        assert_eq!(band, band_par);
        let mut tile_par = vec![10.0, 20.0, 30.0];
        spectrum_tile(
            &rows,
            &weight,
            1,
            3,
            &e_grid,
            &layer_mu,
            &table,
            &mut tile_par,
            7,
        )
        .unwrap();
        assert_eq!(tile_par, out);
        for r in 0..4 {
            let mut accs = [0.0; 2];
            for (e, &k) in e_grid.iter().enumerate() {
                let reduced = reduced_cell(r, k, &rows);
                if reduced < 0.0 {
                    continue;
                }
                let tr = transmission_cell(r, e, &rows, &layer_mu, 3);
                for (el, acc_el) in accs.iter_mut().enumerate() {
                    let base = (el * 4 + r) * 18;
                    let dsig = cross_section_cell(base, el, r, k, reduced, &rows, &table);
                    *acc_el += dsig * tr * band_q[e];
                }
            }
            let mut total = [1.0, 2.0, 3.0, 4.0][r];
            for el in 0..2 {
                total += weight[el * 4 + r] * accs[el];
            }
            assert_eq!(band[r], total);
        }
        // Shape errors are returned, not panicked on.
        assert_eq!(
            spectrum_tile(
                &rows,
                &weight[..3],
                0,
                4,
                &e_grid,
                &layer_mu,
                &table,
                &mut out,
                1
            )
            .unwrap_err()
            .message(),
            BremError::WeightShape.message()
        );
        assert_eq!(
            spectrum_tile(
                &rows, &weight, 0, 5, &e_grid, &layer_mu, &table, &mut out, 1
            )
            .unwrap_err()
            .message(),
            BremError::TileRange.message()
        );
        assert_eq!(
            band_rows(
                &rows,
                &weight,
                &band_q[..2],
                &e_grid,
                &layer_mu,
                &table,
                &mut band,
                1
            )
            .unwrap_err()
            .message(),
            BremError::BandQShape.message()
        );
    }
}
