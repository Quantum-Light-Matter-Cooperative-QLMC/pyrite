//! Host (CPU) lattice-coherent bremsstrahlung share interpolation
//! (`montecarlo/spectrum/brem_lattice_share.py`).
//!
//! `_kernel_at_T` and the numeric body of `_share_profiles` are ported with
//! the Python operation order kept expression for expression. The mirrors:
//!
//! * `np.searchsorted(..., side="left")` is `partition_point(|v| v < x)`,
//!   with NaN sorting past the end as in NumPy;
//! * `np.clip` is the comparison-based select (it preserves `-0.0`, unlike a
//!   `minimum`/`maximum` composition), with `min > max` returning `max`;
//! * `sum(-1, keepdims=True)` over the contiguous last axis is NumPy's
//!   pairwise sum ([`pairwise_sum`]);
//! * `np.where` branches are plain selects (the `errstate` only silences the
//!   discarded branch's warnings, which Rust evaluates silently anyway);
//! * `np.unique`/`np.diff` are an exact sort-dedup and successive differences.
//!
//! `log`/`exp`/`cos` lower to the same platform libm calls as the NumPy
//! float64 ufuncs on this build, so they match bit for bit. Every `prange`-
//! free loop that is parallelised runs through the `parallel::for_each_*`
//! helpers over disjoint output rows (cached rayon pool at `threads > 1`,
//! plain iterator inline at `threads <= 1`): each `(g, theta)` row is
//! independent, so the result is bit-identical for any thread count.
//!
//! Validation: brem-lattice-coherent-fraction

use crate::parallel::for_each_chunks_mut;
use crate::recoil::{HBARC_EV_ANG, M_E_EV, SpectrumHostError};

/// `np.pi / 180`, the `np.deg2rad` factor, pinned by its exact float64 bits.
pub const DEG2RAD: f64 = f64::from_bits(0x3F91_DF46_A252_9D39);

/// NumPy's pairwise sum of a contiguous slice (`PW_BLOCKSIZE` = 128): a plain
/// `0.0`-seeded loop below 8, an 8-way unrolled accumulation up to 128, and a
/// halving at a multiple of 8 beyond. `np.sum` along the contiguous last
/// axis reduces each row with exactly this function.
#[must_use]
pub fn pairwise_sum(a: &[f64]) -> f64 {
    const PW_BLOCKSIZE: usize = 128;
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - (n % 8) {
            for (k, slot) in r.iter_mut().enumerate() {
                *slot += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// `np.searchsorted(a, x)` with the default `side="left"`: the first index
/// whose value is not less than `x`; NaN sorts past the end.
#[must_use]
pub fn searchsorted_left(a: &[f64], x: f64) -> usize {
    if x.is_nan() {
        a.len()
    } else {
        a.partition_point(|&v| v < x)
    }
}

/// `np.clip(x, lo, hi)` with its comparison semantics: `hi` when `lo > hi`,
/// NaN through, else the clamped value (`-0.0` is preserved, not zeroed).
#[must_use]
pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if lo > hi {
        hi
    } else if x.is_nan() {
        x
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Integer `np.clip`: the same select without the float special cases.
#[must_use]
pub fn clip_usize(x: i64, lo: i64, hi: i64) -> usize {
    if lo > hi {
        hi as usize
    } else if x < lo {
        lo as usize
    } else if x > hi {
        hi as usize
    } else {
        x as usize
    }
}

/// The released kernel table's node grid: `mass` is the row-major
/// `(g, T, theta, x)` array; the other slices hold the node coordinates.
#[derive(Clone, Copy, Debug)]
pub struct KernelGrid<'a> {
    /// Row-major `(g, T, theta, x)` mass array.
    pub mass: &'a [f64],
    /// `|g|` nodes [1/Angstrom], length `g`.
    pub g_nodes: &'a [f64],
    /// `T` nodes [keV], length `tn`.
    pub t_nodes: &'a [f64],
    /// `theta` nodes [deg], length `th`.
    pub theta_deg: &'a [f64],
    /// `x` bin edges, length `x + 1`.
    pub x_edges: &'a [f64],
    /// The `g` node count.
    pub g: usize,
    /// The `T` node count.
    pub tn: usize,
    /// The `theta` node count.
    pub th: usize,
    /// The `x` bin count.
    pub x: usize,
}

impl<'a> KernelGrid<'a> {
    /// Validate the slice lengths against the shape fields.
    pub fn validate(&self) -> Result<(), SpectrumHostError> {
        if self.g < 2
            || self.tn < 2
            || self.th < 1
            || self.x < 2
            || self.mass.len() != self.g * self.tn * self.th * self.x
            || self.g_nodes.len() != self.g
            || self.t_nodes.len() != self.tn
            || self.theta_deg.len() != self.th
            || self.x_edges.len() != self.x + 1
        {
            return Err(SpectrumHostError::GridTooShort);
        }
        Ok(())
    }
}

/// `log(T_keV)` nodes and the bracketing index of `t = log(T_keV)`.
fn t_bracket(t_nodes: &[f64], t_kev: f64) -> (Vec<f64>, f64, usize) {
    let lt: Vec<f64> = t_nodes.iter().map(|t| t.ln()).collect();
    let t = t_kev.ln();
    let i = clip_usize(
        searchsorted_left(&lt, t) as i64 - 1,
        0,
        t_nodes.len() as i64 - 2,
    );
    (lt, t, i)
}

/// `_kernel_at_T`: `H(g_nodes, theta_nodes, x)` at `T_keV`, written into `out`
/// as the row-major `(S, th, x)` array, where `S` is `rows.len()` (all `g`
/// nodes when `rows` is `None`). `mass` is the row-major `(g, tn, th, x)`
/// array and `dims` its `[g, tn, th, x]` shape. The caller checks `log(T)`
/// inside the node range first; `out.len()` must be `S * th * x`.
///
/// NumPy twin: `brem_lattice_share.py::_kernel_at_T`. The `prange`-free NumPy
/// code interpolates each `(g, theta)` row on its own, so the rayon loop over
/// disjoint `out` rows of `th * x` entries is bit-identical for any `threads`.
///
/// Validation: brem-lattice-coherent-fraction
pub fn kernel_at_t(
    mass: &[f64],
    dims: [usize; 4],
    t_nodes: &[f64],
    rows: Option<&[usize]>,
    t_kev: f64,
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    let [g, tn, th, x] = dims;
    if g < 2 || tn < 2 || th < 1 || x < 2 || mass.len() != g * tn * th * x || t_nodes.len() != tn {
        return Err(SpectrumHostError::GridTooShort);
    }
    let s = rows.map_or(g, |r| r.len());
    if let Some(r) = rows
        && r.iter().any(|&row| row >= g)
    {
        return Err(SpectrumHostError::RowsOutOfRange);
    }
    if out.len() != s * th * x {
        return Err(SpectrumHostError::ProfileShape);
    }
    let (lt, t, i) = t_bracket(t_nodes, t_kev);
    let w = (t - lt[i]) / (lt[i + 1] - lt[i]);
    let row_len = th * x;
    for_each_chunks_mut(threads, out, row_len, |s_idx, chunk| {
        let g_row = rows.map_or(s_idx, |r| r[s_idx]);
        let base = (g_row * tn + i) * row_len;
        let a = &mass[base..base + row_len];
        let b = &mass[base + row_len..base + 2 * row_len];
        for t_idx in 0..th {
            let a_row = &a[t_idx * x..(t_idx + 1) * x];
            let b_row = &b[t_idx * x..(t_idx + 1) * x];
            let ta = pairwise_sum(a_row);
            let tb = pairwise_sum(b_row);
            let both = ta > 0.0 && tb > 0.0;
            let total = if both {
                ((1.0 - w) * ta.ln() + w * tb.ln()).exp()
            } else {
                (1.0 - w) * ta + w * tb
            };
            let out_row = &mut chunk[t_idx * x..(t_idx + 1) * x];
            for x_idx in 0..x {
                let shape_a = if ta > 0.0 { a_row[x_idx] / ta } else { 0.0 };
                let shape_b = if tb > 0.0 { b_row[x_idx] / tb } else { 0.0 };
                let shape = if both {
                    (1.0 - w) * shape_a + w * shape_b
                } else if ta > 0.0 {
                    shape_a
                } else {
                    shape_b
                };
                out_row[x_idx] = total * shape;
            }
        }
    });
    Ok(())
}

/// `_share_profiles`: the per-reflection share density at unit weight.
///
/// Returns `(rows, dens)` with `rows` the indices of `g` inside the kernel's
/// `|g|` range (and inside `used` when given) and `dens` the row-major
/// `(S, th, K)` density per unit `|U_g|^2`; `Ok(None)` when no `g` is in
/// range. The caller checks `log(T)` inside the node range first.
///
/// NumPy twin: `brem_lattice_share.py::_share_profiles`. Every `g` row is
/// computed on its own, so the rayon loop over disjoint `dens` rows of
/// `th * K` entries is bit-identical for any `threads`.
///
/// Validation: brem-lattice-coherent-fraction
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
pub fn share_profiles(
    grid: &KernelGrid<'_>,
    g: &[f64],
    t_kev: f64,
    k: &[f64],
    used: Option<&[bool]>,
    threads: usize,
) -> Result<Option<(Vec<usize>, Vec<f64>)>, SpectrumHostError> {
    grid.validate()?;
    if let Some(u) = used
        && u.len() != g.len()
    {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    let rows: Vec<usize> = (0..g.len())
        .filter(|&i| {
            let in_range = g[i] >= grid.g_nodes[0] && g[i] <= grid.g_nodes[grid.g - 1];
            in_range && used.is_none_or(|u| u[i])
        })
        .collect();
    if rows.is_empty() {
        return Ok(None);
    }
    let s = rows.len();
    let kk = k.len();
    let g_sel: Vec<f64> = rows.iter().map(|&r| g[r]).collect();
    let lg: Vec<f64> = grid.g_nodes.iter().map(|v| v.ln()).collect();
    let lg_g: Vec<f64> = g_sel.iter().map(|v| v.ln()).collect();
    let ig: Vec<usize> = lg_g
        .iter()
        .map(|v| clip_usize(searchsorted_left(&lg, *v) as i64 - 1, 0, grid.g as i64 - 2))
        .collect();
    let wg: Vec<f64> = ig
        .iter()
        .enumerate()
        .map(|(i, &ig_i)| (lg_g[i] - lg[ig_i]) / (lg[ig_i + 1] - lg[ig_i]))
        .collect();
    // `np.unique(np.concatenate([ig, ig + 1]))`: sorted unique node indices.
    let mut nodes: Vec<usize> = ig
        .iter()
        .copied()
        .chain(ig.iter().map(|&v| v + 1))
        .collect();
    nodes.sort_unstable();
    nodes.dedup();
    let h_len = nodes.len() * grid.th * grid.x;
    let mut h = vec![0.0; h_len];
    kernel_at_t(
        grid.mass,
        [grid.g, grid.tn, grid.th, grid.x],
        grid.t_nodes,
        Some(&nodes),
        t_kev,
        &mut h,
        threads,
    )?;
    let ig2: Vec<usize> = ig
        .iter()
        .map(|&v| nodes.partition_point(|&n| n < v))
        .collect();
    // `rho = H / np.diff(edges)`: the density per unit x.
    let mut rho = h;
    for x_idx in 0..grid.x {
        let width = grid.x_edges[x_idx + 1] - grid.x_edges[x_idx];
        for slot in rho.iter_mut().skip(x_idx).step_by(grid.x) {
            *slot /= width;
        }
    }
    let centres: Vec<f64> = (0..grid.x)
        .map(|c| 0.5 * (grid.x_edges[c] + grid.x_edges[c + 1]))
        .collect();
    let gamma = 1.0 + t_kev * 1.0e3 / M_E_EV;
    let beta = (1.0 - 1.0 / (gamma * gamma)).sqrt();
    let th_rad: Vec<f64> = grid.theta_deg.iter().map(|d| d * DEG2RAD).collect();
    // `scale = HBARC * g[:, None] * beta / (1 - beta cos(th))[None, :]`.
    let mut scale = vec![0.0; s * grid.th];
    for (s_idx, &g_v) in g_sel.iter().enumerate() {
        for (t_idx, &th) in th_rad.iter().enumerate() {
            scale[s_idx * grid.th + t_idx] = HBARC_EV_ANG * g_v * beta / (1.0 - beta * th.cos());
        }
    }
    let mut dens = vec![0.0; s * grid.th * kk];
    let row_len = grid.th * kk;
    let h_row = grid.th * grid.x;
    for_each_chunks_mut(threads, &mut dens, row_len, |s_idx, chunk| {
        let node = ig2[s_idx];
        let node_next = node + 1;
        for t_idx in 0..grid.th {
            let scale_st = scale[s_idx * grid.th + t_idx];
            for (k_idx, &k_v) in k.iter().enumerate() {
                let x = k_v / scale_st;
                let j = clip_usize(
                    searchsorted_left(&centres, x) as i64 - 1,
                    0,
                    grid.x as i64 - 2,
                );
                let f = clip((x - centres[j]) / (centres[j + 1] - centres[j]), 0.0, 1.0);
                let base = t_idx * grid.x;
                let at0 =
                    (1.0 - f) * rho[node * h_row + base + j] + f * rho[node * h_row + base + j + 1];
                let at1 = (1.0 - f) * rho[node_next * h_row + base + j]
                    + f * rho[node_next * h_row + base + j + 1];
                let inside = x <= grid.x_edges[grid.x];
                let inside_f = if inside { 1.0 } else { 0.0 };
                chunk[t_idx * kk + k_idx] =
                    ((1.0 - wg[s_idx]) * at0 + wg[s_idx] * at1) * inside_f / scale_st;
            }
        }
    });
    Ok(Some((rows, dens)))
}

/// Integrate the original and corrected DDCS over the piecewise-linear
/// solid-angle rule, only at incident-energy rows marked in `touched`.
///
/// `geometry` holds the NumPy-computed interval widths, cosine differences,
/// and sine remainders. DDCS arrays are row-major `(T, k, theta)`. Results are
/// row-major `(T, k)` with zeros at untouched rows.
///
/// Validation: bremslib-angular-model, brem-lattice-coherent-fraction
pub fn solid_angle_integrals(
    base: &[f64],
    ddcs: &[f64],
    touched: &[bool],
    k_count: usize,
    geometry: [&[f64]; 3],
    threads: usize,
) -> Result<Vec<[f64; 2]>, &'static str> {
    let [widths, cosine, sine] = geometry;
    if widths.len() != cosine.len() || widths.len() != sine.len() {
        return Err("geometry arrays must have the same interval count");
    }
    let nodes = widths.len() + 1;
    let count = touched
        .len()
        .checked_mul(k_count)
        .ok_or("touched and ddcs produce too many rows")?;
    if count.checked_mul(nodes) != Some(ddcs.len()) || base.len() != ddcs.len() {
        return Err("base and ddcs must match the touched and geometry axes");
    }
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "ddcs produces too many integral rows")?;
    out.resize(count, [0.0; 2]);
    for_each_chunks_mut(threads, &mut out, k_count, |i, row| {
        if !touched[i] {
            return;
        }
        let mut terms = vec![0.0; widths.len()];
        for (j, pair) in row.iter_mut().enumerate() {
            let start = (i * k_count + j) * nodes;
            for (&values, integral) in [base, ddcs].iter().zip(pair) {
                let values = &values[start..start + nodes];
                for (p, term) in terms.iter_mut().enumerate() {
                    let a = values[p];
                    let b = values[p + 1];
                    *term = a * cosine[p] + (b - a) / widths[p] * sine[p];
                }
                // The reduction adds its pairwise result to a positive-zero seed.
                *integral = (2.0 * std::f64::consts::PI) * (0.0 + pairwise_sum(&terms));
            }
        }
    });
    Ok(out)
}

/// Interpolate a `(theta_node, k)` correction onto the table's theta grid,
/// with the slope and calibrated multiply-add order of `np.interp`.
///
/// Returns row-major `(k, theta)` in subtraction order.
///
/// Validation: brem-lattice-coherent-fraction
pub fn interpolate_theta_delta(
    theta: &[f64],
    nodes: &[f64],
    delta: &[f64],
    k_count: usize,
    threads: usize,
) -> Result<Vec<f64>, &'static str> {
    use pyrite_reference::{Site, fma};

    if nodes.is_empty()
        || nodes.iter().any(|v| !v.is_finite())
        || nodes.windows(2).any(|w| w[0] >= w[1])
    {
        return Err("nodes must be finite and strictly increasing");
    }
    if nodes.len().checked_mul(k_count) != Some(delta.len()) {
        return Err("delta must match the nodes and photon-energy axes");
    }
    let count = theta
        .len()
        .checked_mul(k_count)
        .ok_or("theta and delta are too large")?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| "theta and delta are too large")?;
    out.resize(count, 0.0);
    let brackets: Vec<_> = theta
        .iter()
        .map(|&x| nodes.partition_point(|&node| node <= x).saturating_sub(1))
        .collect();
    let threads = if count >= 32_768 { threads } else { 1 };
    for_each_chunks_mut(threads, &mut out, theta.len(), |k, row| {
        for ((value, &x), &j) in row.iter_mut().zip(theta).zip(&brackets) {
            let a = delta[j * k_count + k];
            *value = if x.is_nan() && nodes.len() > 1 {
                x
            } else if j == nodes.len() - 1 || x <= nodes[j] {
                a
            } else {
                let b = delta[(j + 1) * k_count + k];
                let slope = (b - a) / (nodes[j + 1] - nodes[j]);
                let y = fma(Site::NumpyInterp, slope, x - nodes[j], a);
                if y.is_nan() {
                    let y = fma(Site::NumpyInterp, slope, x - nodes[j + 1], b);
                    if y.is_nan() && a == b { a } else { y }
                } else {
                    y
                }
            };
        }
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deg2rad_matches_the_pinned_bits() {
        assert_eq!(DEG2RAD.to_bits(), 0x3F91_DF46_A252_9D39);
        assert_eq!(DEG2RAD, core::f64::consts::PI / 180.0);
    }

    #[test]
    fn pairwise_sum_matches_the_recursive_definition() {
        // Reference: a straightforward transcription of NumPy's algorithm.
        fn reference(a: &[f64]) -> f64 {
            let n = a.len();
            if n < 8 {
                let mut res = 0.0;
                for &v in a {
                    res += v;
                }
                res
            } else if n <= 128 {
                let mut r = [0.0; 8];
                r.copy_from_slice(&a[..8]);
                let mut i = 8;
                while i < n - (n % 8) {
                    for k in 0..8 {
                        r[k] += a[i + k];
                    }
                    i += 8;
                }
                let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                while i < n {
                    res += a[i];
                    i += 1;
                }
                res
            } else {
                let mut n2 = n / 2;
                n2 -= n2 % 8;
                reference(&a[..n2]) + reference(&a[n2..])
            }
        }
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for n in [
            0usize, 1, 7, 8, 9, 15, 16, 127, 128, 129, 255, 256, 1000, 4097,
        ] {
            let a: Vec<f64> = (0..n).map(|_| next()).collect();
            assert_eq!(
                pairwise_sum(&a).to_bits(),
                reference(&a).to_bits(),
                "n = {n}"
            );
        }
    }

    #[test]
    fn clip_preserves_signed_zero_and_nan() {
        assert_eq!(clip(-0.0, 0.0, 1.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(clip(0.0, 0.0, 1.0).to_bits(), 0.0f64.to_bits());
        assert!(clip(f64::NAN, 0.0, 1.0).is_nan());
        assert_eq!(clip(0.5, 1.0, 0.0), 0.0);
        assert_eq!(clip(-2.0, 0.0, 1.0), 0.0);
        assert_eq!(clip(2.0, 0.0, 1.0), 1.0);
    }

    #[test]
    fn searchsorted_left_matches_numpy_ordering() {
        let a = [1.0, 2.0, 2.0, 4.0];
        assert_eq!(searchsorted_left(&a, 0.5), 0);
        assert_eq!(searchsorted_left(&a, 2.0), 1);
        assert_eq!(searchsorted_left(&a, 3.0), 3);
        assert_eq!(searchsorted_left(&a, 4.0), 3);
        assert_eq!(searchsorted_left(&a, 5.0), 4);
        assert_eq!(searchsorted_left(&a, f64::NAN), 4);
    }
}
