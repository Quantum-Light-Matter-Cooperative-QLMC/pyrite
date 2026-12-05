//! Fused CPU incoherent CXR line emission and escape for one segment block.
//!
//! Full column groups use fixed-width lanes with the broadcast chain's
//! per-element arithmetic order. Tail columns use the scalar path.
//! Pairs rejected by a keep guard have no observable outputs, so later stages
//! can skip them. Only survivors are written, in NumPy `flatnonzero` order.

use crate::cxr_block::{
    amp_elem, amp_lanes, kin_elem, kin_lanes, recoil_pair_tail_elem, slope_allowed_elem,
};
use crate::cxr_survivors::{Survivors, concatenate, survivor_weight_elem};
use crate::escape::{exact_mu_element, piece_transmission_elem};
use crate::lanes::{LANES, lane_add, lane_mul, lane_mul_left, lane_sub};
use crate::line_interp::{
    bracket_elem, energy_allowed, gather_mu_elem, gather1d_elem, line_energy_elem,
    log_fraction_elem, log_spans,
};
use crate::parallel::run_parallel;
use crate::recoil::{SpectrumHostError, inverse_energy_elem, line_recoil_elem};
use crate::table_search::TableSearch;
use rayon::prelude::*;

/// Target number of pairs per independently compacted range of whole rows.
const BLOCK_PAIRS: usize = 16_384;

/// Segment geometry and escape pieces, in input row order.
pub struct Segments<'a> {
    /// Segment velocities in units of c.
    pub velocity: &'a [[f64; 3]],
    /// Gradient of the escape length.
    pub gradient: &'a [[f64; 3]],
    /// Squared norm of the gradient.
    pub gradient_sq: &'a [f64],
    /// Velocity projected along the gradient.
    pub velocity_dot_gradient: &'a [f64],
    /// Vacuum Doppler denominator before recoil.
    pub denom: &'a [f64],
    /// Electron Lorentz factor.
    pub gamma: &'a [f64],
    /// Segment duration in Angstrom units.
    pub t_l: &'a [f64],
    /// Eligibility for CXR scoring.
    pub electron: &'a [bool],
    /// Fraction of the original trajectory row retained for scoring.
    pub piece_fraction: &'a [f64],
    /// Fraction of each segment in each linear escape piece.
    pub fraction: &'a [f64],
    /// Escape paths at each piece start, with layers contiguous.
    pub path_start: &'a [f64],
    /// Escape paths at each piece end, with layers contiguous.
    pub path_end: &'a [f64],
    /// Number of escape pieces per row, including padding.
    pub pieces: usize,
}

/// Reflection and orientation vectors, polarization bases and table mapping.
pub struct Reflections<'a> {
    /// Reciprocal lattice vectors.
    pub g: &'a [[f64; 3]],
    /// Sigma polarization vectors.
    pub es: &'a [[f64; 3]],
    /// Pi polarization vectors.
    pub ep: &'a [[f64; 3]],
    /// Squared reciprocal-vector norms.
    pub g2: &'a [f64],
    /// Projection onto the observation direction.
    pub n_dot_g: &'a [f64],
    /// Projection onto sigma polarization.
    pub g_dot_es: &'a [f64],
    /// Projection onto pi polarization.
    pub g_dot_ep: &'a [f64],
    /// Mosaic quadrature weights.
    pub wm: &'a [f64],
    /// Coupling table row for each reflection/orientation column.
    pub table_row: &'a [i32],
}

/// Shared energy mesh, Snell dispersion and flat row-major coupling tables.
pub struct Couplings<'a> {
    /// Ascending photon energy nodes in eV.
    pub energy: &'a [f64],
    /// Refraction correction at each energy node.
    pub delta: &'a [f64],
    /// Ordered as chi real, chi imaginary, U real, U imaginary.
    pub values: [&'a [f64]; 4],
}

/// A layered absorber's right-continuous linear attenuation table.
pub struct ExactMu<'a> {
    /// Ascending energy knots in eV.
    pub knots: &'a [f64],
    /// Attenuation at each knot.
    pub value: &'a [f64],
    /// Slope immediately to the right of each knot.
    pub slope: &'a [f64],
}

/// Either the single-slab elemental log-mu tables or one exact table per layer.
pub enum Attenuation<'a> {
    /// Element-major rows of log-mu over the shared coupling mesh.
    Slab(&'a [f64]),
    /// One exact attenuation table per layer, in escape-path order.
    Layered {
        /// Per-layer attenuation tables.
        tables: &'a [ExactMu<'a>],
        /// Lower bound of the attenuation data in eV.
        e_min: f64,
        /// Upper bound of the attenuation data in eV.
        e_max: f64,
    },
}

/// Scalar parameters of the existing block chain.
pub struct Parameters {
    /// Conversion of inverse Angstroms to eV.
    pub hbarc: f64,
    /// Relative convergence tolerance of the in-medium root.
    pub rtol: f64,
    /// Lower spectral keep bound in eV.
    pub lo_keep: f64,
    /// Upper spectral keep bound in eV.
    pub hi_keep: f64,
    /// Reduced electron Compton wavelength in Angstroms.
    pub compton: f64,
    /// Fine-structure constant.
    pub alpha_fs: f64,
    /// Spectral prefactor denominator.
    pub pref_c1: f64,
}

struct Reflection<'a> {
    g: [f64; 3],
    es: [f64; 3],
    ep: [f64; 3],
    g2: f64,
    n_dot_g: f64,
    g_dot_es: f64,
    g_dot_ep: f64,
    wm: f64,
    couplings: [&'a [f64]; 4],
}

impl<'a> Reflections<'a> {
    fn prepare(&self, tables: &Couplings<'a>) -> Result<Vec<Reflection<'a>>, SpectrumHostError> {
        let cols = self.g.len();
        if [
            self.es.len(),
            self.ep.len(),
            self.g2.len(),
            self.n_dot_g.len(),
            self.g_dot_es.len(),
            self.g_dot_ep.len(),
            self.wm.len(),
            self.table_row.len(),
        ]
        .into_iter()
        .any(|len| len != cols)
        {
            return Err(SpectrumHostError::RowArrayLengths);
        }
        let n_tab = tables.energy.len();
        let size = tables.values[0].len();
        if !size.is_multiple_of(n_tab) || tables.values.iter().any(|a| a.len() != size) {
            return Err(SpectrumHostError::TableLengthMismatch);
        }
        if self
            .table_row
            .iter()
            .any(|&row| row < 0 || row as usize >= size / n_tab)
        {
            return Err(SpectrumHostError::TableLengthMismatch);
        }
        Ok((0..cols)
            .map(|col| {
                let start = self.table_row[col] as usize * n_tab;
                Reflection {
                    g: self.g[col],
                    es: self.es[col],
                    ep: self.ep[col],
                    g2: self.g2[col],
                    n_dot_g: self.n_dot_g[col],
                    g_dot_es: self.g_dot_es[col],
                    g_dot_ep: self.g_dot_ep[col],
                    wm: self.wm[col],
                    couplings: tables.values.map(|a| &a[start..start + n_tab]),
                }
            })
            .collect())
    }
}

impl Attenuation<'_> {
    fn layers(&self, n_tab: usize) -> Result<usize, SpectrumHostError> {
        match self {
            Self::Slab(log_mu) if log_mu.len().is_multiple_of(n_tab) => Ok(1),
            Self::Layered { tables, .. }
                if !tables.is_empty()
                    && tables.iter().all(|t| {
                        t.knots.len() >= 2
                            && t.value.len() == t.knots.len()
                            && t.slope.len() == t.knots.len()
                    }) =>
            {
                Ok(tables.len())
            }
            _ => Err(SpectrumHostError::TableLengthMismatch),
        }
    }
}

impl Segments<'_> {
    fn validate(&self, layers: usize) -> Result<(), SpectrumHostError> {
        let rows = self.velocity.len();
        if [
            self.gradient.len(),
            self.gradient_sq.len(),
            self.velocity_dot_gradient.len(),
            self.denom.len(),
            self.gamma.len(),
            self.t_l.len(),
            self.electron.len(),
            self.piece_fraction.len(),
        ]
        .into_iter()
        .any(|len| len != rows)
        {
            return Err(SpectrumHostError::RowArrayLengths);
        }
        if rows.checked_mul(self.pieces) != Some(self.fraction.len())
            || self.fraction.len().checked_mul(layers) != Some(self.path_start.len())
            || self.path_start.len() != self.path_end.len()
            || self.pieces == 0
        {
            return Err(SpectrumHostError::PieceShape);
        }
        Ok(())
    }
}

/// Emit and compact incoherent CXR lines in fixed, ordered row ranges.
pub fn incoherent_block(
    rows: &Segments<'_>,
    reflections: &Reflections<'_>,
    couplings: &Couplings<'_>,
    attenuation: &Attenuation<'_>,
    params: &Parameters,
    threads: usize,
) -> Result<Survivors, SpectrumHostError> {
    let n_tab = couplings.energy.len();
    if n_tab < 2 {
        return Err(SpectrumHostError::GridTooShort);
    }
    if couplings.delta.len() != n_tab {
        return Err(SpectrumHostError::TableLengthMismatch);
    }
    let layers = attenuation.layers(n_tab)?;
    rows.validate(layers)?;
    let reflections = reflections.prepare(couplings)?;
    let (n_rows, cols) = (rows.velocity.len(), reflections.len());
    if n_rows == 0 || cols == 0 {
        return Ok(Survivors::default());
    }
    let block_rows = (BLOCK_PAIRS / cols).max(1);
    let n = n_rows * cols;
    let search = TableSearch::new(couplings.energy, n.saturating_mul(4));
    let log_span = match attenuation {
        Attenuation::Slab(_) => log_spans(couplings.energy, n),
        Attenuation::Layered { .. } => None,
    };
    let kernel = Block {
        rows,
        reflections: &reflections,
        delta: couplings.delta,
        search,
        ordered_grid: couplings.energy.windows(2).all(|w| w[0] <= w[1]),
        attenuation,
        log_span: log_span.as_deref(),
        params,
    };
    let range = 0..n_rows.div_ceil(block_rows);
    let compact = |block| {
        let start = block * block_rows;
        kernel.compact(start..(start + block_rows).min(n_rows), layers)
    };
    if threads <= 1 || range.len() == 1 {
        return Ok(kernel.compact(0..n_rows, layers));
    }
    let parts: Vec<_> = run_parallel(threads, || range.into_par_iter().map(compact).collect());
    Ok(concatenate(&parts))
}

struct Block<'a> {
    rows: &'a Segments<'a>,
    reflections: &'a [Reflection<'a>],
    delta: &'a [f64],
    search: TableSearch<'a>,
    ordered_grid: bool,
    attenuation: &'a Attenuation<'a>,
    log_span: Option<&'a [f64]>,
    params: &'a Parameters,
}

impl Block<'_> {
    fn compact(&self, range: std::ops::Range<usize>, layers: usize) -> Survivors {
        let mut part = Survivors::default();
        let mut scratch = vec![0.0; layers * (LANES + 2)];
        let (lane_mu, products) = scratch.split_at_mut(layers * LANES);
        let (prod_start, prod_end) = products.split_at_mut(layers);
        let cols = self.reflections.len();
        let (groups, tail) = self.reflections.as_chunks::<LANES>();
        let rows = self.rows;
        for row in range {
            if !rows.electron[row] {
                continue;
            }
            let inv_e = inverse_energy_elem(rows.gamma[row]);
            let start = row * rows.pieces;
            let end = start + rows.pieces;
            let fraction = &rows.fraction[start..end];
            let path_start = &rows.path_start[start * layers..end * layers];
            let path_end = &rows.path_end[start * layers..end * layers];
            let t_l = rows.t_l[row];
            let piece_fraction = rows.piece_fraction[row];
            let mut emit = |col, g: &Reflection<'_>, line: Line, a2, mu: &[f64]| {
                let t_raw = piece_transmission_elem(
                    fraction, path_start, path_end, mu, prod_start, prod_end,
                );
                if let Some((width, weight)) = survivor_weight_elem(
                    line.omega,
                    t_l,
                    t_raw,
                    piece_fraction,
                    line.slope,
                    a2,
                    g.wm,
                    self.params.alpha_fs,
                    self.params.pref_c1,
                    2.0 * self.params.hbarc,
                ) {
                    part.push(row * cols + col, line.energy, width, weight);
                }
            };
            for (group, reflections) in groups.iter().enumerate() {
                self.line_lanes(row, group * LANES, reflections, inv_e, lane_mu, &mut emit);
            }
            let mu = &mut lane_mu[..layers];
            for (i, g) in tail.iter().enumerate() {
                if let Some((line, a2)) = self.line_tail(row, g, inv_e, mu) {
                    emit(groups.len() * LANES + i, g, line, a2, mu);
                }
            }
        }
        part
    }

    #[inline]
    fn line_lanes(
        &self,
        row: usize,
        col: usize,
        g: &[Reflection<'_>; LANES],
        inv_e: f64,
        lane_mu: &mut [f64],
        emit: &mut impl FnMut(usize, &Reflection<'_>, Line, f64, &[f64]),
    ) {
        let p = self.params;
        let rows = self.rows;
        let [vx, vy, vz] = rows.velocity[row].map(|x| [x; LANES]);
        let [dx, dy, dz] = rows.gradient[row].map(|x| [x; LANES]);
        let grad2 = rows.gradient_sq[row];
        let gamma = rows.gamma[row];
        let [gx, gy, gz] = std::array::from_fn(|j| std::array::from_fn(|i| g[i].g[j]));
        let g2 = std::array::from_fn(|i| g[i].g2);
        let n_dot_g = std::array::from_fn(|i| g[i].n_dot_g);
        let r_num = lane_mul(lane_mul_left(0.5, g2), [inv_e; LANES]);
        let r_den = lane_mul(n_dot_g, [inv_e; LANES]);
        let dv = lane_add([rows.denom[row]; LANES], r_den);
        let v_dot_g = lane_add(
            lane_add(lane_mul(vx, gx), lane_mul(vy, gy)),
            lane_mul(vz, gz),
        );
        let vg = lane_sub(v_dot_g, r_num);
        let (denom, delta) = self.root_lanes(dv, vg, rows.velocity_dot_gradient[row], grad2);
        let [omega, vdg, detuning, k_dot_g, _, k_dot_v] = kin_lanes(&[
            vx, vy, vz, gx, gy, gz, dx, dy, dz, n_dot_g, delta, denom, g2, r_num, r_den,
        ]);
        let energy = lane_mul_left(p.hbarc, omega);
        let recoil = lane_mul(omega, [inv_e; LANES]);
        let recoil_limit = 1.0 - 1.0 / gamma;
        let keep: [bool; LANES] = std::array::from_fn(|i| {
            energy_allowed(energy[i], true, p.lo_keep, p.hi_keep)
                & (denom[i] > 0.0)
                & (recoil[i] <= recoil_limit)
        });
        if !keep.into_iter().any(|kept| kept) {
            return;
        }
        // Only passing columns read the coupling and attenuation tables.
        // Unused amplitude lanes are discarded before reading their mu slots.
        let layers = lane_mu.len() / LANES;
        let mut coupling = [[0.0; 4]; LANES];
        for (i, mu) in lane_mu.chunks_exact_mut(layers).enumerate() {
            if keep[i] {
                coupling[i] = self.sample_tables(&g[i], energy[i], mu);
            }
        }
        let k = std::array::from_fn(|i| line_energy_elem(omega[i], delta[i], grad2, p.hbarc).0);
        let [sx, sy, sz] = std::array::from_fn(|j| std::array::from_fn(|i| g[i].es[j]));
        let [px, py, pz] = std::array::from_fn(|j| std::array::from_fn(|i| g[i].ep[j]));
        let g_dot_es = std::array::from_fn(|i| g[i].g_dot_es);
        let g_dot_ep = std::array::from_fn(|i| g[i].g_dot_ep);
        let [cr, ci, ur, ui] = std::array::from_fn(|j| std::array::from_fn(|i| coupling[i][j]));
        let (a2, _, _) = amp_lanes(&[
            vx,
            vy,
            vz,
            sx,
            sy,
            sz,
            px,
            py,
            pz,
            dx,
            dy,
            dz,
            omega,
            delta,
            g_dot_es,
            g_dot_ep,
            cr,
            ci,
            ur,
            ui,
            g2,
            k,
            vdg,
            k_dot_g,
            k_dot_v,
            [gamma; LANES],
            detuning,
            [p.compton; LANES],
        ]);
        for (i, mu) in lane_mu.chunks_exact(layers).enumerate() {
            if keep[i] {
                let line = Line {
                    omega: omega[i],
                    energy: energy[i],
                    slope: denom[i] * (1.0 / (1.0 - recoil[i])),
                };
                emit(col + i, &g[i], line, a2[i], mu);
            }
        }
    }

    // Three iterations of in_medium_elem, with an independent bracket hint
    // per column. N is LANES for full groups and 1 for the scalar tail.
    #[inline]
    fn root_lanes<const N: usize>(
        &self,
        dv: [f64; N],
        vg: [f64; N],
        vdg: f64,
        grad2: f64,
    ) -> ([f64; N], [f64; N]) {
        let grid = self.search.grid();
        let lo = grid[0];
        let hi = grid[grid.len() - 1];
        let mut denom = dv;
        let mut previous = dv;
        let mut delta = [0.0; N];
        let mut hint = [1; N];
        for _ in 0..3 {
            let energy: [f64; N] = std::array::from_fn(|i| self.params.hbarc * (vg[i] / denom[i]));
            delta = std::array::from_fn(|i| {
                let e = energy[i];
                // The above-table override in gather1d_elem is last.
                // Endpoint queries can skip the unused interpolation.
                if e >= hi {
                    self.delta[self.delta.len() - 1]
                } else if e <= lo {
                    self.delta[0]
                } else {
                    // On a sorted mesh, this interval identifies the same
                    // left bracket, including when knots repeat.
                    let old = hint[i];
                    let idx = if self.ordered_grid && e > grid[old - 1] && e <= grid[old] {
                        old
                    } else {
                        self.search.left_clipped(e) as usize
                    };
                    hint[i] = idx;
                    let a = grid[idx - 1];
                    let frac = (e - a) / (grid[idx] - a);
                    gather1d_elem(idx as i64, frac, false, false, self.delta)
                }
            });
            previous = denom;
            denom = std::array::from_fn(|i| dv[i] - delta[i] * vdg);
        }
        let settled = std::array::from_fn(|i| {
            let settled = (denom[i] - previous[i]).abs() <= self.params.rtol * denom[i].abs();
            if settled && (2.0 * delta[i].abs() * grad2 < 1.0) {
                denom[i]
            } else {
                f64::NAN
            }
        });
        (settled, delta)
    }

    #[inline]
    fn line_tail(
        &self,
        row: usize,
        g: &Reflection<'_>,
        inv_e: f64,
        mu: &mut [f64],
    ) -> Option<(Line, f64)> {
        let p = self.params;
        let rows = self.rows;
        let v = rows.velocity[row];
        let [vx, vy, vz] = v;
        let [gx, gy, gz] = g.g;
        let [dx, dy, dz] = rows.gradient[row];
        let grad2 = rows.gradient_sq[row];
        let gamma = rows.gamma[row];
        let (r_num, r_den) = line_recoil_elem(g.g2, g.n_dot_g, inv_e);
        let (dv, vg) = recoil_pair_tail_elem(v, g.g, r_num, rows.denom[row], r_den);
        let ([denom], [delta]) =
            self.root_lanes([dv], [vg], rows.velocity_dot_gradient[row], grad2);
        let [omega, vdg, detuning, k_dot_g, _, k_dot_v] = kin_elem(&[
            vx, vy, vz, gx, gy, gz, dx, dy, dz, g.n_dot_g, delta, denom, g.g2, r_num, r_den,
        ]);
        let (k, energy) = line_energy_elem(omega, delta, grad2, p.hbarc);
        if !energy_allowed(energy, true, p.lo_keep, p.hi_keep) {
            return None;
        }
        let (slope, allowed) = slope_allowed_elem(denom, omega, inv_e, gamma);
        if !allowed {
            return None;
        }
        let [cr, ci, ur, ui] = self.sample_tables(g, energy, mu);
        let [sx, sy, sz] = g.es;
        let [px, py, pz] = g.ep;
        let (a2, _, _) = amp_elem(&[
            vx, vy, vz, sx, sy, sz, px, py, pz, dx, dy, dz, omega, delta, g.g_dot_es, g.g_dot_ep,
            cr, ci, ur, ui, g.g2, k, vdg, k_dot_g, k_dot_v, gamma, detuning, p.compton,
        ]);
        Some((
            Line {
                omega,
                energy,
                slope,
            },
            a2,
        ))
    }

    #[inline]
    fn sample_tables(&self, g: &Reflection<'_>, energy: f64, mu: &mut [f64]) -> [f64; 4] {
        let (idx, frac, below, above) = bracket_elem(&self.search, energy);
        let grid = self.search.grid();
        let coupling = g
            .couplings
            .map(|tab| gather1d_elem(idx, frac, below, above, tab));
        match self.attenuation {
            Attenuation::Slab(log_mu) => {
                let log_frac = log_fraction_elem(grid, self.log_span, idx as usize, energy);
                mu[0] = gather_mu_elem(log_mu, grid.len(), idx as usize, log_frac, below, above);
            }
            Attenuation::Layered {
                tables,
                e_min,
                e_max,
            } => {
                for (slot, table) in mu.iter_mut().zip(*tables) {
                    *slot = exact_mu_element(
                        table.knots,
                        table.value,
                        table.slope,
                        *e_min,
                        *e_max,
                        energy,
                    );
                }
            }
        }
        coupling
    }
}

struct Line {
    omega: f64,
    energy: f64,
    slope: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cxr_block::{
        block_kinematics, in_medium_root, line_amplitudes, recoil_pair_tail, slope_allowed,
    };
    use crate::cxr_survivors::escape_survivors;
    use crate::escape::piece_mean_transmission;
    use crate::line_interp::{line_bracket, line_gather};
    use crate::recoil::{BcastArg, BcastGrid, HBARC_EV_ANG, M_E_EV, line_recoil_terms};

    fn chain(
        rows: &Segments<'_>,
        g: &Reflections<'_>,
        tables: &Couplings<'_>,
        log_mu: &[f64],
        p: &Parameters,
    ) -> Survivors {
        let (nr, ng) = (rows.velocity.len(), g.g.len());
        let shape = [nr, ng];
        let grid = BcastGrid::new(shape.to_vec()).unwrap();
        let row = |a| BcastArg::new(&shape, &[nr, 1], a).unwrap();
        let col = |a| BcastArg::new(&shape, &[1, ng], a).unwrap();
        let full = |a| BcastArg::new(&shape, &shape, a).unwrap();
        let scalar = |v| BcastArg::scalar(v, 2);
        let n = grid.len();
        let mut num = vec![0.0; n];
        let mut den = vec![0.0; n];
        let mut inv = vec![0.0; n];
        line_recoil_terms(
            &[row(rows.gamma), col(g.g2), col(g.n_dot_g)],
            &grid,
            &mut num,
            &mut den,
            &mut inv,
            1,
        )
        .unwrap();
        let columns = |data: &[[f64; 3]]| -> [Vec<f64>; 3] {
            std::array::from_fn(|k| data.iter().map(|v| v[k]).collect())
        };
        let [vx, vy, vz] = &columns(rows.velocity);
        let [gx, gy, gz] = &columns(g.g);
        let [dx, dy, dz] = &columns(rows.gradient);
        let [sx, sy, sz] = &columns(g.es);
        let [px, py, pz] = &columns(g.ep);
        let (dv, vg) = recoil_pair_tail(
            &[
                row(vx),
                row(vy),
                row(vz),
                col(gx),
                col(gy),
                col(gz),
                full(&num),
                row(rows.denom),
                full(&den),
            ],
            &grid,
            1,
        )
        .unwrap();
        let root = in_medium_root(
            &full(&dv),
            &full(&vg),
            Some(&row(rows.velocity_dot_gradient)),
            Some(&row(rows.gradient_sq)),
            tables.delta,
            tables.energy,
            p.hbarc,
            p.rtol,
            &grid,
            1,
        )
        .unwrap();
        let kin = block_kinematics(
            &[
                row(vx),
                row(vy),
                row(vz),
                col(gx),
                col(gy),
                col(gz),
                row(dx),
                row(dy),
                row(dz),
                col(g.n_dot_g),
                full(&root.delta),
                full(&root.denom),
                col(g.g2),
                full(&num),
                full(&den),
            ],
            &grid,
            1,
        )
        .unwrap();
        let bracket = line_bracket(
            &kin.omega_res,
            &root.delta,
            rows.gradient_sq,
            (nr, 1),
            rows.electron,
            (nr, 1),
            tables.energy,
            p.hbarc,
            p.lo_keep,
            p.hi_keep,
            ng,
            1,
        )
        .unwrap();
        let (slope, allowed) = slope_allowed(
            &[
                full(&root.denom),
                full(&kin.omega_res),
                full(&inv),
                row(rows.gamma),
            ],
            &grid,
            1,
        )
        .unwrap();
        let keep: Vec<_> = bracket
            .keep
            .iter()
            .zip(allowed)
            .map(|(a, b)| *a & b)
            .collect();
        let [cr, ci, ur, ui] = tables.values;
        let nt = tables.energy.len();
        let gathered = line_gather(
            &bracket.idx,
            &bracket.frac,
            &bracket.log_frac,
            &bracket.below,
            &bracket.above,
            cr,
            ci,
            ur,
            ui,
            nt,
            log_mu,
            log_mu.len() / nt,
            g.table_row,
            ng,
            1,
        )
        .unwrap();
        let amp = line_amplitudes(
            &[
                row(vx),
                row(vy),
                row(vz),
                col(sx),
                col(sy),
                col(sz),
                col(px),
                col(py),
                col(pz),
                row(dx),
                row(dy),
                row(dz),
                full(&kin.omega_res),
                full(&root.delta),
                col(g.g_dot_es),
                col(g.g_dot_ep),
                full(&gathered.chi_re),
                full(&gathered.chi_im),
                full(&gathered.u_re),
                full(&gathered.u_im),
                col(g.g2),
                full(&bracket.k_mag),
                full(&kin.v_dot_g),
                full(&kin.k_dot_g),
                full(&kin.k_dot_v),
                row(rows.gamma),
                full(&kin.detuning),
                scalar(p.compton),
            ],
            &grid,
            false,
            1,
        )
        .unwrap();
        let mut t_raw = vec![0.0; n];
        piece_mean_transmission(
            rows.fraction,
            rows.path_start,
            rows.path_end,
            &gathered.mu,
            nr,
            rows.pieces,
            1,
            ng,
            &mut t_raw,
            1,
        )
        .unwrap();
        escape_survivors(
            &[
                full(&kin.omega_res),
                row(rows.t_l),
                full(&t_raw),
                row(rows.piece_fraction),
                full(&slope),
                full(&amp.a2),
                col(g.wm),
                scalar(p.alpha_fs),
                scalar(p.pref_c1),
                scalar(2.0 * p.hbarc),
                full(&bracket.e_res),
            ],
            &keep,
            &grid,
            1,
        )
        .unwrap()
    }

    #[test]
    fn full_chain_bits_with_random_and_special_pairs() {
        let (nr, ng, nt) = (137, 389, 65);
        assert!(nr * ng > 3 * BLOCK_PAIRS);
        let mut seed = 0xABCD_9876_1234_5678_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64
        };
        let mut sample =
            |n, offset, scale| (0..n).map(|_| offset + scale * next()).collect::<Vec<_>>();
        let mut velocity: Vec<_> = sample(nr * 3, 0.1, 0.9).as_chunks::<3>().0.to_vec();
        velocity[1] = [-0.0, f64::NAN, -f64::NAN];
        velocity[3] = [f64::INFINITY, f64::NEG_INFINITY, 0.0];
        let mut gradient: Vec<_> = sample(nr * 3, -0.2, 0.4).as_chunks::<3>().0.to_vec();
        gradient[0] = [0.0, -0.0, 0.0];
        let dot = |a: &[f64; 3], b: &[f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let grad_sq: Vec<_> = gradient.iter().map(|v| dot(v, v)).collect();
        let v_dot_grad: Vec<_> = velocity
            .iter()
            .zip(&gradient)
            .map(|(v, g)| dot(v, g))
            .collect();
        let mut denom = sample(nr, 0.3, 0.7);
        denom[4] = -0.0;
        let mut t_l = sample(nr, 0.2, 20.0);
        t_l[5] = f64::INFINITY;
        t_l[6] = -0.0;
        let mut path_start = sample(nr * 2, 0.0, 50.0);
        path_start[7 * 2] = f64::NEG_INFINITY;
        let electron: Vec<_> = (0..nr).map(|i| i % 17 != 0).collect();
        let rows = Segments {
            velocity: &velocity,
            gradient: &gradient,
            gradient_sq: &grad_sq,
            velocity_dot_gradient: &v_dot_grad,
            denom: &denom,
            gamma: &sample(nr, 2.0, 9.0),
            t_l: &t_l,
            electron: &electron,
            piece_fraction: &sample(nr, 0.5, 0.5),
            fraction: &vec![0.5; nr * 2],
            path_start: &path_start,
            path_end: &sample(nr * 2, 40.0, 50.0),
            pieces: 2,
        };
        let mut g = sample(ng * 3, -1.0, 4.0).as_chunks::<3>().0.to_vec();
        g[0] = [-6.0, -5.0, -4.0];
        g[1] = [10.0, 8.0, 5.0];
        let es = sample(ng * 3, -0.5, 1.0).as_chunks::<3>().0.to_vec();
        let ep = sample(ng * 3, -0.5, 1.0).as_chunks::<3>().0.to_vec();
        let refs = Reflections {
            g: &g,
            es: &es,
            ep: &ep,
            g2: &g.iter().map(|v| dot(v, v)).collect::<Vec<_>>(),
            n_dot_g: &sample(ng, -0.6, 1.2),
            g_dot_es: &g
                .iter()
                .zip(&es)
                .map(|(g, p)| dot(g, p))
                .collect::<Vec<_>>(),
            g_dot_ep: &g
                .iter()
                .zip(&ep)
                .map(|(g, p)| dot(g, p))
                .collect::<Vec<_>>(),
            wm: &sample(ng, 0.0, 1.0),
            table_row: &(0..ng as i32).map(|k| k % 3).collect::<Vec<_>>(),
        };
        let energy: Vec<_> = (0..nt).map(|i| 4000.0 + i as f64 * 125.0).collect();
        let mut chi_re = sample(3 * nt, -1e-5, 2e-5);
        chi_re[nt - 1] = f64::NAN;
        let tables = Couplings {
            energy: &energy,
            delta: &sample(nt, 0.0, 1e-5),
            values: [
                &chi_re,
                &sample(3 * nt, -1e-5, 2e-5),
                &sample(3 * nt, 0.0, 1e-6),
                &sample(3 * nt, 0.0, 1e-6),
            ],
        };
        let log_mu = sample(2 * nt, -9.0, 2.0);
        let p = Parameters {
            hbarc: HBARC_EV_ANG,
            rtol: 1e-9,
            lo_keep: 0.0,
            hi_keep: 1e6,
            compton: HBARC_EV_ANG / M_E_EV,
            alpha_fs: 1.0 / 137.036,
            pref_c1: 2.5,
        };
        let want = chain(&rows, &refs, &tables, &log_mu, &p);
        assert!(want.index.len() > 1000);
        assert!(want.e_res.iter().any(|&e| e < energy[0]));
        assert!(want.e_res.iter().any(|&e| e > energy[nt - 1]));
        assert!(!want.index.iter().any(|&i| i / ng as i64 == 6));
        for threads in [1, 4, 11] {
            let got = incoherent_block(
                &rows,
                &refs,
                &tables,
                &Attenuation::Slab(&log_mu),
                &p,
                threads,
            )
            .unwrap();
            assert_eq!(got.index, want.index);
            for (got, want) in [
                (&got.e_res, &want.e_res),
                (&got.a_width, &want.a_width),
                (&got.weight, &want.weight),
            ] {
                assert_eq!(got.len(), want.len());
                for (i, (&actual, &expected)) in got.iter().zip(want).enumerate() {
                    assert_eq!(
                        actual.to_bits(),
                        expected.to_bits(),
                        "survivor {i}, threads={threads}"
                    );
                }
            }
        }
    }

    #[test]
    fn partial_groups_and_rejected_columns_match_scalar_for_both_absorbers() {
        let velocity = [[0.75, -0.0, 0.125], [f64::NAN; 3], [0.75, 0.125, 0.0]];
        let rows = Segments {
            velocity: &velocity,
            gradient: &[[0.03, -0.07, 0.09]; 3],
            gradient_sq: &[0.0139; 3],
            velocity_dot_gradient: &[0.03375, f64::NAN, 0.01375],
            denom: &[0.5, 0.5, -0.5],
            gamma: &[8.0; 3],
            t_l: &[2.0, 3.0, 4.0],
            electron: &[true; 3],
            piece_fraction: &[0.9, 1.0, 0.8],
            fraction: &[0.25, 0.75, 0.6, 0.4, 0.5, 0.5],
            path_start: &[],
            path_end: &[],
            pieces: 2,
        };
        let gx = [2.0, -2.0, 3.0, f64::NAN, 4.0, 0.001, 50.0];
        let g = gx.map(|x| [x, 0.0, -0.0]);
        let g2 = gx.map(|x| x * x);
        let g_dot_es = gx.map(|x| x * 0.1);
        let g_dot_ep = gx.map(|x| x * -0.2);
        let es = [[0.1, 1.0, 0.03]; 7];
        let ep = [[-0.2, 0.07, 1.0]; 7];
        let n_dot_g = gx.map(|x| x * 0.3);
        let wm = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        let table_row = [0, 1, 1, 0, 0, 1, 0];
        let reflections = |columns: std::ops::Range<usize>| Reflections {
            g: &g[columns.clone()],
            es: &es[columns.clone()],
            ep: &ep[columns.clone()],
            g2: &g2[columns.clone()],
            n_dot_g: &n_dot_g[columns.clone()],
            g_dot_es: &g_dot_es[columns.clone()],
            g_dot_ep: &g_dot_ep[columns.clone()],
            wm: &wm[columns.clone()],
            table_row: &table_row[columns],
        };
        let energy = [4000.0, 7000.0, 10_000.0];
        let tables = Couplings {
            energy: &energy,
            delta: &[1e-5, 2e-5, 3e-5],
            values: [
                &[1e-5, 2e-5, 3e-5, -2e-5, 1e-5, 2e-5],
                &[2e-6, 1e-6, 3e-6, 3e-6, 2e-6, 1e-6],
                &[3e-6, 2e-6, 1e-6, 2e-6, 1e-6, 4e-6],
                &[4e-7, 2e-7, 3e-7, 1e-7, 2e-7, 4e-7],
            ],
        };
        let p = Parameters {
            hbarc: HBARC_EV_ANG,
            rtol: 1e-9,
            lo_keep: 0.0,
            hi_keep: 20_000.0,
            compton: HBARC_EV_ANG / M_E_EV,
            alpha_fs: 1.0 / 137.036,
            pref_c1: 2.5,
        };
        let layers = [
            ExactMu {
                knots: &energy,
                value: &[0.01, 0.02, 0.03],
                slope: &[0.000_001, 0.000_002, 0.0],
            },
            ExactMu {
                knots: &[2000.0, 10_000.0, 12_000.0],
                value: &[0.025, 0.02, 0.01],
                slope: &[-0.000_002, -0.000_001, 0.0],
            },
        ];
        let slab = Attenuation::Slab(&[-5.0, -6.0, -5.5, -4.0, -4.5, -3.5]);
        let layered = Attenuation::Layered {
            tables: &layers,
            e_min: 2000.0,
            e_max: 25_000.0,
        };
        let start = [3.0, 9.0, 3.5, 3.0, 8.0, 2.0, 5.0, 5.0, 2.5, 4.0, 3.5, 4.0];
        let end = [4.0, 9.0, 5.0, 6.5, 8.0, 2.5, 5.0, 5.0, 3.5, 4.0, 6.0, 2.0];
        for (layers, attenuation) in [(1, slab), (2, layered)] {
            let rows = Segments {
                path_start: &start[..6 * layers],
                path_end: &end[..6 * layers],
                ..rows
            };
            for cols in [1, 2, 3, 5, 7] {
                let want: Vec<_> = (0..cols)
                    .filter_map(|col| {
                        let line = incoherent_block(
                            &rows,
                            &reflections(col..col + 1),
                            &tables,
                            &attenuation,
                            &p,
                            1,
                        )
                        .unwrap();
                        if [0, 2, 4].contains(&col) {
                            assert_eq!(line.index, [0]);
                            Some((col as i64, line.e_res[0], line.a_width[0], line.weight[0]))
                        } else {
                            assert!(line.index.is_empty());
                            None
                        }
                    })
                    .collect();
                let got =
                    incoherent_block(&rows, &reflections(0..cols), &tables, &attenuation, &p, 4)
                        .unwrap();
                assert_eq!(got.index.len(), want.len(), "layers={layers}, cols={cols}");
                for (i, &(index, energy, width, weight)) in want.iter().enumerate() {
                    assert_eq!(got.index[i], index);
                    assert_eq!(got.e_res[i].to_bits(), energy.to_bits());
                    assert_eq!(got.a_width[i].to_bits(), width.to_bits());
                    assert_eq!(got.weight[i].to_bits(), weight.to_bits());
                }
            }
        }
    }
}
