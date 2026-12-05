//! Fused batch evaluation of the OAM disk projection of
//! `montecarlo/channeling/vortex.py` (`CylindricalProjection.project`).
//!
//! One call projects a whole batch of live states at once. Per state `b`
//! with carrier tilt `k_t` it computes, in order,
//!
//! 1. the grid spectrum `spectrum = fft2(phi_b) / (nx ny)`, the unnormalized
//!    forward 2-D FFT of the state, scaled like NumPy's `fft2(phi) / phi.size`;
//! 2. the band-limited node values `values[r, t] = sum_a ex[r, t, a] *
//!    sum_b spectrum[a, b] * ey[r, t, b]`, reusing the disk interpolation of
//!    [`crate::disk`] row block by row block;
//! 3. the carrier tilt phase `values *= exp(i k_t . r)` at the polar nodes;
//! 4. the azimuthal harmonics `a = fft(values, axis=1) * sqrt(2 pi) / n_theta`,
//!    one forward FFT per radial ring;
//! 5. the projections `P_l = sum_r rho_weight[r] |a[r, l mod n_theta]|^2` for
//!    every reported `l`.
//!
//! Parity with the NumPy reference is bounded, not bit-exact: `rustfft` and
//! SciPy's pocketfft round differently, and the `|a|^2` contraction and the
//! rho-weight sum run in a fixed sequential order instead of BLAS's, so the
//! compared quantities agree only to rounding (tests bound them relative to
//! the largest output magnitude). The loop is parallel over states and over
//! fixed row blocks only; every per-row and per-state computation keeps a
//! fixed operation order, so the output bits never depend on `threads`.
//!
//! Validation: cr-vortex-string-coupling

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::disk::DiskInterpolator;
use crate::{Complex, QuantumError, parallel};

type C64 = Complex<f64>;

/// Largest row block of the fused interpolation; the actual block is the
/// largest divisor of the row count not above this bound, so a block never
/// spans two states of a batch.
const BLOCK_ROWS: usize = 64;

/// Owned polar bases, node coordinates, radial weights, harmonics and FFT
/// plans of one OAM disk projection.
pub struct VortexProjector {
    disk: DiskInterpolator,
    nx: usize,
    ny: usize,
    rows: usize,
    n_radial: usize,
    n_theta: usize,
    /// `x[r * n_theta + t]`, row-major polar node coordinates.
    x: Vec<f64>,
    /// `y[r * n_theta + t]`.
    y: Vec<f64>,
    /// Gauss–Legendre weights times `rho`, per radial ring.
    rho_weight: Vec<f64>,
    /// Column `l mod n_theta` of each reported `l`.
    columns: Vec<usize>,
    /// `sqrt(2 pi) / n_theta`, the azimuthal FFT scale of the reference.
    theta_scale: f64,
    /// `(nx * ny)` as `f64`, the spectrum scale of the reference.
    grid_size: f64,
    forward_x: Arc<dyn Fft<f64>>,
    forward_y: Arc<dyn Fft<f64>>,
    theta_fft: Arc<dyn Fft<f64>>,
    scratch_len: usize,
    /// Rows per interpolation block; divides `rows`.
    block: usize,
}

impl VortexProjector {
    /// Validate and take ownership of the projection's arrays.
    ///
    /// `dims` is `[n_radial, n_theta]`. `ex` is the row-major
    /// `(n_radial, n_theta, nx)` Fourier basis of the x coordinates, `ey` the
    /// `(n_radial, n_theta, ny)` one of the y coordinates, `x` and `y` the
    /// `(n_radial, n_theta)` node coordinates, `rho_weight` the `n_radial`
    /// radial weights and `ells` the reported angular momenta.
    pub fn new(
        ex: Vec<C64>,
        ey: Vec<C64>,
        x: Vec<f64>,
        y: Vec<f64>,
        rho_weight: Vec<f64>,
        ells: Vec<i64>,
        [n_radial, n_theta]: [usize; 2],
    ) -> Result<Self, QuantumError> {
        let bad = |message: &'static str| QuantumError::VortexInput(message);
        if ells.is_empty() {
            return Err(bad("ells must hold at least one angular momentum"));
        }
        if n_radial == 0 || n_theta == 0 {
            return Err(bad("n_radial and n_theta must be positive"));
        }
        let rows = n_radial
            .checked_mul(n_theta)
            .ok_or(bad("the disk is too large"))?;
        if x.len() != rows || y.len() != rows {
            return Err(bad("x and y must hold n_radial * n_theta node coordinates"));
        }
        if rho_weight.len() != n_radial {
            return Err(bad("rho_weight must hold one weight per radial ring"));
        }
        let nx = ex.len() / rows;
        let ny = ey.len() / rows;
        if nx == 0 || ny == 0 || ex.len() != rows * nx || ey.len() != rows * ny {
            return Err(bad(
                "ex and ey must hold n_radial * n_theta * nx (resp. ny) entries",
            ));
        }
        let disk = DiskInterpolator::new(ex, ey, [n_radial, n_theta, nx, ny])?;
        let n_theta_i = i64::try_from(n_theta).map_err(|_| bad("n_theta is too large"))?;
        let columns = ells
            .iter()
            .map(|&ell| {
                usize::try_from(ell.rem_euclid(n_theta_i))
                    .map_err(|_| bad("ells must hold representable angular momenta"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut planner = FftPlanner::new();
        let forward_x = planner.plan_fft_forward(nx);
        let forward_y = planner.plan_fft_forward(ny);
        let theta_fft = planner.plan_fft_forward(n_theta);
        let scratch_len = [
            forward_x.get_inplace_scratch_len(),
            forward_y.get_inplace_scratch_len(),
            theta_fft.get_inplace_scratch_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let mut block = BLOCK_ROWS.min(rows);
        while rows % block != 0 {
            block /= 2;
        }
        Ok(Self {
            disk,
            nx,
            ny,
            rows,
            n_radial,
            n_theta,
            x,
            y,
            rho_weight,
            columns,
            theta_scale: (2.0 * std::f64::consts::PI).sqrt() / n_theta as f64,
            grid_size: (nx * ny) as f64,
            forward_x,
            forward_y,
            theta_fft,
            scratch_len,
            block,
        })
    }

    /// The grid shape `(nx, ny)` of the states.
    #[must_use]
    pub fn grid_shape(&self) -> [usize; 2] {
        [self.nx, self.ny]
    }

    /// The number of reported angular momenta.
    #[must_use]
    pub fn n_ell(&self) -> usize {
        self.columns.len()
    }

    /// Project a batch of states: `P_l` of every state, row-major
    /// `(states, n_ell)`.
    ///
    /// `phis` holds one row-major `(nx, ny)` state per entry of `tilts`
    /// (each a `[k_x, k_y]` carrier tilt). The result is bit-identical for
    /// any `threads`.
    pub fn project(
        &self,
        phis: &[C64],
        tilts: &[[f64; 2]],
        threads: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        let states = tilts.len();
        let points = self
            .nx
            .checked_mul(self.ny)
            .ok_or(QuantumError::VortexInput("the grid is too large"))?;
        if states
            .checked_mul(points)
            .ok_or(QuantumError::VortexInput("phis is too large"))?
            != phis.len()
        {
            return Err(QuantumError::VortexInput(
                "phis must hold one (nx, ny) state per tilt",
            ));
        }
        let rows = self.rows;
        let n_ell = self.columns.len();
        let mut out = vec![0.0f64; states.checked_mul(n_ell).unwrap_or(0)];
        if states == 0 {
            return Ok(out);
        }
        // Stage 1: spectrum = fft2(phi) / (nx ny), one forward 2-D FFT per
        // state (y along the contiguous rows, then x through a transpose).
        let mut spectra = vec![C64::default(); phis.len()];
        parallel::for_each_chunks_mut(threads, &mut spectra, points, |b, slab| {
            let mut buf = phis[b * points..(b + 1) * points].to_vec();
            let mut scratch = vec![C64::default(); self.scratch_len];
            self.forward_y.process_with_scratch(&mut buf, &mut scratch);
            Self::transpose(&buf, slab, self.nx, self.ny);
            self.forward_x.process_with_scratch(slab, &mut scratch);
            Self::transpose(slab, &mut buf, self.ny, self.nx);
            slab.copy_from_slice(&buf);
            for value in slab.iter_mut() {
                *value /= self.grid_size;
            }
        });
        // Stage 2: node values of every state, over fixed row blocks that
        // never span two states (`block` divides `rows`).
        let (dims, _, _) = self.disk.parts();
        let [_, _, n_x, _] = dims;
        let mut partial = vec![C64::default(); states * rows * n_x];
        let mut values = vec![C64::default(); states * rows];
        let chunk = self.block * n_x;
        parallel::run_parallel(threads, || {
            partial
                .par_chunks_mut(chunk)
                .zip(values.par_chunks_mut(self.block))
                .enumerate()
                .for_each(|(i, (slab, out))| {
                    let flat_row0 = i * self.block;
                    let state = flat_row0 / rows;
                    let row0 = flat_row0 % rows;
                    let rows_in = slab.len() / n_x;
                    self.disk.interpolate_block(
                        &spectra[state * points..(state + 1) * points],
                        row0,
                        rows_in,
                        slab,
                        out,
                    );
                });
        });
        // Stage 3: tilt phase, azimuthal FFT and its scale, per ring block.
        // A chunk holds whole radial rings of one state (`ring_block` divides
        // `n_radial`), so the FFT runs over each ring's `n_theta` nodes.
        let mut ring_block = 8.min(self.n_radial);
        while !self.n_radial.is_multiple_of(ring_block) {
            ring_block /= 2;
        }
        parallel::run_parallel(threads, || {
            values
                .par_chunks_mut(ring_block * self.n_theta)
                .enumerate()
                .for_each(|(i, slab)| {
                    let flat_ring0 = i * ring_block;
                    let state = flat_ring0 / self.n_radial;
                    let ring0 = flat_ring0 % self.n_radial;
                    let [k_x, k_y] = tilts[state];
                    let mut scratch = vec![C64::default(); self.scratch_len];
                    for (r, ring) in slab.chunks_exact_mut(self.n_theta).enumerate() {
                        let node0 = (ring0 + r) * self.n_theta;
                        for (t, value) in ring.iter_mut().enumerate() {
                            let angle = k_x * self.x[node0 + t] + k_y * self.y[node0 + t];
                            *value *= C64::new(angle.cos(), angle.sin());
                        }
                    }
                    self.theta_fft.process_with_scratch(slab, &mut scratch);
                    for value in slab.iter_mut() {
                        *value *= self.theta_scale;
                    }
                });
        });
        // Stage 4: P_l = sum_r rho_weight[r] |a[r, l mod n_theta]|^2.
        parallel::for_each_chunks_mut(threads, &mut out, n_ell, |b, slab| {
            let base = b * rows;
            for (j, &column) in self.columns.iter().enumerate() {
                let mut sum = 0.0f64;
                for r in 0..self.n_radial {
                    let a = values[base + r * self.n_theta + column];
                    sum += self.rho_weight[r] * a.norm_sqr();
                }
                slab[j] = sum;
            }
        });
        Ok(out)
    }

    /// Transpose the row-major `rows x cols` matrix in `from` into the
    /// row-major `cols x rows` matrix in `to`.
    fn transpose(from: &[C64], to: &mut [C64], rows: usize, cols: usize) {
        for (i, row) in from.chunks_exact(cols).enumerate() {
            for (j, value) in row.iter().enumerate() {
                to[j * rows + i] = *value;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn projector(
        n_radial: usize,
        n_theta: usize,
        nx: usize,
        ny: usize,
        max_ell: i64,
    ) -> VortexProjector {
        let rows = n_radial * n_theta;
        let ex = (0..rows * nx)
            .map(|i| {
                let angle = 0.37 * i as f64;
                C64::new(angle.cos(), angle.sin())
            })
            .collect();
        let ey = (0..rows * ny)
            .map(|i| {
                let angle = 0.23 * i as f64;
                C64::new(angle.sin(), angle.cos())
            })
            .collect();
        let x = (0..rows).map(|i| 0.11 * i as f64).collect();
        let y = (0..rows).map(|i| -0.07 * i as f64).collect();
        let rho_weight = (0..n_radial).map(|r| 0.5 + 0.1 * r as f64).collect();
        let ells = (-max_ell..=max_ell).collect();
        VortexProjector::new(ex, ey, x, y, rho_weight, ells, [n_radial, n_theta])
            .expect("valid projector")
    }

    /// Direct O(n^3) reference of the fused pipeline for one state.
    fn reference(projector: &VortexProjector, phi: &[C64], tilt: [f64; 2]) -> Vec<f64> {
        let (nx, ny) = (projector.nx, projector.ny);
        let rows = projector.rows;
        // spectrum = fft2(phi) / (nx ny) by direct DFT.
        let mut spectrum = vec![C64::default(); nx * ny];
        for a in 0..nx {
            for b in 0..ny {
                let mut sum = C64::default();
                for i in 0..nx {
                    for j in 0..ny {
                        let angle = -2.0
                            * std::f64::consts::PI
                            * ((a * i) as f64 / nx as f64 + (b * j) as f64 / ny as f64);
                        sum += phi[i * ny + j] * C64::new(angle.cos(), angle.sin());
                    }
                }
                spectrum[a * ny + b] = sum / (nx * ny) as f64;
            }
        }
        let (_, ex, ey) = projector.disk.parts();
        let mut values = vec![C64::default(); rows];
        for r in 0..rows {
            let mut value = C64::default();
            for a in 0..nx {
                let mut partial = C64::default();
                for b in 0..ny {
                    partial += spectrum[a * ny + b] * ey[r * ny + b];
                }
                value += ex[r * nx + a] * partial;
            }
            let angle = tilt[0] * projector.x[r] + tilt[1] * projector.y[r];
            values[r] = value * C64::new(angle.cos(), angle.sin());
        }
        // Azimuthal DFT per radial ring.
        let n_theta = projector.n_theta;
        let mut a = vec![C64::default(); rows];
        for r in 0..projector.n_radial {
            for c in 0..n_theta {
                let mut sum = C64::default();
                for t in 0..n_theta {
                    let angle = -2.0 * std::f64::consts::PI * (c * t) as f64 / n_theta as f64;
                    sum += values[r * n_theta + t] * C64::new(angle.cos(), angle.sin());
                }
                a[r * n_theta + c] = sum * projector.theta_scale;
            }
        }
        projector
            .columns
            .iter()
            .map(|&column| {
                (0..projector.n_radial)
                    .map(|r| projector.rho_weight[r] * a[r * n_theta + column].norm_sqr())
                    .sum::<f64>()
            })
            .collect()
    }

    #[test]
    fn project_matches_the_direct_reference() {
        let (n_radial, n_theta, nx, ny) = (3usize, 8usize, 4usize, 5usize);
        let projector = projector(n_radial, n_theta, nx, ny, 2);
        let phi: Vec<C64> = (0..nx * ny)
            .map(|i| C64::new((0.31 * i as f64).sin(), (0.17 * i as f64).cos()))
            .collect();
        let tilts = [[0.0, 0.0], [0.7, -1.2]];
        let phis: Vec<C64> = [phi.clone(), phi.iter().map(|c| c.conj()).collect()].concat();
        let out = projector.project(&phis, &tilts, 1).expect("project");
        assert_eq!(out.len(), 2 * 5);
        for b in 0..2 {
            let expected = reference(&projector, &phis[b * nx * ny..(b + 1) * nx * ny], tilts[b]);
            for (got, want) in out[b * 5..(b + 1) * 5].iter().zip(&expected) {
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "state {b}: {got} != {want}"
                );
            }
        }
    }

    #[test]
    fn project_is_thread_count_invariant_and_handles_dead_states() {
        let (n_radial, n_theta, nx, ny) = (4usize, 16usize, 6usize, 4usize);
        let projector = projector(n_radial, n_theta, nx, ny, 3);
        let mut phis = Vec::new();
        let mut tilts = Vec::new();
        for b in 0..5 {
            for i in 0..nx * ny {
                let angle = 0.13 * (i + b * nx * ny) as f64;
                let value = if b == 3 {
                    C64::default() // a dead (zero) state
                } else {
                    C64::new(angle.cos(), angle.sin())
                };
                phis.push(value);
            }
            tilts.push([0.2 * b as f64, -0.1 * b as f64]);
        }
        let single = projector.project(&phis, &tilts, 1).expect("project");
        for threads in [2usize, 3, 8] {
            let multi = projector.project(&phis, &tilts, threads).expect("project");
            assert_eq!(single, multi, "threads={threads} changed the bits");
        }
        // The dead state projects to zero.
        assert!(single[3 * 7..4 * 7].iter().all(|&p| p == 0.0));
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        let dims = [2usize, 8usize];
        assert!(matches!(
            VortexProjector::new(
                vec![C64::new(1.0, 0.0); 2 * 8 * 3],
                vec![C64::new(1.0, 0.0); 2 * 8 * 4],
                vec![],
                vec![],
                vec![1.0, 2.0],
                vec![0],
                dims,
            ),
            Err(QuantumError::VortexInput(_))
        ));
        assert!(
            VortexProjector::new(
                vec![C64::new(1.0, 0.0); 2 * 8 * 3],
                vec![C64::new(1.0, 0.0); 2 * 8 * 4],
                vec![0.0; 2 * 8],
                vec![0.0; 2 * 8],
                vec![1.0],
                vec![0],
                dims,
            )
            .is_err()
        );
        assert!(
            VortexProjector::new(
                vec![C64::new(1.0, 0.0); 2 * 8 * 3],
                vec![C64::new(1.0, 0.0); 2 * 8 * 4],
                vec![0.0; 2 * 8],
                vec![0.0; 2 * 8],
                vec![1.0, 2.0],
                vec![],
                dims,
            )
            .is_err()
        );
        let projector = projector(2, 8, 3, 4, 1);
        let phi = vec![C64::new(1.0, 0.0); 3 * 4];
        assert!(
            projector
                .project(&phi, &[[0.0, 0.0], [0.0, 0.0]], 1)
                .is_err()
        );
        assert!(projector.project(&phi[..3], &[[0.0, 0.0]], 1).is_err());
        assert_eq!(projector.grid_shape(), [3, 4]);
        assert_eq!(projector.n_ell(), 3);
    }
}
