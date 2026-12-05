//! Strang depth evolution in the planar solver's slot-restricted Bloch basis.
//!
//! Dense products use one faer worker per block. The cell-axis FFTs use
//! contiguous lanes of grid-point pairs. The band trace and loss are reduced
//! in block order, so changing the worker count leaves the output bits intact.
//!
//! Validation: cr-density-matrix-split-operator, cr-dechanneling-collapse

use std::sync::Arc;

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use rustfft::{Fft, FftPlanner};

use crate::{Complex, QuantumError, coherence::GridDims, parallel};

type C64 = Complex<f64>;
const ONE: C64 = C64::new(1.0, 0.0);
const FFT_TILE_POINTS: usize = 64;

/// Owned, row-major jump and loss operators for one eigenbasis.
pub struct JumpOperators {
    /// Full-basis indices of the active slots, shared by all blocks.
    pub active: Vec<usize>,
    /// Full-basis indices outside the active slots.
    pub rest: Vec<usize>,
    /// Retained states in each block, shape `(cells, active)`.
    pub keep: Vec<bool>,
    /// Map into cell-grid samples, shape `(cells, grid, active)`.
    pub to_grid: Vec<C64>,
    /// Adjoint of the cell-grid map, shape `(cells, active, grid)`.
    pub from_grid: Vec<C64>,
    /// Cell-grid map of the rest slots, shape `(cells, grid, rest)`.
    pub rest_grid: Vec<C64>,
    /// Unit-scale loss operator, shape `(cells, active, active)`.
    pub loss: Vec<C64>,
    /// Unit-scale cell kernel in Fourier space, shape `(cells, grid, grid)`.
    pub cell_kernel: Vec<C64>,
    /// Transposed plane-wave Gram matrices, shape `(cells, grid, grid)`.
    pub wave_gram: Vec<C64>,
}

/// Cached jump operators and FFT plans for one basis.
pub struct DensityStepper {
    dims: GridDims,
    ops: JumpOperators,
    forward: Arc<dyn Fft<f64>>,
    inverse: Arc<dyn Fft<f64>>,
}

/// Evolved slot density and the flux accumulated during the requested steps.
pub struct DensityStep {
    /// Slot-restricted density blocks, shape `(cells, active, active)`.
    pub rho: Vec<C64>,
    /// Cumulative in-band free flux, shape `(cells, active + rest)`.
    pub free: Vec<f64>,
    /// Cumulative flux outside the represented band.
    pub overflow: f64,
    /// Integrated incoming jump density, when requested for a single step.
    pub source: Option<Vec<C64>>,
}

struct Jump {
    inside: Vec<C64>,
    free: Vec<f64>,
    band: f64,
}

struct GridWorkspace {
    blocks: Vec<C64>,
    lanes: Vec<C64>,
}

struct StepWorkspace {
    density: Vec<C64>,
    grid: GridWorkspace,
    with_source: bool,
}

fn block<T>(data: &[T], index: usize, len: usize) -> &[T] {
    &data[index * len..][..len]
}

fn require_length(len: usize, dims: &[usize], message: &'static str) -> Result<(), QuantumError> {
    if dims
        .iter()
        .try_fold(1usize, |size, &dim| size.checked_mul(dim))
        != Some(len)
    {
        return Err(QuantumError::DensityInput(message));
    }
    Ok(())
}

impl DensityStepper {
    /// Validate the owned operators and prepare the cell-axis FFTs.
    ///
    /// `dims.n` is the number of active slots. Active and rest slots must
    /// partition the full basis.
    pub fn new(dims: GridDims, mut ops: JumpOperators) -> Result<Self, QuantumError> {
        let GridDims { n_cells, n_grid, n } = dims;
        if n_cells == 0 || n_grid == 0 {
            return Err(QuantumError::DensityInput(
                "to_grid needs positive cell and grid dimensions",
            ));
        }
        let rest = ops.rest.len();
        if ops.active.len() != n {
            return Err(QuantumError::DensityInput(
                "active must match the slot dimension of to_grid",
            ));
        }
        require_length(
            ops.keep.len(),
            &[n_cells, n],
            "keep shape does not match to_grid",
        )?;
        require_length(
            ops.to_grid.len(),
            &[n_cells, n_grid, n],
            "to_grid shape is invalid",
        )?;
        require_length(
            ops.from_grid.len(),
            &[n_cells, n, n_grid],
            "from_grid shape does not match to_grid",
        )?;
        require_length(
            ops.rest_grid.len(),
            &[n_cells, n_grid, rest],
            "rest_grid shape does not match to_grid and rest",
        )?;
        require_length(
            ops.loss.len(),
            &[n_cells, n, n],
            "loss shape does not match to_grid",
        )?;
        require_length(
            ops.cell_kernel.len(),
            &[n_cells, n_grid, n_grid],
            "cell_kernel shape does not match to_grid",
        )?;
        require_length(
            ops.wave_gram.len(),
            &[n_cells, n_grid, n_grid],
            "wave_gram shape does not match to_grid",
        )?;
        let mut seen = vec![false; n + rest];
        for (name, slots) in [
            ("active contains an invalid or repeated slot", &ops.active),
            ("rest contains an invalid or repeated slot", &ops.rest),
        ] {
            for &slot in slots {
                match seen.get_mut(slot) {
                    Some(bit) if !*bit => *bit = true,
                    _ => return Err(QuantumError::DensityInput(name)),
                }
            }
        }

        // Store the kernel in the same point-major layout as the FFT lanes.
        let points = n_grid * n_grid;
        let mut kernel = vec![C64::default(); ops.cell_kernel.len()];
        for (r, slab) in ops.cell_kernel.chunks_exact(points).enumerate() {
            for (lane, &value) in kernel.chunks_exact_mut(n_cells).zip(slab) {
                lane[r] = value;
            }
        }
        ops.cell_kernel = kernel;

        let mut planner = FftPlanner::new();
        Ok(Self {
            dims,
            ops,
            forward: planner.plan_fft_forward(n_cells),
            inverse: planner.plan_fft_inverse(n_cells),
        })
    }

    /// Shape of the input propagator and density blocks.
    #[must_use]
    pub fn density_shape(&self) -> [usize; 3] {
        let GridDims { n_cells, n, .. } = self.dims;
        [n_cells, n, n]
    }

    /// Shape of the energy-basis free-flux array.
    #[must_use]
    pub fn free_shape(&self) -> [usize; 2] {
        [
            self.dims.n_cells,
            self.ops.active.len() + self.ops.rest.len(),
        ]
    }

    /// Advance by `n_steps` of length `dz`, with one half-step propagator
    /// and constant kernel scale. Free and overflow flux are added step by step.
    /// The incoming jump density is available for a single step.
    #[allow(clippy::too_many_arguments)]
    pub fn steps(
        &self,
        half: &[C64],
        mut rho: Vec<C64>,
        dz: f64,
        scale: f64,
        n_steps: usize,
        threads: usize,
        with_source: bool,
    ) -> Result<DensityStep, QuantumError> {
        if with_source && n_steps != 1 {
            return Err(QuantumError::DensityInput(
                "with_source requires n_steps == 1",
            ));
        }
        let [cells, n, _] = self.density_shape();
        let [_, size] = self.free_shape();
        require_length(
            half.len(),
            &[cells, n, n],
            "half shape does not match to_grid",
        )?;
        require_length(
            rho.len(),
            &[cells, n, n],
            "rho shape does not match to_grid",
        )?;
        let mut free = vec![0.0; cells * size];
        let mut overflow = 0.0;
        let mut source = with_source.then(Vec::new);
        if n_steps > 0 && n > 0 {
            let grid_len = self.ops.cell_kernel.len();
            let mut work = StepWorkspace {
                density: vec![C64::default(); rho.len()],
                grid: GridWorkspace {
                    blocks: vec![C64::default(); grid_len],
                    lanes: vec![C64::default(); grid_len],
                },
                with_source,
            };
            for _ in 0..n_steps {
                let step = self.step(half, rho, dz, scale, threads, &mut work);
                rho = step.rho;
                for (sum, flux) in free.iter_mut().zip(step.free) {
                    *sum += flux;
                }
                overflow += step.overflow;
                source = step.source;
            }
        }
        Ok(DensityStep {
            rho,
            free,
            overflow,
            source,
        })
    }

    fn step(
        &self,
        half: &[C64],
        mut rho: Vec<C64>,
        dz: f64,
        scale: f64,
        threads: usize,
        work: &mut StepWorkspace,
    ) -> DensityStep {
        let GridDims { n_cells, n_grid, n } = self.dims;
        let block_threads = threads.min(n_cells);
        let factor = scale / (n_grid as f64).powi(2);
        let density = &mut work.density;
        sandwich_blocks(density, half, &rho, n, block_threads);
        let first = self.jump(density, factor, threads, &mut work.grid);
        let second = self.jump(&first.inside, factor, threads, &mut work.grid);
        let loss1 = self.loss_rate(density, scale, block_threads);
        let loss2 = self.loss_rate(&first.inside, scale, block_threads);
        let dz2 = 0.5 * dz.powi(2);
        let source = work.with_source.then(|| {
            density
                .iter()
                .zip(&first.inside)
                .map(|(&half, &jump)| half * dz + jump * dz2)
                .collect()
        });

        for ((value, first), second) in density.iter_mut().zip(first.inside).zip(second.inside) {
            *value = *value + first * dz + second * dz2;
        }
        let free = first
            .free
            .into_iter()
            .zip(second.free)
            .map(|(a, b)| dz * a + dz2 * b)
            .collect();
        let overflow = dz * (loss1 - first.band) + dz2 * (loss2 - second.band);

        sandwich_blocks(&mut rho, half, density, n, block_threads);
        parallel::for_each_chunks_mut(block_threads, &mut rho, n * n, |_, values| {
            for i in 0..n {
                values[i * n + i].im = 0.0;
                for j in i + 1..n {
                    let value = (values[i * n + j] + values[j * n + i].conj()) * 0.5;
                    values[i * n + j] = value;
                    values[j * n + i] = value.conj();
                }
            }
        });
        DensityStep {
            rho,
            free,
            overflow,
            source,
        }
    }

    fn loss_rate(&self, rho: &[C64], scale: f64, threads: usize) -> f64 {
        let GridDims { n_cells, n, .. } = self.dims;
        let mut partials = vec![0.0; n_cells];
        parallel::for_each_mut(threads, &mut partials, |r, partial| {
            let loss = block(&self.ops.loss, r, n * n);
            let rho = block(rho, r, n * n);
            for i in 0..n {
                for j in 0..n {
                    *partial += (loss[i * n + j] * rho[j * n + i]).re;
                }
            }
        });
        partials.into_iter().sum::<f64>() * scale
    }

    fn jump(&self, rho: &[C64], factor: f64, threads: usize, work: &mut GridWorkspace) -> Jump {
        let GridDims { n_cells, n_grid, n } = self.dims;
        let block_threads = threads.min(n_cells);
        let [_, size] = self.free_shape();
        let points = n_grid * n_grid;
        parallel::for_each_chunks_mut(block_threads, &mut work.blocks, points, |r, grid| {
            let to_grid =
                MatRef::from_row_major_slice(block(&self.ops.to_grid, r, n_grid * n), n_grid, n);
            let from_grid =
                MatRef::from_row_major_slice(block(&self.ops.from_grid, r, n * n_grid), n, n_grid);
            let rho = MatRef::from_row_major_slice(block(rho, r, n * n), n, n);
            let mut intermediate = faer::Mat::zeros(n_grid, n);
            matmul(
                &mut intermediate,
                Accum::Replace,
                to_grid,
                rho,
                ONE,
                Par::Seq,
            );
            matmul(
                MatMut::from_row_major_slice_mut(grid, n_grid, n_grid),
                Accum::Replace,
                &intermediate,
                from_grid,
                ONE,
                Par::Seq,
            );
        });

        self.scatter_grid(work, threads);
        let mut blocks = (0..n_cells)
            .map(|_| Jump {
                inside: vec![C64::default(); n * n],
                free: vec![0.0; size],
                band: 0.0,
            })
            .collect::<Vec<_>>();
        parallel::for_each_mut(block_threads, &mut blocks, |r, jump| {
            self.project(r, block(&work.blocks, r, points), factor, jump);
        });
        let mut band = 0.0;
        let mut free = Vec::with_capacity(n_cells * size);
        let mut inside = Vec::with_capacity(rho.len());
        for jump in blocks {
            band += jump.band;
            free.extend(jump.free);
            inside.extend(jump.inside);
        }
        Jump {
            inside,
            free,
            band: band * factor,
        }
    }

    fn scatter_grid(&self, work: &mut GridWorkspace, threads: usize) {
        let GridDims {
            n_cells, n_grid, ..
        } = self.dims;
        let points = n_grid * n_grid;
        let chunk = FFT_TILE_POINTS.min(points) * n_cells;
        let fft_threads = threads.min(work.lanes.len().div_ceil(chunk));
        let scratch_len = self
            .forward
            .get_inplace_scratch_len()
            .max(self.inverse.get_inplace_scratch_len());
        parallel::for_each_chunks_mut(fft_threads, &mut work.lanes, chunk, |tile, lanes| {
            let start = tile * FFT_TILE_POINTS;
            let end = start + lanes.len() / n_cells;
            for (r, grid) in work.blocks.chunks_exact(points).enumerate() {
                for (lane, &value) in lanes.chunks_exact_mut(n_cells).zip(&grid[start..end]) {
                    lane[r] = value;
                }
            }
            let mut scratch = vec![C64::default(); scratch_len];
            self.forward.process_with_scratch(lanes, &mut scratch);
            for (value, &kernel) in lanes.iter_mut().zip(&self.ops.cell_kernel[tile * chunk..]) {
                *value *= kernel;
            }
            self.inverse.process_with_scratch(lanes, &mut scratch);
        });
        let inverse_len = 1.0 / n_cells as f64;
        parallel::for_each_chunks_mut(threads.min(n_cells), &mut work.blocks, points, |r, grid| {
            for (value, lane) in grid.iter_mut().zip(work.lanes.chunks_exact(n_cells)) {
                *value = lane[r] * inverse_len;
            }
        });
    }

    fn project(&self, r: usize, back: &[C64], factor: f64, jump: &mut Jump) {
        let GridDims { n_grid, n, .. } = self.dims;
        let back_mat = MatRef::from_row_major_slice(back, n_grid, n_grid);
        let to_grid =
            MatRef::from_row_major_slice(block(&self.ops.to_grid, r, n_grid * n), n_grid, n);
        let from_grid =
            MatRef::from_row_major_slice(block(&self.ops.from_grid, r, n * n_grid), n, n_grid);
        let mut intermediate = faer::Mat::zeros(n, n_grid);
        matmul(
            &mut intermediate,
            Accum::Replace,
            from_grid,
            back_mat,
            ONE,
            Par::Seq,
        );
        matmul(
            MatMut::from_row_major_slice_mut(&mut jump.inside, n, n),
            Accum::Replace,
            &intermediate,
            to_grid,
            C64::new(factor, 0.0),
            Par::Seq,
        );
        let keep = block(&self.ops.keep, r, n);
        for (i, row) in jump.inside.chunks_exact_mut(n).enumerate() {
            if !keep[i] {
                jump.free[self.ops.active[i]] = row[i].re;
            }
            for (entry, &keep_j) in row.iter_mut().zip(keep) {
                if !keep[i] || !keep_j {
                    *entry = C64::default();
                }
            }
        }
        let rest = self.ops.rest.len();
        if rest > 0 {
            let rest_grid = MatRef::from_row_major_slice(
                block(&self.ops.rest_grid, r, n_grid * rest),
                n_grid,
                rest,
            );
            let mut outgoing = faer::Mat::zeros(n_grid, rest);
            matmul(
                &mut outgoing,
                Accum::Replace,
                back_mat,
                rest_grid,
                ONE,
                Par::Seq,
            );
            for (i, &slot) in self.ops.rest.iter().enumerate() {
                let sum = (0..n_grid)
                    .map(|k| (rest_grid[(k, i)].conj() * outgoing[(k, i)]).re)
                    .sum::<f64>();
                jump.free[slot] = sum * factor;
            }
        }
        let gram = block(&self.ops.wave_gram, r, n_grid * n_grid);
        jump.band = back.iter().zip(gram).map(|(&a, &b)| (a * b).re).sum();
    }
}

fn sandwich_blocks(out: &mut [C64], half: &[C64], rho: &[C64], n: usize, threads: usize) {
    parallel::for_each_chunks_mut(threads, out, n * n, |r, out| {
        let half = MatRef::from_row_major_slice(block(half, r, n * n), n, n);
        let rho = MatRef::from_row_major_slice(block(rho, r, n * n), n, n);
        let mut intermediate = faer::Mat::zeros(n, n);
        matmul(&mut intermediate, Accum::Replace, half, rho, ONE, Par::Seq);
        matmul(
            MatMut::from_row_major_slice_mut(out, n, n),
            Accum::Replace,
            &intermediate,
            half.adjoint(),
            ONE,
            Par::Seq,
        );
    });
}
