//! Host FFTs for axial MCWF and planar density jumps.
//!
//! The public transforms use SciPy's backward convention: the forward is
//! unscaled and the inverse divides by the product of the transformed axis
//! lengths. Parity with pocketfft is bounded in L2 relative to the input
//! norm, after accounting for the transform's norm gain. The differential
//! tests bound that error by 8 * eps * max(1, log2(transform size)).
//! Data movement and disjoint FFTs preserve bits across thread counts.

use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use faer::{ContiguousFwd, MatMut};
use rayon::prelude::*;
use rustfft::{Fft, FftDirection, FftPlanner};

use crate::{Complex, parallel};

type C64 = Complex<f64>;
type RowMajor<'a> = MatMut<'a, C64, usize, usize, isize, ContiguousFwd>;

// Smaller calls stay on the calling thread to avoid waking the shared pool.
const PARALLEL_MIN_POINTS: usize = 8 * 1024;

// Keep gathered lines in cache. Use power-of-two widths so adjacent SIMD
// groups stay together when a set of lines is divided into blocks.
fn column_block_size(rows: usize) -> usize {
    match rows {
        ..=32 => 64,
        33..=255 => 32,
        256.. => 16,
    }
}

// RustFFT caches its plans by length and direction. Borrow the planner only
// while obtaining Arc handles, so independent transforms run without the lock.
fn planner() -> MutexGuard<'static, FftPlanner<f64>> {
    static PLANNER: OnceLock<Mutex<FftPlanner<f64>>> = OnceLock::new();
    PLANNER
        .get_or_init(|| Mutex::new(FftPlanner::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Own an FFT input before the Python binding releases the GIL.
pub fn copy_fft_input(values: &[C64], threads: usize) -> Vec<C64> {
    const MIN_PARALLEL_COPY_POINTS: usize = 256 * 1024;
    if values.len() >= MIN_PARALLEL_COPY_POINTS
        && let Some(pool) = parallel::pool(threads)
    {
        return pool.install(|| values.par_iter().with_min_len(32 * 1024).copied().collect());
    }
    values.to_vec()
}

/// Transform C-order grids over their last two axes, in place.
///
/// The buffer may contain any number of consecutive grids.
pub fn fft2(
    values: &mut [C64],
    shape: [usize; 2],
    inverse: bool,
    threads: usize,
) -> Result<(), &'static str> {
    let points = shape[0]
        .checked_mul(shape[1])
        .filter(|&n| n > 0 && values.len().is_multiple_of(n))
        .ok_or("FFT grid axes must be positive and fit the buffer")?;
    if values.is_empty() {
        return Ok(());
    }
    let fft = Fft2::new(shape);
    let scale = inverse.then(|| 1.0 / points as f64);
    let grids = values.len() / points;
    let jobs = if grids == 1 {
        shape[1]
            .div_ceil(column_block_size(shape[0]))
            .min(points.div_ceil(8192).max(4))
    } else {
        grids.min(values.len().div_ceil(8192))
    };
    if let Some(pool) = fft_pool(values.len(), threads.min(jobs)) {
        if grids == 1 {
            let mut work = fft.workspace();
            pool.install(|| fft.apply_grid(values, inverse, &mut work, true, scale));
        } else {
            let grids_per_job = (grids / (2 * pool.current_num_threads())).max(1);
            pool.install(|| {
                values
                    .par_chunks_mut(points)
                    .with_min_len(grids_per_job)
                    .for_each_init(
                        || fft.workspace(),
                        |work, grid| fft.apply_grid(grid, inverse, work, false, scale),
                    );
            });
        }
    } else {
        let mut work = fft.workspace();
        for grid in values.chunks_exact_mut(points) {
            fft.apply_grid(grid, inverse, &mut work, false, scale);
        }
    }
    Ok(())
}

/// Transform axis 0 of a C-order buffer, in place.
pub fn fft_axis0(
    values: &mut [C64],
    length: usize,
    inverse: bool,
    threads: usize,
) -> Result<(), &'static str> {
    if length == 0 || !values.len().is_multiple_of(length) {
        return Err("FFT axis 0 must be positive and fit the buffer");
    }
    if values.is_empty() || length == 1 {
        return Ok(());
    }
    let direction = if inverse {
        FftDirection::Inverse
    } else {
        FftDirection::Forward
    };
    let fft = planner().plan_fft(length, direction);
    let columns = values.len() / length;
    let scale = inverse.then(|| 1.0 / length as f64);
    if columns == 1 {
        fft.process(values);
        if let Some(scale) = scale {
            for value in values {
                *value *= scale;
            }
        }
    } else {
        // Give each worker enough data to amortize dispatch for short columns.
        let workers = threads.min(values.len().div_ceil(16 * 1024));
        let pool = fft_pool(
            values.len(),
            workers.min(columns.div_ceil(column_block_size(length))),
        );
        let mut work = FftWorkspace::new(length, columns, fft.get_inplace_scratch_len());
        if let Some(pool) = pool {
            pool.install(|| apply_columns(values, fft.as_ref(), &mut work, true, scale));
        } else {
            apply_columns(values, fft.as_ref(), &mut work, false, scale);
        }
    }
    Ok(())
}

fn fft_pool(points: usize, threads: usize) -> Option<Arc<rayon::ThreadPool>> {
    if points >= PARALLEL_MIN_POINTS {
        parallel::pool(threads)
    } else {
        None
    }
}

fn apply_rows(values: &mut [C64], fft: &dyn Fft<f64>, scratch: &mut [C64], parallel: bool) {
    if !parallel {
        fft.process_with_scratch(values, scratch);
        return;
    }
    let rows_per_job = (4096 / fft.len()).max(1);
    values
        .par_chunks_mut(rows_per_job * fft.len())
        .for_each_init(
            || vec![C64::default(); fft.get_inplace_scratch_len()],
            |work, lines| fft.process_with_scratch(lines, work),
        );
}

fn apply_columns(
    values: &mut [C64],
    fft: &dyn Fft<f64>,
    work: &mut FftWorkspace,
    parallel: bool,
    scale: Option<f64>,
) {
    let rows = fft.len();
    let cols = values.len() / rows;
    let block_size = column_block_size(rows);
    let mut grid = MatMut::from_row_major_slice_mut(values, rows, cols)
        .try_as_row_major_mut()
        .expect("row-major FFT grid");
    if parallel {
        // Split into disjoint columns with safe strided views. Each job owns
        // its columns for both gather and scatter.
        let mut blocks = Vec::with_capacity(cols.div_ceil(block_size));
        while grid.ncols() > 0 {
            let width = grid.ncols().min(block_size);
            let (block, rest) = grid.split_at_col_mut(width);
            blocks.push(block);
            grid = rest;
        }
        let blocks_per_job = (blocks.len() / (2 * rayon::current_num_threads())).max(1);
        blocks
            .into_par_iter()
            .with_min_len(blocks_per_job)
            .for_each_init(
                || FftWorkspace::new(rows, cols, fft.get_inplace_scratch_len()),
                |work, block| apply_column_block(block, fft, work, scale),
            );
    } else {
        while grid.ncols() > 0 {
            let width = grid.ncols().min(block_size);
            let (block, rest) = grid.split_at_col_mut(width);
            apply_column_block(block, fft, work, scale);
            grid = rest;
        }
    }
}

fn apply_column_block(
    mut block: RowMajor<'_>,
    fft: &dyn Fft<f64>,
    work: &mut FftWorkspace,
    scale: Option<f64>,
) {
    let rows = block.nrows();
    let lines = &mut work.lines[..rows * block.ncols()];
    for (i, row) in block.as_mut().row_iter_mut().enumerate() {
        for (line, &sample) in lines.chunks_exact_mut(rows).zip(row.as_slice_mut().iter()) {
            line[i] = sample;
        }
    }
    fft.process_with_scratch(lines, &mut work.scratch);
    if let Some(scale) = scale {
        scatter_columns(block, lines, |value| value * scale);
    } else {
        scatter_columns(block, lines, |value| value);
    }
}

fn scatter_columns(block: RowMajor<'_>, lines: &[C64], scale: impl Fn(C64) -> C64) {
    let rows = block.nrows();
    for (i, row) in block.row_iter_mut().enumerate() {
        for (sample, line) in row.as_slice_mut().iter_mut().zip(lines.chunks_exact(rows)) {
            *sample = scale(line[i]);
        }
    }
}

pub(crate) struct Fft2 {
    pub(crate) shape: [usize; 2],
    forward: [Arc<dyn Fft<f64>>; 2],
    inverse: [Arc<dyn Fft<f64>>; 2],
    scratch_len: usize,
}

pub(crate) struct FftWorkspace {
    lines: Vec<C64>,
    scratch: Vec<C64>,
}

impl FftWorkspace {
    fn new(rows: usize, cols: usize, scratch_len: usize) -> Self {
        Self {
            lines: vec![C64::default(); rows * cols.min(column_block_size(rows))],
            scratch: vec![C64::default(); scratch_len],
        }
    }
}

impl Fft2 {
    pub(crate) fn new(shape: [usize; 2]) -> Self {
        let mut planner = planner();
        let forward = shape.map(|n| planner.plan_fft_forward(n));
        let inverse = shape.map(|n| planner.plan_fft_inverse(n));
        drop(planner);
        let scratch_len = forward
            .iter()
            .chain(&inverse)
            .map(|fft| fft.get_inplace_scratch_len())
            .max()
            .unwrap_or(0);
        Self {
            shape,
            forward,
            inverse,
            scratch_len,
        }
    }

    pub(crate) fn workspace(&self) -> FftWorkspace {
        FftWorkspace::new(self.shape[0], self.shape[1], self.scratch_len)
    }

    // Both directions are unscaled. Inverse transforms of a Fourier series
    // therefore need no extra multiplication or division.
    pub(crate) fn apply(&self, values: &mut [C64], inverse: bool, work: &mut FftWorkspace) {
        self.apply_grid(values, inverse, work, false, None);
    }

    fn apply_grid(
        &self,
        values: &mut [C64],
        inverse: bool,
        work: &mut FftWorkspace,
        parallel: bool,
        scale: Option<f64>,
    ) {
        let [x, y] = if inverse {
            &self.inverse
        } else {
            &self.forward
        };
        apply_rows(values, y.as_ref(), &mut work.scratch, parallel);
        apply_columns(values, x.as_ref(), work, parallel, scale);
    }
}
