//! Sequential axial MCWF split step, adapted from Ferrite 56dc57a7607b
//! (crates/pyrite-quantum/src/axial_step.rs). Each simulation owns its work.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex64};

struct Directions {
    rows: Arc<dyn Fft<f64>>,
    columns: Arc<dyn Fft<f64>>,
}

/// Reuse both directional plans and scratch across depth steps and histories.
pub struct AxialStepWorkspace {
    rows: usize,
    columns: usize,
    phase: Vec<Complex64>,
    forward: Directions,
    inverse: Directions,
    transpose: Vec<Complex64>,
    scratch: Vec<Complex64>,
    inverse_scale: f64,
}

impl AxialStepWorkspace {
    pub fn new(rows: usize, columns: usize, phase: Vec<Complex64>) -> Result<Self, &'static str> {
        let points = rows
            .checked_mul(columns)
            .filter(|&n| n > 0 && n == phase.len())
            .ok_or("phase must fill a positive rectangular grid")?;
        let mut planner = FftPlanner::new();
        let forward = Directions {
            rows: planner.plan_fft_forward(columns),
            columns: planner.plan_fft_forward(rows),
        };
        let inverse = Directions {
            rows: planner.plan_fft_inverse(columns),
            columns: planner.plan_fft_inverse(rows),
        };
        let scratch_len = [
            &forward.rows,
            &forward.columns,
            &inverse.rows,
            &inverse.columns,
        ]
        .into_iter()
        .map(|fft| fft.get_inplace_scratch_len())
        .max()
        .unwrap_or(0);
        Ok(Self {
            rows,
            columns,
            phase,
            forward,
            inverse,
            transpose: vec![Complex64::default(); points],
            scratch: vec![Complex64::default(); scratch_len],
            inverse_scale: 1.0 / points as f64,
        })
    }

    pub fn shape(&self) -> [usize; 2] {
        [self.rows, self.columns]
    }

    /// Bytes used by the prepared phase and explicit FFT work arrays.
    pub fn buffer_bytes(&self) -> usize {
        (self.phase.len() + self.transpose.len() + self.scratch.len()) * size_of::<Complex64>()
    }

    /// Apply fft2(phase * ifft2(lagged * full)) to each contiguous grid.
    /// The caller owns the lagged spectrum and the current kinetic factors.
    pub fn step(
        &mut self,
        lagged: &mut [Complex64],
        full: &[Complex64],
    ) -> Result<(), &'static str> {
        let points = self.phase.len();
        if lagged.len() != full.len() || !lagged.len().is_multiple_of(points) {
            return Err("lagged and full must hold the same number of complete grids");
        }
        for (grid, factors) in lagged
            .chunks_exact_mut(points)
            .zip(full.chunks_exact(points))
        {
            for (value, &factor) in grid.iter_mut().zip(factors) {
                *value *= factor;
            }
            self.transform(grid, true);
            for (value, &phase) in grid.iter_mut().zip(&self.phase) {
                *value *= self.inverse_scale;
                *value *= phase;
            }
            self.transform(grid, false);
        }
        Ok(())
    }

    fn transform(&mut self, grid: &mut [Complex64], inverse: bool) {
        let fft = if inverse {
            &self.inverse
        } else {
            &self.forward
        };
        fft.rows.process_with_scratch(grid, &mut self.scratch);
        transpose(grid, &mut self.transpose, self.rows, self.columns);
        fft.columns
            .process_with_scratch(&mut self.transpose, &mut self.scratch);
        transpose(&self.transpose, grid, self.columns, self.rows);
    }
}

fn transpose(from: &[Complex64], to: &mut [Complex64], rows: usize, columns: usize) {
    for (i, row) in from.chunks_exact(columns).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            to[j * rows + i] = value;
        }
    }
}
