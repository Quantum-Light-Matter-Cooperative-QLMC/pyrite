//! Split-step batch propagation of the axial MCWF CPU loop
//! (`montecarlo/channeling/axial_mcwf.py::AxialMCWF._run_cpu`).
//!
//! Each electron of a batch holds a `(nx, ny)` complex spectrum ``lagged``
//! that lags the physical state by half a kinetic step. One depth step is
//! ``lagged *= full; lagged = fft2(potential_phase * ifft2(lagged))`` with an
//! unnormalized forward and a `1 / (nx ny)` inverse over the last two axes,
//! exactly as `scipy.fft.fft2`/`ifft2` compute it. After each step the norm
//! ``sum(|lagged|^2) * area / cells`` is compared with the electron's jump
//! threshold; the batch stops at the first step where any live electron
//! crosses, and the Python driver handles the jumps, hooks, observations and
//! RNG draws.
//!
//! Parity with the NumPy reference is bounded, not bit-exact: `rustfft` and
//! `scipy.fft` (pocketfft) round differently, so tests bound the relative L2
//! error of the spectra and norms instead of comparing bits. The loop is
//! parallel over electrons only; every per-electron FFT, scaling and norm sum
//! runs sequentially inside its own slab, so the bits do not depend on the
//! worker count.
//!
//! Validation: cr-axial-realspace-dissipator

use std::sync::Arc;

use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};

use crate::{Complex, parallel};

type C64 = Complex<f64>;

/// Input-validation error of the axial batch stepper; the `pyrite-py`
/// binding maps it to a `ValueError`.
#[derive(Debug)]
pub enum AxialStepError {
    /// `potential_phase` does not hold `nx * ny` entries.
    PhaseLength,
    /// A grid dimension is zero.
    ZeroGrid,
    /// `area` or `cells` is not finite and positive.
    InvalidScale,
    /// `lagged` does not hold one `(nx, ny)` spectrum per electron.
    LaggedLength,
    /// `full` does not match `lagged`.
    FullLength,
    /// `thresholds` does not hold one bound per electron.
    ThresholdLength,
}

impl AxialStepError {
    /// The `ValueError` message of the binding.
    #[must_use]
    pub fn message(&self) -> &'static str {
        match self {
            Self::PhaseLength => "potential_phase must hold nx * ny entries",
            Self::ZeroGrid => "nx and ny must be positive",
            Self::InvalidScale => "area and cells must be finite and positive",
            Self::LaggedLength => "lagged must hold one (nx, ny) spectrum per electron",
            Self::FullLength => "full must match lagged in shape",
            Self::ThresholdLength => "thresholds must hold one bound per electron",
        }
    }
}

impl core::fmt::Display for AxialStepError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for AxialStepError {}

/// Cached 2-D FFT plans, potential phase and norm scale of one axial grid.
pub struct AxialStepper {
    nx: usize,
    ny: usize,
    area_over_cells: f64,
    inverse_scale: f64,
    potential_phase: Vec<C64>,
    forward_x: Arc<dyn Fft<f64>>,
    inverse_x: Arc<dyn Fft<f64>>,
    forward_y: Arc<dyn Fft<f64>>,
    inverse_y: Arc<dyn Fft<f64>>,
    scratch_len: usize,
}

/// The output of one [`AxialStepper::advance`] call.
pub struct AxialAdvance {
    /// The advanced spectra, one `(nx, ny)` slab per electron; electrons that
    /// were not live are returned untouched.
    pub lagged: Vec<C64>,
    /// The number of depth steps actually taken.
    pub steps: usize,
    /// The norms of the last taken step (of the input when `steps == 0`), one
    /// per electron.
    pub norms: Vec<f64>,
}

impl AxialStepper {
    /// Validate the grid and cache the four 1-D FFT plans of the 2-D round
    /// trip. `potential_phase` is the `(nx, ny)` row-major potential phase
    /// ``exp(-i dz U / hbar v)``; `area` and `cells` scale the norms as
    /// ``sum(|lagged|^2) * area / cells``.
    pub fn new(
        potential_phase: Vec<C64>,
        nx: usize,
        ny: usize,
        area: f64,
        cells: f64,
    ) -> Result<Self, AxialStepError> {
        if nx == 0 || ny == 0 {
            return Err(AxialStepError::ZeroGrid);
        }
        if nx.checked_mul(ny) != Some(potential_phase.len()) {
            return Err(AxialStepError::PhaseLength);
        }
        if !(area.is_finite() && area > 0.0) || !(cells.is_finite() && cells > 0.0) {
            return Err(AxialStepError::InvalidScale);
        }
        let mut planner = FftPlanner::new();
        let forward_x = planner.plan_fft_forward(nx);
        let inverse_x = planner.plan_fft_inverse(nx);
        let forward_y = planner.plan_fft_forward(ny);
        let inverse_y = planner.plan_fft_inverse(ny);
        let scratch_len = [
            forward_x.get_inplace_scratch_len(),
            inverse_x.get_inplace_scratch_len(),
            forward_y.get_inplace_scratch_len(),
            inverse_y.get_inplace_scratch_len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        Ok(Self {
            nx,
            ny,
            area_over_cells: area / cells,
            // rustfft's inverse plans are unscaled, like FFTW; scipy's ifft
            // carries the 1 / (nx ny) itself.
            inverse_scale: 1.0 / (nx * ny) as f64,
            potential_phase,
            forward_x,
            inverse_x,
            forward_y,
            inverse_y,
            scratch_len,
        })
    }

    /// The grid shape `(nx, ny)` of the spectra.
    #[must_use]
    pub fn shape(&self) -> [usize; 2] {
        [self.nx, self.ny]
    }

    /// Advance the live electrons of a batch by up to `max_steps` depth
    /// steps, stopping after the first step at which any live electron has
    /// ``norm <= threshold``.
    ///
    /// `lagged` and `full` hold one `(nx, ny)` slab per electron; `live` and
    /// `thresholds` one entry per electron. The spectra of electrons that are
    /// not live are left untouched (the reference steps them too, but its
    /// dead rows are zero, and stepping zero is a no-op). The loop is
    /// parallel over electrons with per-electron sequential arithmetic, so
    /// the returned bits do not depend on `threads`.
    pub fn advance(
        &self,
        mut lagged: Vec<C64>,
        full: &[C64],
        live: &[bool],
        thresholds: &[f64],
        max_steps: usize,
        threads: usize,
    ) -> Result<AxialAdvance, AxialStepError> {
        let electrons = live.len();
        if thresholds.len() != electrons {
            return Err(AxialStepError::ThresholdLength);
        }
        let points = self
            .nx
            .checked_mul(self.ny)
            .ok_or(AxialStepError::PhaseLength)?;
        let total = electrons
            .checked_mul(points)
            .ok_or(AxialStepError::LaggedLength)?;
        if lagged.len() != total {
            return Err(AxialStepError::LaggedLength);
        }
        if full.len() != total {
            return Err(AxialStepError::FullLength);
        }
        let mut norms = vec![0.0; electrons];
        if max_steps == 0 {
            self.reduce_norms(&lagged, &mut norms, threads);
            return Ok(AxialAdvance {
                lagged,
                steps: 0,
                norms,
            });
        }
        let mut work = vec![C64::default(); total];
        // A zero scratch length would make `par_chunks_mut(0)` panic.
        let scratch_chunk = self.scratch_len.max(1);
        let mut scratch = vec![C64::default(); electrons * scratch_chunk];
        let mut steps = 0;
        if electrons == 1 {
            // One electron: the per-step parallel region would only add
            // dispatch overhead, and running it inline computes the same bits
            // (the parallel loop executes the same per-electron closure).
            let lag = &mut lagged[..points];
            let wk = &mut work[..points];
            let sc = &mut scratch[..scratch_chunk];
            let factor = &full[..points];
            for _ in 0..max_steps {
                if live[0] {
                    self.step_spectrum(lag, wk, &mut sc[..self.scratch_len], factor);
                }
                norms[0] = lag.iter().map(|c| c.norm_sqr()).sum::<f64>() * self.area_over_cells;
                steps += 1;
                if live[0] && norms[0] <= thresholds[0] {
                    break;
                }
            }
        } else {
            // One pool entry for the whole step loop: the per-electron work is
            // unchanged, so the bits do not depend on `threads`.
            parallel::run_parallel(threads, || {
                for _ in 0..max_steps {
                    lagged
                        .par_chunks_mut(points)
                        .zip(work.par_chunks_mut(points))
                        .zip(scratch.par_chunks_mut(scratch_chunk))
                        .zip(full.par_chunks(points))
                        .zip(live.par_iter())
                        .zip(norms.par_iter_mut())
                        .for_each(|(((((lag, wk), sc), factor), &is_live), norm)| {
                            if is_live {
                                self.step_spectrum(lag, wk, &mut sc[..self.scratch_len], factor);
                            }
                            *norm = lag.iter().map(|c| c.norm_sqr()).sum::<f64>()
                                * self.area_over_cells;
                        });
                    steps += 1;
                    if (0..electrons).any(|i| live[i] && norms[i] <= thresholds[i]) {
                        break;
                    }
                }
            });
        }
        Ok(AxialAdvance {
            lagged,
            steps,
            norms,
        })
    }

    /// One depth step of one electron's spectrum, in place in `lag` with
    /// `work` as the transpose buffer and `scratch` as the FFT workspace:
    /// `lag <- fft2(potential_phase * ifft2(lag * full))`.
    fn step_spectrum(&self, lag: &mut [C64], work: &mut [C64], scratch: &mut [C64], full: &[C64]) {
        for (value, &factor) in lag.iter_mut().zip(full) {
            *value *= factor;
        }
        // work <- ifft2(lag): inverse along the contiguous y rows, then along
        // x through a transpose into lag. One call per axis processes every
        // row chunk, exactly as the per-row calls did.
        work.copy_from_slice(lag);
        self.inverse_y.process_with_scratch(work, scratch);
        Self::transpose(work, lag, self.nx, self.ny);
        self.inverse_x.process_with_scratch(lag, scratch);
        Self::transpose(lag, work, self.ny, self.nx);
        for (value, &phase) in work.iter_mut().zip(&self.potential_phase) {
            *value *= self.inverse_scale;
            *value *= phase;
        }
        // lag <- fft2(work): forward along y, then along x.
        lag.copy_from_slice(work);
        self.forward_y.process_with_scratch(lag, scratch);
        Self::transpose(lag, work, self.nx, self.ny);
        self.forward_x.process_with_scratch(work, scratch);
        Self::transpose(work, lag, self.ny, self.nx);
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

    /// `norms[i] = sum(|lagged[i]|^2) * area / cells`, parallel over electrons.
    fn reduce_norms(&self, lagged: &[C64], norms: &mut [f64], threads: usize) {
        let points = self.nx * self.ny;
        parallel::run_parallel(threads, || {
            lagged
                .par_chunks(points)
                .zip(norms.par_iter_mut())
                .for_each(|(lag, norm)| {
                    *norm = lag.iter().map(|c| c.norm_sqr()).sum::<f64>() * self.area_over_cells;
                });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_stepper(nx: usize, ny: usize) -> AxialStepper {
        let phase = (0..nx * ny)
            .map(|i| {
                let angle = 0.37 * i as f64;
                C64::new(angle.cos(), angle.sin())
            })
            .collect();
        AxialStepper::new(phase, nx, ny, 2.5, 4.0).expect("valid stepper")
    }

    fn input(electrons: usize, nx: usize, ny: usize, seed: u64) -> (Vec<C64>, Vec<C64>) {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 2.0
        };
        let lagged = (0..electrons * nx * ny)
            .map(|_| C64::new(next(), next()))
            .collect();
        let full = (0..electrons * nx * ny)
            .map(|_| {
                let angle = next().abs();
                C64::new(angle.cos(), angle.sin())
            })
            .collect();
        (lagged, full)
    }

    /// Direct O(n^4) 2-D DFT pair matching the scipy conventions.
    fn dft2(slab: &[C64], nx: usize, ny: usize, inverse: bool) -> Vec<C64> {
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = if inverse { 1.0 / (nx * ny) as f64 } else { 1.0 };
        (0..nx * ny)
            .map(|out| {
                let ox = out / ny;
                let oy = out % ny;
                let mut sum = C64::new(0.0, 0.0);
                for i in 0..nx {
                    for j in 0..ny {
                        let angle = sign * 2.0 * std::f64::consts::PI * (ox * i) as f64 / nx as f64
                            + sign * 2.0 * std::f64::consts::PI * (oy * j) as f64 / ny as f64;
                        sum += slab[i * ny + j] * C64::new(angle.cos(), angle.sin());
                    }
                }
                sum * scale
            })
            .collect()
    }

    #[test]
    fn one_step_matches_the_direct_dft() {
        let (nx, ny) = (3usize, 2usize);
        let stepper = test_stepper(nx, ny);
        let (lagged, full) = input(1, nx, ny, 7);
        let mut work = vec![C64::default(); nx * ny];
        let mut scratch = vec![C64::default(); stepper.scratch_len];
        // Reference: lag * full, ifft2, * phase, fft2.
        let scaled: Vec<C64> = lagged.iter().zip(&full).map(|(&a, &f)| a * f).collect();
        let mut expected = dft2(&scaled, nx, ny, true);
        for (value, &phase) in expected.iter_mut().zip(&stepper.potential_phase) {
            *value *= phase;
        }
        expected = dft2(&expected, nx, ny, false);
        let mut lag = lagged.clone();
        stepper.step_spectrum(&mut lag, &mut work, &mut scratch, &full);
        let scale = expected.iter().map(|c| c.norm_sqr()).sum::<f64>();
        let error = lag
            .iter()
            .zip(&expected)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>();
        assert!(error <= 1e-24 * scale, "error {error:e}, scale {scale:e}");
    }

    #[test]
    fn advance_is_thread_count_invariant_and_stops_at_the_first_crossing() {
        let (nx, ny, electrons) = (5usize, 4usize, 3usize);
        // Strongly absorptive phase (|phase|^2 = 0.5): the norms decay.
        let phase = vec![C64::new(0.5, 0.5); nx * ny];
        let stepper =
            AxialStepper::new(phase.clone(), nx, ny, 1.0, (nx * ny) as f64).expect("valid");
        let (lagged, full) = input(electrons, nx, ny, 11);
        let live = vec![true, true, false];
        // Per-step reference norms (thresholds far below every norm).
        let far = vec![1e-300; electrons];
        let reference = stepper
            .advance(lagged.clone(), &full, &live, &far, 6, 1)
            .expect("advance");
        assert_eq!(reference.steps, 6);
        // A dead row with a nonzero spectrum is returned untouched.
        assert_eq!(
            &reference.lagged[2 * nx * ny..],
            &lagged[2 * nx * ny..],
            "dead row must be bit-identical"
        );
        // Choose a threshold between the step-2 and step-3 norms of electron 0.
        let norms_at = |steps: usize| {
            stepper
                .advance(lagged.clone(), &full, &live, &far, steps, 1)
                .expect("advance")
                .norms
        };
        let n2 = norms_at(2);
        let n3 = norms_at(3);
        assert!(n3[0] < n2[0], "absorptive phase must decay");
        let threshold = 0.5 * (n2[0] + n3[0]);
        let thresholds = vec![threshold, 1e-300, 1e-300];
        for threads in [1usize, 2, 4] {
            let result = stepper
                .advance(lagged.clone(), &full, &live, &thresholds, 6, threads)
                .expect("advance");
            assert_eq!(result.steps, 3, "stop at the first crossing step");
            for i in 0..electrons {
                assert!(
                    (result.norms[i] - n3[i]).abs() <= 1e-12 * n3[i].max(1.0),
                    "norm of electron {i}: {} vs {}",
                    result.norms[i],
                    n3[i]
                );
            }
            if threads == 1 {
                continue;
            }
            let serial = stepper
                .advance(lagged.clone(), &full, &live, &thresholds, 6, 1)
                .expect("advance");
            assert_eq!(result.steps, serial.steps);
            assert_eq!(
                result.norms, serial.norms,
                "norm bits must not depend on threads"
            );
            assert_eq!(
                result.lagged, serial.lagged,
                "spectra bits must not depend on threads"
            );
        }
    }

    #[test]
    fn zero_steps_reports_the_input_norms() {
        let (nx, ny) = (4usize, 3usize);
        let stepper = test_stepper(nx, ny);
        let (lagged, full) = input(2, nx, ny, 3);
        let live = vec![true, false];
        let thresholds = vec![0.0, 0.0];
        let result = stepper
            .advance(lagged.clone(), &full, &live, &thresholds, 0, 2)
            .expect("advance");
        assert_eq!(result.steps, 0);
        assert_eq!(result.lagged, lagged);
        for (i, norm) in result.norms.iter().enumerate() {
            let expected = lagged[i * nx * ny..(i + 1) * nx * ny]
                .iter()
                .map(|c| c.norm_sqr())
                .sum::<f64>()
                * stepper.area_over_cells;
            assert_eq!(*norm, expected);
        }
    }

    #[test]
    fn input_validation() {
        assert!(matches!(
            AxialStepper::new(vec![C64::new(1.0, 0.0)], 0, 3, 1.0, 1.0),
            Err(AxialStepError::ZeroGrid)
        ));
        assert!(matches!(
            AxialStepper::new(vec![], 2, 2, 1.0, 1.0),
            Err(AxialStepError::PhaseLength)
        ));
        assert!(matches!(
            AxialStepper::new(vec![C64::new(1.0, 0.0); 4], 2, 2, 0.0, 1.0),
            Err(AxialStepError::InvalidScale)
        ));
        let stepper = test_stepper(3, 2);
        let (lagged, full) = input(2, 3, 2, 5);
        assert!(matches!(
            stepper.advance(lagged.clone(), &full, &[true, true], &[0.0], 1, 1),
            Err(AxialStepError::ThresholdLength)
        ));
        assert!(matches!(
            stepper.advance(
                lagged[..6].to_vec(),
                &full,
                &[true, true],
                &[0.0, 0.0],
                1,
                1
            ),
            Err(AxialStepError::LaggedLength)
        ));
        assert!(matches!(
            stepper.advance(lagged.clone(), &full[..6], &[true, true], &[0.0, 0.0], 1, 1),
            Err(AxialStepError::FullLength)
        ));
    }

    #[test]
    fn round_trip_with_unit_phase_and_factor_is_the_identity() {
        let (nx, ny) = (3usize, 2usize);
        let phase = vec![C64::new(1.0, 0.0); nx * ny];
        let stepper = AxialStepper::new(phase, nx, ny, 1.0, 6.0).unwrap();
        let lag: Vec<C64> = (0..nx * ny)
            .map(|i| C64::new(i as f64, -(i as f64)))
            .collect();
        let full = vec![C64::new(1.0, 0.0); nx * ny];
        let out = stepper
            .advance(lag.clone(), &full, &[true], &[0.0], 1, 1)
            .unwrap();
        let err = lag
            .iter()
            .zip(&out.lagged)
            .map(|(a, b)| (*a - *b).norm_sqr())
            .sum::<f64>();
        assert!(err < 1e-24, "identity error {err:e}");
    }
}
