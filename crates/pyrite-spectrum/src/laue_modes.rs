//! The `(depth, energy)` grid of
//! `montecarlo/spectrum/diffracted_brem.py::laue_mode_intensities`.
//!
//! For each polarization (s, then p) the reference evaluates a chain of
//! complex128 NumPy expressions over the grid and adds half the squared
//! moduli of the diffracted and transmitted amplitudes into `D2` and `T2`
//! (with `cross`, also the `C`-weighted cross term into `X`). This module
//! twins that grid part element by element. The per-energy preparation stays
//! in NumPy, including the complex square root, which has no scalar model on
//! the calibrated build; it enters as the [`TERMS`] of each polarization.
//!
//! Every complex operation is the `pyrite-reference` model of the NumPy
//! operation, in the reference's order: [`numpy_complex_mul`] (a float
//! operand enters as `(x, +0.0)`, as NumPy casts it), [`numpy_complex_div`],
//! [`numpy_complex_exp`], [`numpy_complex_expm1`] and [`numpy_complex_abs`].
//! NumPy's temporary elision swaps the operands of `phase * (...)` once that
//! temporary reaches the elision threshold, and those of
//! `C[None, :] * np.conj(transmitted)` when the grid has a single depth row;
//! [`numpy_complex_rhs_elision`] decides both. `np.where` evaluates both
//! branches, but only the selected one reaches the output, so each element
//! evaluates only its own. Each element is independent and the parallel
//! blocks write disjoint slices, so the result does not depend on the thread
//! count.
//!
//! libm's complex `exp` is modeled only for finite arguments with a real part
//! below 709 ([`numpy_complex_exp_modeled`]); any other argument makes the
//! whole call stand down (`None`), and the caller keeps NumPy.

use pyrite_reference::{
    numpy_complex_abs, numpy_complex_div, numpy_complex_exp, numpy_complex_exp_modeled,
    numpy_complex_expm1, numpy_complex_mul, numpy_complex_rhs_elision,
};

use crate::parallel::for_each_mut;

/// The per-energy terms of one polarization, in order: `split` (re, im),
/// `np.where(split == 0, 1.0, split)` (re, im), `1j * lam2` (re, im),
/// `lam2 - q - kaph` (re, im), `np.sqrt(b2)` and `C`.
pub const TERMS: usize = 10;

/// Grid elements per parallel block.
const BLOCK: usize = 4096;

const I: [f64; 2] = [0.0, 1.0];
const HALF_I: [f64; 2] = [0.0, 0.5];

/// The output grids of [`laue_mode_intensities`], row-major
/// `(depth, energy)`; every element is overwritten.
#[derive(Debug)]
pub struct LaueGrids<'o> {
    /// `D2`.
    pub d2: &'o mut [f64],
    /// `T2`, when wanted.
    pub t2: Option<&'o mut [f64]>,
    /// `X` as `[re, im]`, for `cross`.
    pub x: Option<&'o mut [[f64; 2]]>,
}

/// Fill the `(depth, energy)` grids of `laue_mode_intensities` from the
/// per-energy `terms` of the s and p polarizations (equal lengths). Returns
/// false, with the grids partly written, where an argument of the complex
/// `exp` lies outside its modeled domain.
///
/// The transmitted amplitude is evaluated when `T2` or `X` is wanted; `D2`
/// never depends on it, so `laue_diffracted_intensity` skips it.
///
/// # Panics
///
/// If the two polarizations' `terms` differ in length, or a grid's length is
/// not `depth.len()` times theirs.
#[must_use]
pub fn laue_mode_intensities(
    depth: &[f64],
    terms: [&[[f64; TERMS]]; 2],
    grids: LaueGrids<'_>,
    threads: usize,
) -> bool {
    let n_e = terms[0].len();
    assert_eq!(terms[1].len(), n_e, "polarization terms differ in length");
    let n = depth.len() * n_e;
    let LaueGrids { d2, t2, x } = grids;
    assert_eq!(d2.len(), n, "D2 does not match the grid");
    assert!(
        t2.as_ref().is_none_or(|t2| t2.len() == n),
        "T2 does not match the grid"
    );
    assert!(
        x.as_ref().is_none_or(|x| x.len() == n),
        "X does not match the grid"
    );
    let swap = numpy_complex_rhs_elision(n);
    let grid = Grid {
        depth,
        terms,
        n_e,
        transmitted: t2.is_some() || x.is_some(),
        cross: x.is_some(),
        swap_transmitted: swap,
        swap_cross: depth.len() == 1 && swap,
    };
    let mut t2_blocks = t2.map(|t2| t2.chunks_mut(BLOCK));
    let mut x_blocks = x.map(|x| x.chunks_mut(BLOCK));
    let mut blocks: Vec<Block<'_>> = d2
        .chunks_mut(BLOCK)
        .enumerate()
        .map(|(b, d2)| Block {
            start: b * BLOCK,
            d2,
            t2: t2_blocks.as_mut().and_then(Iterator::next),
            x: x_blocks.as_mut().and_then(Iterator::next),
            modeled: true,
        })
        .collect();
    for_each_mut(threads, &mut blocks, |_, block| {
        block.modeled = grid.fill(block);
    });
    blocks.iter().all(|block| block.modeled)
}

/// One block of consecutive row-major grid elements and its output slices.
struct Block<'o> {
    start: usize,
    d2: &'o mut [f64],
    t2: Option<&'o mut [f64]>,
    x: Option<&'o mut [[f64; 2]]>,
    modeled: bool,
}

struct Grid<'a> {
    depth: &'a [f64],
    terms: [&'a [[f64; TERMS]]; 2],
    n_e: usize,
    transmitted: bool,
    cross: bool,
    swap_transmitted: bool,
    swap_cross: bool,
}

impl Grid<'_> {
    /// Fill one block; false as soon as an element stands down.
    fn fill(&self, block: &mut Block<'_>) -> bool {
        let (mut row, mut col) = (block.start / self.n_e, block.start % self.n_e);
        for k in 0..block.d2.len() {
            let Some((t2, d2, x)) = self.element(self.depth[row], col) else {
                return false;
            };
            block.d2[k] = d2;
            if let Some(out) = block.t2.as_deref_mut() {
                out[k] = t2;
            }
            if let Some(out) = block.x.as_deref_mut() {
                out[k] = x;
            }
            col += 1;
            if col == self.n_e {
                col = 0;
                row += 1;
            }
        }
        true
    }

    /// `(T2, D2, X)` at depth `u` and energy column `col`, summed over both
    /// polarizations from zero in the reference order.
    #[inline]
    fn element(&self, u: f64, col: usize) -> Option<(f64, f64, [f64; 2])> {
        // `u[:, None]` enters every complex product as `(u, +0.0)`.
        let depth = [u, 0.0];
        let (mut t2, mut d2, mut x_sum) = (0.0, 0.0, [0.0, 0.0]);
        for terms in self.terms {
            let [sr, si, dr, di, lr, li, mr, mi, sb2, c] = terms[col];
            // x = split[None, :] * u[:, None]
            let x = numpy_complex_mul([sr, si], depth);
            let ix = numpy_complex_mul(I, x);
            let ratio = if numpy_complex_abs(x[0], x[1]) > 1e-6 {
                // np.expm1(1j * x) / np.where(split == 0, 1.0, split)[None, :]
                numpy_complex_div(numpy_complex_expm1(ix), [dr, di])
            } else {
                // 1j * u[:, None] * (1.0 + 0.5j * x)
                let half = numpy_complex_mul(HALF_I, x);
                numpy_complex_mul(numpy_complex_mul(I, depth), [half[0] + 1.0, half[1] + 0.0])
            };
            // phase = np.exp(1j * lam2[None, :] * u[:, None])
            let arg = numpy_complex_mul([lr, li], depth);
            if !numpy_complex_exp_modeled(arg) {
                return None;
            }
            let phase = numpy_complex_exp(arg);
            // diffracted = np.sqrt(b2)[None, :] * phase * ratio
            let diffracted = numpy_complex_mul(numpy_complex_mul([sb2, 0.0], phase), ratio);
            // D2 += 0.5 * np.abs(diffracted) ** 2
            let a = numpy_complex_abs(diffracted[0], diffracted[1]);
            d2 += 0.5 * (a * a);
            if !self.transmitted {
                continue;
            }
            if !numpy_complex_exp_modeled(ix) {
                return None;
            }
            // phase * ((lam2 - q - kaph)[None, :] * ratio + np.exp(1j * x))
            let wave = numpy_complex_exp(ix);
            let mode = numpy_complex_mul([mr, mi], ratio);
            let sum = [mode[0] + wave[0], mode[1] + wave[1]];
            let transmitted = if self.swap_transmitted {
                numpy_complex_mul(sum, phase)
            } else {
                numpy_complex_mul(phase, sum)
            };
            // T2 += 0.5 * np.abs(transmitted) ** 2
            let b = numpy_complex_abs(transmitted[0], transmitted[1]);
            t2 += 0.5 * (b * b);
            if self.cross {
                // X += C[None, :] * np.conj(transmitted) * diffracted
                let conj = [transmitted[0], -transmitted[1]];
                let weighted = if self.swap_cross {
                    numpy_complex_mul(conj, [c, 0.0])
                } else {
                    numpy_complex_mul([c, 0.0], conj)
                };
                let term = numpy_complex_mul(weighted, diffracted);
                x_sum = [x_sum[0] + term[0], x_sum[1] + term[1]];
            }
        }
        Some((t2, d2, x_sum))
    }
}

#[cfg(test)]
mod tests {
    use pyrite_reference::{Site, with_mask};

    use super::*;

    /// `(T2, D2, X)`.
    type Grids = (Vec<f64>, Vec<f64>, Vec<[f64; 2]>);

    /// Every Laue site on, as calibrated on macOS arm64.
    const LAUE: u64 = Site::NumpyComplexMul.bit()
        | Site::NumpyComplexAbs.bit()
        | Site::NumpyComplexRhsElision.bit()
        | Site::NumpyComplexDiv.bit()
        | Site::NumpyComplexExp.bit()
        | Site::NumpyComplexExpm1.bit();
    /// Plain rounding everywhere; `exp` must stay on, since off it has no
    /// alternative and returns NaN.
    const PLAIN: u64 = Site::NumpyComplexExp.bit();

    fn terms(n: usize, seed: f64) -> Vec<[f64; TERMS]> {
        (0..n)
            .map(|j| {
                let t = seed + j as f64 * 0.37;
                let split = [1e-4 * (1.0 + t.sin()), 1e-7 * (1.5 + t.cos())];
                let sden = if j % 7 == 3 { [1.0, 0.0] } else { split };
                let split = if j % 7 == 3 { [0.0, 0.0] } else { split };
                [
                    split[0],
                    split[1],
                    sden[0],
                    sden[1],
                    -2e-8 * (1.0 + t.cos()),
                    3e-4 * t.sin(),
                    1e-4 * t.cos(),
                    -1e-7 * t,
                    0.01 * (2.0 + t.sin()),
                    0.5 + 0.25 * t.cos(),
                ]
            })
            .collect()
    }

    /// `(T2, D2, X)` grids, each requested one filled from NaN.
    fn run(
        depth: &[f64],
        terms: [&[[f64; TERMS]]; 2],
        t2: bool,
        x: bool,
        threads: usize,
    ) -> Option<Grids> {
        let n = depth.len() * terms[0].len();
        let mut d2_out = vec![f64::NAN; n];
        let mut t2_out = vec![f64::NAN; if t2 { n } else { 0 }];
        let mut x_out = vec![[f64::NAN; 2]; if x { n } else { 0 }];
        let grids = LaueGrids {
            d2: &mut d2_out,
            t2: t2.then_some(t2_out.as_mut_slice()),
            x: x.then_some(x_out.as_mut_slice()),
        };
        laue_mode_intensities(depth, terms, grids, threads).then_some((t2_out, d2_out, x_out))
    }

    #[test]
    fn grid_is_thread_invariant_and_skips_only_unrequested_work() {
        let depth: Vec<f64> = (0..37).map(|i| f64::from(i) * 41.0).collect();
        let s = terms(301, 0.1);
        let p = terms(301, 0.7);
        for mask in [LAUE, PLAIN] {
            with_mask(mask, || {
                let (t2, d2, x) = run(&depth, [&s, &p], true, true, 1).unwrap();
                assert!(
                    d2.iter()
                        .chain(&t2)
                        .chain(x.as_flattened())
                        .all(|v| v.is_finite())
                );
                for threads in [2, 4, 11] {
                    let other = run(&depth, [&s, &p], true, true, threads).unwrap();
                    assert_eq!(bits(&other.0), bits(&t2));
                    assert_eq!(bits(&other.1), bits(&d2));
                    assert_eq!(bits(other.2.as_flattened()), bits(x.as_flattened()));
                }
                let (_, diffracted, _) = run(&depth, [&s, &p], false, false, 3).unwrap();
                assert_eq!(bits(&diffracted), bits(&d2));
                let (plain, _, _) = run(&depth, [&s, &p], true, false, 3).unwrap();
                assert_eq!(bits(&plain), bits(&t2));
                // X alone still evaluates the transmitted amplitude it needs.
                let (_, _, alone) = run(&depth, [&s, &p], false, true, 3).unwrap();
                assert_eq!(bits(alone.as_flattened()), bits(x.as_flattened()));
            });
        }
    }

    #[test]
    fn unmodeled_exp_arguments_stand_down() {
        let depth = [0.0, 1.0, 2.0];
        let s = terms(5, 0.3);
        let mut p = terms(5, 0.9);
        with_mask(LAUE, || {
            // Growth past the modeled domain in the transmitted wave only.
            p[4][1] = -400.0;
            assert!(run(&depth, [&s, &p], false, false, 1).is_some());
            assert!(run(&depth, [&s, &p], true, false, 1).is_none());
            // A NaN phase argument.
            p[4][1] = 1e-7;
            p[2][4] = f64::NAN;
            assert!(run(&depth, [&s, &p], false, false, 2).is_none());
        });
    }

    #[test]
    fn empty_grids() {
        let s = terms(3, 0.2);
        let none: [[f64; TERMS]; 0] = [];
        with_mask(LAUE, || {
            let out = run(&[], [&s, &s], true, true, 4).unwrap();
            assert!(out.0.is_empty() && out.1.is_empty() && out.2.is_empty());
            assert!(
                run(&[1.0, 2.0], [&none, &none], false, false, 1)
                    .unwrap()
                    .1
                    .is_empty()
            );
        });
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }
}
