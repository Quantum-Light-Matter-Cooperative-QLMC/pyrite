//! The surviving lines of a batched CXR block, compacted in one pass
//! (`montecarlo/spectrum/cxr/_batched.py::_batched_incoherent_block`).
//!
//! On the production route (no audit, no PXR/CBS components, no device line
//! batch) the block's escape weights are only ever read back at the surviving
//! pairs: `gm_idx = flatnonzero(keep & isfinite(weight) & (weight > 0))`, then
//! `E_res`, `a_width` and `weight` gathered at `gm_idx`. This kernel computes
//! each kept pair's prefactor, width and weight with the reference's
//! expressions (those of `cxr_block::escape_weights`) and writes only the
//! survivors, in `flatnonzero` order, so the full-size `T_abs`, `pref`,
//! `a_width`, `weight` and mask are never materialized. Pairs are compacted
//! in fixed blocks of flat indices whose survivors are concatenated in block
//! order, so the result never depends on the thread count. Lane-compatible
//! 2-D grids compact blocks of whole rows using fixed-width column groups.
//!
//! Validation: segment-escape-average

use crate::lanes::{LANES, lane_div, lane_mul, lane_rows, load_lanes};
use crate::parallel::run_parallel;
use crate::recoil::{BcastArg, BcastGrid, SpectrumHostError, check_args};
use rayon::prelude::*;

/// The argument count of [`escape_survivors`].
pub const ESCAPE_SURVIVOR_ARGS: usize = 11;

/// Target flat pairs per compaction block.
const BLOCK: usize = 16_384;

/// The surviving lines of one block: flat pair index, resonance energy,
/// `sinc^2` width and weight, in increasing flat index.
#[derive(Debug, Default)]
pub struct Survivors {
    /// `gm_idx`: the flat pair index (NumPy `intp`).
    pub index: Vec<i64>,
    /// `E_res` at the survivor.
    pub e_res: Vec<f64>,
    /// `a_width = denom * t_L / two_hbarc * 1`.
    pub a_width: Vec<f64>,
    /// `weight = pref * A2 * WM`.
    pub weight: Vec<f64>,
}

impl Survivors {
    fn append(&mut self, other: &Self) {
        self.index.extend_from_slice(&other.index);
        self.e_res.extend_from_slice(&other.e_res);
        self.a_width.extend_from_slice(&other.a_width);
        self.weight.extend_from_slice(&other.weight);
    }

    #[inline]
    pub(crate) fn push(&mut self, i: usize, e_res: f64, a_width: f64, weight: f64) {
        self.index.push(i as i64);
        self.e_res.push(e_res);
        self.a_width.push(a_width);
        self.weight.push(weight);
    }
}

/// `_escape_weights` after its transmission call, then `flatnonzero(keep &
/// ok)` and the gathers of `E_res`, `a_width` and `weight`, in one pass.
///
/// `args` holds `omega_res, t_L, T_raw, piece_fraction, denom, A2, WM,
/// alpha_fs, pref_c1, two_hbarc, E_res`, each broadcast over `grid` with
/// NumPy's rules; `keep` holds one flag per grid element, in row-major order.
/// Per kept element, in the reference's order: `T_abs = T_raw *
/// piece_fraction`, `pref = alpha_fs * omega / pref_c1 * (t_L * t_L) * T_abs`,
/// `weight = pref * A2 * WM`; the element survives when `weight` is finite
/// and positive, and its `a_width = denom * t_L / two_hbarc * 1.0`.
///
/// NumPy twins: `_batched._escape_weights`, `_kernels._cxr_weight_core` and
/// the survivor gathers of `_batched._batched_incoherent_block`. Every value
/// is computed on its own and the survivors keep their flat order, so the
/// result is bit-identical for any `threads`.
///
/// Validation: segment-escape-average
pub fn escape_survivors(
    args: &[BcastArg<'_>],
    keep: &[bool],
    grid: &BcastGrid,
    threads: usize,
) -> Result<Survivors, SpectrumHostError> {
    check_args(args, grid, ESCAPE_SURVIVOR_ARGS)?;
    let n = grid.len();
    if keep.len() != n {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    let parts: Vec<Survivors> = if lane_rows(args, grid) {
        let args = args
            .try_into()
            .expect("validated escape survivor argument count");
        let n_g = grid.shape()[1];
        let block_rows = (BLOCK / n_g).max(1);
        run_parallel(threads, || {
            keep.par_chunks(block_rows * n_g)
                .enumerate()
                .map(|(block, keep)| {
                    let mut part = Survivors::default();
                    for (row, keep) in keep.chunks_exact(n_g).enumerate() {
                        compact_row(args, grid, block * block_rows + row, keep, &mut part);
                    }
                    part
                })
                .collect()
        })
    } else {
        run_parallel(threads, || {
            keep.par_chunks(BLOCK)
                .enumerate()
                .map(|(block, keep)| {
                    let mut part = Survivors::default();
                    for (off, &kept) in keep.iter().enumerate() {
                        if kept {
                            compact_element(args, grid, block * BLOCK + off, &mut part);
                        }
                    }
                    part
                })
                .collect()
        })
    };
    Ok(concatenate(&parts))
}

pub(crate) fn concatenate(parts: &[Survivors]) -> Survivors {
    let total = parts.iter().map(|p| p.index.len()).sum();
    let mut out = Survivors {
        index: Vec::with_capacity(total),
        e_res: Vec::with_capacity(total),
        a_width: Vec::with_capacity(total),
        weight: Vec::with_capacity(total),
    };
    for part in parts {
        out.append(part);
    }
    out
}

#[inline]
fn compact_element(args: &[BcastArg<'_>], grid: &BcastGrid, i: usize, part: &mut Survivors) {
    let c = grid.split(i);
    let [
        omega,
        t_l,
        t_raw,
        fraction,
        denom,
        a2,
        wm,
        alpha_fs,
        pref_c1,
        two_hbarc,
        e_res,
    ] = std::array::from_fn(|k| args[k].at_c(grid, &c));
    if let Some((width, w)) = survivor_weight_elem(
        omega, t_l, t_raw, fraction, denom, a2, wm, alpha_fs, pref_c1, two_hbarc,
    ) {
        part.push(i, e_res, width, w);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn survivor_weight_elem(
    omega: f64,
    t_l: f64,
    t_raw: f64,
    fraction: f64,
    denom: f64,
    a2: f64,
    wm: f64,
    alpha_fs: f64,
    pref_c1: f64,
    two_hbarc: f64,
) -> Option<(f64, f64)> {
    let t = t_raw * fraction;
    let p = alpha_fs * omega / pref_c1 * (t_l * t_l) * t;
    let w = p * a2 * wm;
    (w.is_finite() && w > 0.0).then(|| (denom * t_l / two_hbarc * 1.0, w))
}

fn compact_row(
    args: &[BcastArg<'_>; ESCAPE_SURVIVOR_ARGS],
    grid: &BcastGrid,
    row: usize,
    keep: &[bool],
    part: &mut Survivors,
) {
    let start = row * keep.len();
    let (groups, tail) = keep.as_chunks::<LANES>();
    for (group, kept) in groups.iter().enumerate() {
        let col = group * LANES;
        let mut active = kept.iter().enumerate().filter(|(_, flag)| **flag);
        let Some((first, _)) = active.next() else {
            continue;
        };
        // A single kept pair needs only the scalar calculation.
        if active.next().is_none() {
            compact_element(args, grid, start + col + first, part);
            continue;
        }
        let [
            omega,
            t_l,
            t_raw,
            fraction,
            denom,
            a2,
            wm,
            alpha_fs,
            pref_c1,
            two_hbarc,
            e_res,
        ] = load_lanes(args, row, col);
        let t = lane_mul(t_raw, fraction);
        let p = lane_mul(
            lane_mul(
                lane_div(lane_mul(alpha_fs, omega), pref_c1),
                lane_mul(t_l, t_l),
            ),
            t,
        );
        let weight = lane_mul(lane_mul(p, a2), wm);
        let width = lane_mul(lane_div(lane_mul(denom, t_l), two_hbarc), [1.0; LANES]);
        for k in 0..LANES {
            if kept[k] && weight[k].is_finite() && weight[k] > 0.0 {
                part.push(start + col + k, e_res[k], width[k], weight[k]);
            }
        }
    }
    for (off, &kept) in tail.iter().enumerate() {
        if kept {
            compact_element(args, grid, start + keep.len() - tail.len() + off, part);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cxr_block::{ESCAPE_WEIGHTS_ARGS, escape_weights};
    use crate::lanes::tests::{assert_same_bits, broadcast_args, special};

    #[test]
    fn escape_survivor_lanes_match_per_element_in_flat_order() {
        // The long rows also cross a compaction block boundary.
        for cols in (1..=11).chain([997]) {
            let rows = 19;
            let lane_grid = BcastGrid::new(vec![rows, cols]).unwrap();
            let elem_grid = BcastGrid::new(vec![1, rows, cols]).unwrap();
            let keep: Vec<_> = (0..lane_grid.len())
                .map(|i| i / cols % 5 != 1 && i % 9 < 5)
                .collect();
            for shift in 0..4 {
                let value = |k, i| match k {
                    // Invalid/signed-zero weights, widths and gathered energies.
                    4 | 5 | 9 | 10 => special(i + k + 7 * shift),
                    _ => 0.5 + (i % 17 + k) as f64 * 0.071,
                };
                let lane_args = broadcast_args(&lane_grid, ESCAPE_SURVIVOR_ARGS, shift, value);
                let elem_args = broadcast_args(&elem_grid, ESCAPE_SURVIVOR_ARGS, shift, value);
                assert!(lane_rows(&lane_args, &lane_grid));
                assert!(!lane_rows(&elem_args, &elem_grid));
                let want = escape_survivors(&elem_args, &keep, &elem_grid, 1).unwrap();
                for threads in [1, 4, 11] {
                    let lane = escape_survivors(&lane_args, &keep, &lane_grid, threads).unwrap();
                    let elem = escape_survivors(&elem_args, &keep, &elem_grid, threads).unwrap();
                    for got in [&lane, &elem] {
                        assert_eq!(got.index, want.index);
                        assert_same_bits(&got.e_res, &want.e_res);
                        assert_same_bits(&got.a_width, &want.a_width);
                        assert_same_bits(&got.weight, &want.weight);
                    }
                }
            }
        }
    }

    fn block(nb: usize, ng: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
        let mut s = seed;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = nb * ng;
        let full: Vec<f64> = (0..n).map(|_| next()).collect();
        let mut a2: Vec<f64> = (0..n).map(|_| next() * 1e-3).collect();
        // Non-finite, zero and negative weights must drop out.
        for (slot, value) in a2
            .iter_mut()
            .skip(1)
            .zip([f64::INFINITY, 0.0, -1.0, f64::NAN])
        {
            *slot = value;
        }
        let keep = (0..n).map(|_| next() < 0.8).collect();
        (full, a2, keep)
    }

    /// The block's arguments in `escape_survivors` order: full `(nb, ng)`
    /// blocks, `(nb, 1)` columns, a `(1, ng)` row and scalars; the first
    /// `count` of them.
    #[allow(clippy::too_many_arguments)]
    fn block_args<'a>(
        count: usize,
        shape: &[usize],
        full: &'a [f64],
        col: &'a [f64],
        a2: &'a [f64],
        row: &'a [f64],
        e_res: &'a [f64],
    ) -> Vec<BcastArg<'a>> {
        let (nb, ng) = (shape[0], shape[1]);
        (0..count)
            .map(|k| match k {
                0 | 2 | 4 => BcastArg::new(shape, shape, full).unwrap(),
                1 | 3 => BcastArg::new(shape, &[nb, 1], col).unwrap(),
                5 => BcastArg::new(shape, shape, a2).unwrap(),
                6 => BcastArg::new(shape, &[1, ng], row).unwrap(),
                7 => BcastArg::scalar(1.0 / 137.036, 2),
                8 => BcastArg::scalar(2.5, 2),
                9 => BcastArg::scalar(2.0 * 1973.27, 2),
                _ => BcastArg::new(shape, shape, e_res).unwrap(),
            })
            .collect()
    }

    #[test]
    fn survivors_are_the_reference_gathers_in_flat_order() {
        for (nb, ng) in [(1, 1), (3, 7), (40, 997)] {
            let n = nb * ng;
            let (full, a2, keep) = block(nb, ng, 0x5EED + n as u64);
            let shape = vec![nb, ng];
            let grid = BcastGrid::new(shape.clone()).unwrap();
            let col: Vec<f64> = (0..nb).map(|r| 1.0 + r as f64).collect();
            let row: Vec<f64> = (0..ng).map(|g| 0.5 + g as f64 * 1e-3).collect();
            let e_res: Vec<f64> = full.iter().map(|v| 1e4 * (1.0 + v)).collect();
            let args = block_args(ESCAPE_SURVIVOR_ARGS, &shape, &full, &col, &a2, &row, &e_res);
            let weight_args =
                block_args(ESCAPE_WEIGHTS_ARGS, &shape, &full, &col, &a2, &row, &e_res);
            let reference = escape_weights(&weight_args, &grid, 1).unwrap();
            let want: Vec<usize> = (0..n).filter(|&i| keep[i] && reference.ok[i]).collect();
            for threads in [1, 3, 8] {
                let got = escape_survivors(&args, &keep, &grid, threads).unwrap();
                let index: Vec<usize> = got.index.iter().map(|&i| i as usize).collect();
                assert_eq!(index, want);
                for (j, &i) in want.iter().enumerate() {
                    assert_eq!(got.e_res[j].to_bits(), e_res[i].to_bits());
                    assert_eq!(got.a_width[j].to_bits(), reference.a_width[i].to_bits());
                    assert_eq!(got.weight[j].to_bits(), reference.weight[i].to_bits());
                }
            }
        }
    }

    #[test]
    fn mismatched_keep_is_rejected() {
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        let args: Vec<BcastArg<'_>> = (0..ESCAPE_SURVIVOR_ARGS)
            .map(|_| BcastArg::scalar(1.0, 2))
            .collect();
        assert!(escape_survivors(&args, &[true; 5], &grid, 1).is_err());
        assert!(escape_survivors(&args, &[true; 6], &grid, 1).is_ok());
    }
}
