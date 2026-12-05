//! Host (CPU) twin of the batched CXR polarization terms
//! (`montecarlo/spectrum/cxr/_batched.py::_polarization_terms`).
//!
//! ``v_dot_e = vx * ex + vy * ey + vz * ez`` and ``k_dot_e = omega_res *
//! delta * (g0 * ex + g1 * ey + g2 * ez)`` are elementwise float64
//! expressions. Python evaluates them left to right as separate NumPy
//! ufuncs, so each `+` and `*` rounds on its own; the Rust twin keeps the
//! same operation order and grouping expression for expression, and Rust
//! never fuses a multiply and an add, so no value is rounded differently.
//! The eleven arguments are broadcast over the output grid with NumPy's
//! rules (`(nb, N_g)` blocks, `(1, N_g)` rows, `(nb, 1)` columns and scalars
//! in production), reading each input through its own strides. The loop runs
//! through `parallel::for_each_mut` over disjoint output slices (cached
//! rayon pool at `threads > 1`, plain iterator inline at `threads <= 1`), so
//! the result is bit-identical for any thread count.
//!
//! Validation: cbs-amplitude

use crate::parallel::for_each_mut;
use crate::recoil::{BcastArg, BcastGrid, SpectrumHostError, check_args};

/// The per-element twin of `_polarization_terms`: `(v_dot_e, k_dot_e)` from the
/// eleven arguments in the reference's order (`vx, vy, vz, ex, ey, ez, g0,
/// g1, g2, omega_res, delta`). Shared by `polarization_terms` and the fused
/// line amplitude of `cxr_block`, so both keep the identical operation order.
/// Always inlined: the fused block kernels call it per lane of their
/// vectorized row path.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn polarization_terms_elem(
    vx: f64,
    vy: f64,
    vz: f64,
    ex: f64,
    ey: f64,
    ez: f64,
    g0: f64,
    g1: f64,
    g2: f64,
    omega_res: f64,
    delta: f64,
) -> (f64, f64) {
    let v_dot_e = vx * ex + vy * ey + vz * ez;
    let k_dot_e = omega_res * delta * (g0 * ex + g1 * ey + g2 * ez);
    (v_dot_e, k_dot_e)
}

/// `_polarization_terms`: `(v_dot_e, k_dot_e)` elementwise over the broadcast
/// grid.
///
/// NumPy twin: `cxr/_batched.py::_polarization_terms`. `args` holds the eleven
/// arguments in the reference's order (`vx, vy, vz, ex, ey, ez, g0, g1, g2,
/// omega_res, delta`), each broadcast over `grid`; the output pairs are
/// written into `out`, which holds `grid.len()` entries.
///
/// Validation: cbs-amplitude
pub fn polarization_terms(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    out: &mut [(f64, f64)],
    threads: usize,
) -> Result<(), SpectrumHostError> {
    check_args(args, grid, 11)?;
    if out.len() != grid.len() {
        return Err(SpectrumHostError::RowArrayLengths);
    }
    for_each_mut(threads, out, |i, slot| {
        let c = grid.split(i);
        *slot = polarization_terms_elem(
            args[0].at_c(grid, &c),
            args[1].at_c(grid, &c),
            args[2].at_c(grid, &c),
            args[3].at_c(grid, &c),
            args[4].at_c(grid, &c),
            args[5].at_c(grid, &c),
            args[6].at_c(grid, &c),
            args[7].at_c(grid, &c),
            args[8].at_c(grid, &c),
            args[9].at_c(grid, &c),
            args[10].at_c(grid, &c),
        );
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terms_are_thread_count_invariant_and_hand_checkable() {
        // (2, 3) grid: v a (2, 1) column, e a (1, 3) row, grad columns, the rest scalars.
        let grid = BcastGrid::new(vec![2, 3]).unwrap();
        let args = vec![
            BcastArg::new(grid.shape(), &[2, 1], vec![1.0, 2.0]).unwrap(), // vx
            BcastArg::scalar(0.5, 2),                                      // vy
            BcastArg::scalar(-0.25, 2),                                    // vz
            BcastArg::new(grid.shape(), &[1, 3], vec![0.1, 0.2, 0.3]).unwrap(), // ex
            BcastArg::scalar(0.0, 2),                                      // ey
            BcastArg::scalar(1.0, 2),                                      // ez
            BcastArg::new(grid.shape(), &[2, 1], vec![0.7, -0.7]).unwrap(), // g0
            BcastArg::scalar(0.0, 2),                                      // g1
            BcastArg::scalar(0.0, 2),                                      // g2
            BcastArg::scalar(3.0, 2),                                      // omega_res
            BcastArg::new(grid.shape(), &[1, 3], vec![0.01, 0.02, 0.03]).unwrap(), // delta
        ];
        let mut reference = vec![(0.0, 0.0); grid.len()];
        polarization_terms(&args, &grid, &mut reference, 1).unwrap();
        for threads in [2usize, 7] {
            let mut out = vec![(0.0, 0.0); grid.len()];
            polarization_terms(&args, &grid, &mut out, threads).unwrap();
            assert_eq!(out, reference);
        }
        // Hand-computed first element: v_dot_e = 1*0.1 + 0.5*0 + (-0.25)*1,
        // k_dot_e = 3*0.01 * (0.7*0.1 + 0*0 + 0*1).
        let v_dot_e = 1.0 * 0.1 + 0.5 * 0.0 + -0.25 * 1.0;
        let k_dot_e = 3.0 * 0.01 * (0.7 * 0.1 + 0.0 * 0.0 + 0.0 * 1.0);
        assert_eq!(reference[0], (v_dot_e, k_dot_e));
    }

    #[test]
    fn empty_grid_is_a_no_op() {
        let grid = BcastGrid::new(vec![4, 0]).unwrap();
        let args: Vec<BcastArg<'_>> = (0..11).map(|_| BcastArg::scalar(1.0, 2)).collect();
        let mut out = Vec::new();
        polarization_terms(&args, &grid, &mut out, 4).unwrap();
        assert!(out.is_empty());
    }
}
