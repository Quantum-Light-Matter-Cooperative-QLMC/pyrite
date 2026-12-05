//! Coherence-transfer entries of the Lindblad jump on single-entry densities.
//!
//! [`coherence_transfer`] evaluates, in one call and in parallel over
//! columns, every generator entry that
//! `montecarlo/channeling/emission.py::emission_lines` reads from
//! `DensityMatrixSolver.jump(rho)` with `rho[b, lower, upper] = 1`: the
//! entry `inside[r, lower, upper]` of the jump for each member block `r`.
//!
//! The jump applies `to_grid @ rho @ from_grid` on the cell grid, an FFT
//! along the cell axis, the cell kernel, an inverse FFT, and
//! `from_grid @ back @ to_grid`. With the single source block `b` the round
//! trip collapses to `back[r] = grid[b] * Kc[(r - b) mod n_cells]`
//! (elementwise), where `Kc = ifft(cell_kernel, axis=0)` is passed in
//! precomputed, so each read entry is the bilinear form
//!
//! `factor * keep[r, lower] * keep[r, upper] * sum_{x, x'}
//! from_grid[r, lower, x] * to_grid[b, x, lower] * kc[(r - b) mod n_cells, x, x']
//! * from_grid[b, upper, x'] * to_grid[r, x', upper]`.
//!
//! All grid arrays are row-major: `to_grid` is `(n_cells, n_grid, n)`,
//! `from_grid` its adjoint `(n_cells, n, n_grid)`, `keep` is `(n_cells, n)`
//! and `kc` is `(n_cells, n_grid, n_grid)`.

use num_complex::Complex;
use rayon::prelude::*;

use crate::QuantumError;
use crate::parallel::run_parallel;

/// Grid dimensions of one solver's full jump operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GridDims {
    /// Number of Bloch blocks (`n_cells`).
    pub n_cells: usize,
    /// Cell-grid points per block (`n_grid`).
    pub n_grid: usize,
    /// Eigenstate slots per block (`N`); with the unrestricted operators
    /// every slot is active, so slot index equals state index.
    pub n: usize,
}

/// Compute every requested coherence-transfer entry into `out`.
///
/// The entries are described flatly, column by column: column `c` has state
/// pair `col_lower[c]`/`col_upper[c]` and source block `col_block[c]`; the
/// entries of column `c` are `out[col_start[c]..col_start[c + 1]]`, entry `i`
/// reading member block `member_block[col_start[c] + i]` (a CSR description of
/// the columns' member blocks). Columns are independent and are processed in
/// parallel over `threads` workers (inline on the calling thread when
/// `threads <= 1`); each column writes only its own output slice, so the
/// result does not depend on the thread count.
///
/// `to_grid`, `from_grid`, `keep` and `kc` are the solver's unrestricted
/// jump operators with `kc` the inverse FFT of the cell kernel along the
/// cell axis, and `factor` the jump's `scale / n_grid^2`. Returns
/// [`QuantumError`] on any inconsistent input instead of panicking.
#[allow(clippy::too_many_arguments)]
pub fn coherence_transfer(
    to_grid: &[Complex<f64>],
    from_grid: &[Complex<f64>],
    keep: &[bool],
    kc: &[Complex<f64>],
    factor: f64,
    dims: GridDims,
    col_lower: &[usize],
    col_upper: &[usize],
    col_block: &[usize],
    col_start: &[usize],
    member_block: &[usize],
    out: &mut [Complex<f64>],
    threads: usize,
) -> Result<(), QuantumError> {
    let GridDims { n_cells, n_grid, n } = dims;
    if to_grid.len() != n_cells * n_grid * n {
        return Err(QuantumError::ToGridLength);
    }
    if from_grid.len() != n_cells * n * n_grid {
        return Err(QuantumError::FromGridLength);
    }
    if keep.len() != n_cells * n {
        return Err(QuantumError::KeepLength);
    }
    if kc.len() != n_cells * n_grid * n_grid {
        return Err(QuantumError::KcLength);
    }
    let n_cols = col_block.len();
    if col_lower.len() != n_cols || col_upper.len() != n_cols || col_start.len() != n_cols + 1 {
        return Err(QuantumError::ColumnLengths);
    }
    if col_start.first() != Some(&0)
        || col_start.windows(2).any(|w| w[0] > w[1])
        || col_start[n_cols] != member_block.len()
    {
        return Err(QuantumError::ColumnStartsInvalid);
    }
    if out.len() != member_block.len() {
        return Err(QuantumError::OutLength);
    }
    if col_lower.iter().chain(col_upper).any(|&s| s >= n) {
        return Err(QuantumError::StateIndexRange);
    }
    if col_block.iter().chain(member_block).any(|&b| b >= n_cells) {
        return Err(QuantumError::BlockIndexRange);
    }
    run_parallel(threads, move || {
        // Split the output into one mutable slice per column, then run the
        // columns on the pool: each column writes only its own slice.
        let mut rest = out;
        let mut slices: Vec<&mut [Complex<f64>]> = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let (head, tail) = rest.split_at_mut(col_start[c + 1] - col_start[c]);
            slices.push(head);
            rest = tail;
        }
        slices.par_iter_mut().enumerate().for_each(|(c, out_c)| {
            // One scratch buffer per column: the columns run concurrently.
            let mut scratch = vec![Complex::new(0.0, 0.0); n_grid];
            let lower = col_lower[c];
            let upper = col_upper[c];
            let b = col_block[c];
            for (i, &r) in member_block[col_start[c]..col_start[c + 1]]
                .iter()
                .enumerate()
            {
                out_c[i] = entry(
                    to_grid,
                    from_grid,
                    keep,
                    kc,
                    factor,
                    dims,
                    b,
                    r,
                    lower,
                    upper,
                    &mut scratch,
                );
            }
        });
    });
    Ok(())
}

/// One generator entry: `inside[r, lower, upper]` of the jump of the single
/// entry `rho[b, lower, upper] = 1`, with `scratch` a reusable `n_grid` buffer.
#[allow(clippy::too_many_arguments)]
fn entry(
    to_grid: &[Complex<f64>],
    from_grid: &[Complex<f64>],
    keep: &[bool],
    kc: &[Complex<f64>],
    factor: f64,
    dims: GridDims,
    b: usize,
    r: usize,
    lower: usize,
    upper: usize,
    scratch: &mut [Complex<f64>],
) -> Complex<f64> {
    let GridDims { n_cells, n_grid, n } = dims;
    // The reference masks the jump with `keep[r, lower] & keep[r, upper]`.
    if !(keep[r * n + lower] && keep[r * n + upper]) {
        return Complex::new(0.0, 0.0);
    }
    // Cell offset of the member block: `(r - b) mod n_cells`.
    let d = (r + n_cells - b) % n_cells;
    // from_grid[b, upper, x'] and to_grid[r, x', upper] only pair with kc.
    let fb = &from_grid[(b * n + upper) * n_grid..(b * n + upper + 1) * n_grid];
    for (xp, slot) in scratch.iter_mut().enumerate() {
        *slot = fb[xp] * to_grid[(r * n_grid + xp) * n + upper];
    }
    let fl = &from_grid[(r * n + lower) * n_grid..(r * n + lower + 1) * n_grid];
    let kc_d = &kc[d * n_grid * n_grid..(d + 1) * n_grid * n_grid];
    let mut acc = Complex::new(0.0, 0.0);
    for x in 0..n_grid {
        let a = fl[x] * to_grid[(b * n_grid + x) * n + lower];
        let kc_row = &kc_d[x * n_grid..(x + 1) * n_grid];
        let mut s = Complex::new(0.0, 0.0);
        for (k, bv) in kc_row.iter().zip(scratch.iter()) {
            s += *k * *bv;
        }
        acc += a * s;
    }
    acc * factor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::type_complexity)]
    fn grid(
        n_cells: usize,
        n_grid: usize,
        n: usize,
        seed: f64,
    ) -> (
        GridDims,
        Vec<Complex<f64>>,
        Vec<Complex<f64>>,
        Vec<bool>,
        Vec<Complex<f64>>,
    ) {
        let dims = GridDims { n_cells, n_grid, n };
        let mut state = (seed * 1e9) as u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut c = |len: usize| {
            (0..len)
                .map(|_| Complex::new(next(), next()))
                .collect::<Vec<_>>()
        };
        let to_grid = c(n_cells * n_grid * n);
        let from_grid = c(n_cells * n * n_grid);
        let keep = (0..n_cells * n).map(|i| (i % 3) != 0).collect();
        let kc = c(n_cells * n_grid * n_grid);
        (dims, to_grid, from_grid, keep, kc)
    }

    /// One flat request: one column per `(lower, upper, block)` triple, every
    /// block a member of every column (so `(r - b) mod n_cells` wraps around).
    #[allow(clippy::type_complexity)]
    fn request(
        n_cells: usize,
        pairs: &[(usize, usize, usize)],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut col_lower = Vec::new();
        let mut col_upper = Vec::new();
        let mut col_block = Vec::new();
        let mut col_start = vec![0usize];
        let mut member_block = Vec::new();
        for &(lower, upper, b) in pairs {
            col_lower.push(lower);
            col_upper.push(upper);
            col_block.push(b);
            for r in 0..n_cells {
                member_block.push(r);
            }
            col_start.push(member_block.len());
        }
        (col_lower, col_upper, col_block, col_start, member_block)
    }

    /// Reference entry computed the way the algebra states it: one literal
    /// five-factor sum over the grid.
    #[allow(clippy::too_many_arguments)]
    fn reference_entry(
        to_grid: &[Complex<f64>],
        from_grid: &[Complex<f64>],
        keep: &[bool],
        kc: &[Complex<f64>],
        factor: f64,
        dims: GridDims,
        b: usize,
        r: usize,
        lower: usize,
        upper: usize,
    ) -> Complex<f64> {
        let GridDims { n_cells, n_grid, n } = dims;
        if !(keep[r * n + lower] && keep[r * n + upper]) {
            return Complex::new(0.0, 0.0);
        }
        let d = (r + n_cells - b) % n_cells;
        let mut acc = Complex::new(0.0, 0.0);
        for x in 0..n_grid {
            for xp in 0..n_grid {
                acc += from_grid[(r * n + lower) * n_grid + x]
                    * to_grid[(b * n_grid + x) * n + lower]
                    * kc[(d * n_grid + x) * n_grid + xp]
                    * from_grid[(b * n + upper) * n_grid + xp]
                    * to_grid[(r * n_grid + xp) * n + upper];
            }
        }
        acc * factor
    }

    #[test]
    fn entries_match_the_literal_bilinear_form() {
        let (dims, to_grid, from_grid, keep, kc) = grid(4, 5, 3, 0.1);
        let pairs = [
            (2usize, 1usize, 0usize),
            (0, 2, 3),
            (1, 0, 1),
            (2, 2, 2),
            (0, 1, 3),
            (1, 2, 0),
        ];
        let (col_lower, col_upper, col_block, col_start, member_block) = request(4, &pairs);
        let n_entries = member_block.len();
        for threads in [1usize, 3] {
            let mut out = vec![Complex::new(0.0, 0.0); n_entries];
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.7,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &col_start,
                &member_block,
                &mut out,
                threads,
            )
            .expect("valid inputs");
            for (c, &(lower, upper, b)) in pairs.iter().enumerate() {
                for (i, &r) in member_block[col_start[c]..col_start[c + 1]]
                    .iter()
                    .enumerate()
                {
                    let expected = reference_entry(
                        &to_grid, &from_grid, &keep, &kc, 1.7, dims, b, r, lower, upper,
                    );
                    let got = out[col_start[c] + i];
                    let scale = expected.re.abs().max(expected.im.abs()).max(1e-300);
                    assert!(
                        (got.re - expected.re).abs() / scale < 1e-12
                            && (got.im - expected.im).abs() / scale < 1e-12,
                        "column {c} member {r}: got {got:?}, expected {expected:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn masked_entries_are_exactly_zero() {
        let (dims, to_grid, from_grid, mut keep, kc) = grid(3, 4, 3, 0.7);
        for v in keep.iter_mut() {
            *v = false;
        }
        let (col_lower, col_upper, col_block, col_start, member_block) =
            request(3, &[(1usize, 2usize, 1usize)]);
        let mut out = vec![Complex::new(9.0, 9.0); member_block.len()];
        coherence_transfer(
            &to_grid,
            &from_grid,
            &keep,
            &kc,
            2.0,
            dims,
            &col_lower,
            &col_upper,
            &col_block,
            &col_start,
            &member_block,
            &mut out,
            1,
        )
        .expect("valid inputs");
        assert!(out.iter().all(|v| *v == Complex::new(0.0, 0.0)));
    }

    #[test]
    fn invalid_inputs_are_errors_not_panics() {
        let (dims, to_grid, from_grid, keep, kc) = grid(2, 3, 2, 0.3);
        let (col_lower, col_upper, col_block, col_start, member_block) =
            request(2, &[(0usize, 1usize, 0usize)]);
        let mut out = vec![Complex::new(0.0, 0.0); member_block.len()];
        // Wrong buffer lengths.
        assert!(matches!(
            coherence_transfer(
                &to_grid[..3],
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &col_start,
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::ToGridLength)
        ));
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep[..2],
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &col_start,
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::KeepLength)
        ));
        // Per-column arrays of different lengths.
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &col_start[..1],
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::ColumnLengths)
        ));
        // col_start not starting at 0.
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &[1usize, 2],
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::ColumnStartsInvalid)
        ));
        // out shorter than the member entries.
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &col_start,
                &member_block,
                &mut [],
                1,
            ),
            Err(QuantumError::OutLength)
        ));
        // Out-of-range indices.
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &[2usize],
                &col_upper,
                &col_block,
                &col_start,
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::StateIndexRange)
        ));
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &[7usize],
                &col_start,
                &member_block,
                &mut out,
                1,
            ),
            Err(QuantumError::BlockIndexRange)
        ));
        assert!(matches!(
            coherence_transfer(
                &to_grid,
                &from_grid,
                &keep,
                &kc,
                1.0,
                dims,
                &col_lower,
                &col_upper,
                &col_block,
                &[0usize, 1],
                &[2usize],
                &mut out[..1],
                1,
            ),
            Err(QuantumError::BlockIndexRange)
        ));
    }

    #[test]
    fn empty_request_is_ok() {
        let (dims, to_grid, from_grid, keep, kc) = grid(2, 3, 2, 0.9);
        let mut out: Vec<Complex<f64>> = Vec::new();
        coherence_transfer(
            &to_grid,
            &from_grid,
            &keep,
            &kc,
            1.0,
            dims,
            &[],
            &[],
            &[],
            &[0],
            &[],
            &mut out,
            2,
        )
        .expect("an empty request is valid");
        assert!(out.is_empty());
    }
}
