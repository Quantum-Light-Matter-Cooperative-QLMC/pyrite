//! Concurrent batched Hermitian eigensolves and native axial orbital synthesis
//! of the axial line catalog (`montecarlo/channeling/axial_emission.py`).
//!
//! `axial_line_catalog` solves three independent Hermitian problems of one
//! size: the `k = 0` eigenproblem with eigenvectors and the two band-edge
//! values-only solves. [`eigh_batch`] runs each problem through the existing
//! sequential [`bloch::hermitian_eigh`]/[`bloch::hermitian_eigvalsh`] on its
//! own rayon task, so every result is bit-identical to the single-matrix call
//! on the same matrix, for any worker count; `threads <= 1` runs inline and
//! never touches a rayon pool (see [`parallel`]).
//!
//! [`axial_orbitals`] synthesizes the `k = 0` Bloch functions of every level
//! on a real-space grid,
//! `psi_s(x_i, y_j) = sum_b exp(i x_i kx_b) c_{b s} exp(i y_j ky_b) / sqrt(area)`,
//! cut to the Wigner–Seitz cell (`inside`), parallel over states with a fixed
//! per-state summation order, so the bits do not depend on `threads`.
//!
//! Validation: cr-axial-2d-eigenproblem, cr-axial-helicity-emission

use crate::bloch::{self, EighParams};
use crate::{Complex, QuantumError, parallel};

type C64 = Complex<f64>;

/// The eigensolve of one matrix of a batch.
#[derive(Clone, Debug)]
pub struct BatchEigen {
    /// Ascending eigenvalues, length `n`.
    pub energies: Vec<f64>,
    /// Row-major `n x n` column eigenvectors; empty when the matrix was
    /// solved values-only.
    pub vectors: Vec<C64>,
}

/// Solve `count` row-major Hermitian `n x n` matrices, given as the
/// concatenation of their `n * n` entries, concurrently: problem `i` runs the
/// sequential [`bloch::hermitian_eigh`] when `want_vectors[i]` and
/// [`bloch::hermitian_eigvalsh`] otherwise, on its own rayon task of the
/// shared pool of `threads` workers.
///
/// Each problem's result is bit-identical to the single-matrix call on the
/// same matrix, and independent of `threads`: the per-problem solve is
/// sequential (`Par::Seq`), so only which worker computes which problem
/// changes. `threads <= 1` runs inline on the calling thread.
pub fn eigh_batch(
    matrices: &[C64],
    count: usize,
    n: usize,
    want_vectors: &[bool],
    params: EighParams,
    threads: usize,
) -> Result<Vec<BatchEigen>, QuantumError> {
    let block = n
        .checked_mul(n)
        .ok_or(QuantumError::BlochInput("matrix is too large"))?;
    let len = count
        .checked_mul(block)
        .filter(|&x| x <= isize::MAX as usize / size_of::<C64>())
        .ok_or(QuantumError::BlochInput("the batch is too large"))?;
    if matrices.len() != len {
        return Err(QuantumError::BlochInput(
            "matrices must hold count * n * n entries",
        ));
    }
    if want_vectors.len() != count {
        return Err(QuantumError::BlochInput(
            "want_vectors must hold one flag per matrix",
        ));
    }
    let mut results: Vec<Result<BatchEigen, QuantumError>> = (0..count)
        .map(|_| {
            Ok(BatchEigen {
                energies: Vec::new(),
                vectors: Vec::new(),
            })
        })
        .collect();
    parallel::for_each_mut(threads.min(count), &mut results, |i, slot| {
        let h = &matrices[i * block..(i + 1) * block];
        *slot = if want_vectors[i] {
            bloch::hermitian_eigh(h, n, params)
                .map(|(energies, vectors)| BatchEigen { energies, vectors })
        } else {
            bloch::hermitian_eigvalsh(h, n, params).map(|energies| BatchEigen {
                energies,
                vectors: Vec::new(),
            })
        };
    });
    results.into_iter().collect()
}

/// Validate the shared inputs of [`axial_orbitals`] and return the basis size.
#[allow(clippy::too_many_arguments)]
fn checked_orbital_inputs(
    x: &[f64],
    y: &[f64],
    inside: &[bool],
    kx: &[f64],
    ky: &[f64],
    coefficients: &[C64],
    offsets: &[usize],
    area: f64,
) -> Result<(usize, usize), QuantumError> {
    let nx = x.len();
    let ny = y.len();
    let plane = nx
        .checked_mul(ny)
        .ok_or(QuantumError::BlochInput("the grid is too large"))?;
    if inside.len() != plane {
        return Err(QuantumError::BlochInput("inside must hold nx * ny entries"));
    }
    if !x.iter().chain(y.iter()).all(|v| v.is_finite()) {
        return Err(QuantumError::BlochInput("x and y must be finite"));
    }
    let n_basis = kx.len();
    if ky.len() != n_basis {
        return Err(QuantumError::BlochInput("kx and ky must agree in length"));
    }
    if !kx.iter().chain(ky.iter()).all(|v| v.is_finite()) {
        return Err(QuantumError::BlochInput("kx and ky must be finite"));
    }
    if n_basis == 0 || !coefficients.len().is_multiple_of(n_basis) {
        return Err(QuantumError::BlochInput(
            "coefficients must hold n_basis * n_states entries",
        ));
    }
    let n_states = coefficients.len() / n_basis;
    let last = offsets.last().copied().unwrap_or(0);
    if offsets.is_empty() || offsets[0] != 0 || last > n_states {
        return Err(QuantumError::BlochInput(
            "offsets must start at 0 and end at or before the state count",
        ));
    }
    if !offsets.windows(2).all(|w| w[0] <= w[1]) {
        return Err(QuantumError::BlochInput("offsets must be non-decreasing"));
    }
    if !area.is_finite() || area <= 0.0 {
        return Err(QuantumError::BlochInput("area must be finite and positive"));
    }
    Ok((n_basis, n_states))
}

/// Synthesize the orbitals of every level on the `(nx, ny)` grid, parallel
/// over states.
///
/// `coefficients` is the row-major `(n_basis, n_states)` eigenvector matrix,
/// `offsets` the `levels + 1` level boundaries into the state axis (ending
/// at or before the last state, which is then unused), and `inside` the
/// row-major `(nx, ny)` Wigner–Seitz mask. State `s` of a level
/// is
/// `psi_s(x_i, y_j) = sum_b exp(i x_i kx_b) c_{b s} exp(i y_j ky_b) / sqrt(area)`
/// inside the cell and zero outside, exactly as
/// `AxialStates.wavefunction` computes it. The result holds one row-major
/// `(n_states, nx, ny)` block per level, in level order.
///
/// Each state's block is computed by one task with a fixed summation order
/// over the basis, so the bits are identical to the sequential execution for
/// any `threads`; `threads <= 1` runs inline on the calling thread.
#[allow(clippy::too_many_arguments)]
pub fn axial_orbitals(
    x: &[f64],
    y: &[f64],
    inside: &[bool],
    kx: &[f64],
    ky: &[f64],
    coefficients: &[C64],
    offsets: &[usize],
    area: f64,
    threads: usize,
) -> Result<Vec<Vec<C64>>, QuantumError> {
    let (n_basis, n_states) =
        checked_orbital_inputs(x, y, inside, kx, ky, coefficients, offsets, area)?;
    let nx = x.len();
    let ny = y.len();
    let plane = nx
        .checked_mul(ny)
        .ok_or(QuantumError::BlochInput("the grid is too large"))?;
    let total = offsets
        .last()
        .copied()
        .unwrap_or(0)
        .checked_mul(plane)
        .filter(|&v| v <= isize::MAX as usize / size_of::<C64>())
        .ok_or(QuantumError::BlochInput("the orbitals are too large"))?;
    // The plane-wave factors are shared read-only inputs of every state.
    let ex: Vec<Vec<C64>> = x
        .iter()
        .map(|&xi| {
            kx.iter()
                .map(|&kxb| C64::new(0.0, xi * kxb).exp())
                .collect()
        })
        .collect();
    let ey: Vec<Vec<C64>> = y
        .iter()
        .map(|&yj| {
            ky.iter()
                .map(|&kyb| C64::new(0.0, yj * kyb).exp())
                .collect()
        })
        .collect();
    let inv_sqrt_area = 1.0 / area.sqrt();
    let mut out = vec![C64::new(0.0, 0.0); total];
    parallel::for_each_chunks_mut(threads, &mut out, plane, |s, slab| {
        for i in 0..nx {
            for j in 0..ny {
                if !inside[i * ny + j] {
                    continue;
                }
                let mut acc = C64::new(0.0, 0.0);
                for b in 0..n_basis {
                    acc += ex[i][b] * coefficients[b * n_states + s] * ey[j][b];
                }
                slab[i * ny + j] = acc * inv_sqrt_area;
            }
        }
    });
    Ok(offsets
        .windows(2)
        .map(|w| out[w[0] * plane..w[1] * plane].to_vec())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_hermitian(n: usize, seed: u64) -> Vec<C64> {
        // A simple deterministic Hermitian matrix: no external RNG needed.
        let mut h = vec![C64::new(0.0, 0.0); n * n];
        for i in 0..n {
            for j in 0..n {
                let phase = ((i as u64 * 31 + j as u64 * 7 + seed) % 97) as f64 / 97.0;
                let value = C64::new(phase.cos(), phase.sin()) / (1.0 + (i + j) as f64);
                h[i * n + j] = value;
                h[j * n + i] = value.conj();
            }
            h[i * n + i].im = 0.0;
        }
        h
    }

    #[test]
    fn batch_is_bit_identical_to_single_calls() {
        let n = 24;
        let matrices: Vec<C64> = (0..4)
            .flat_map(|seed| random_hermitian(n, seed + 1))
            .collect();
        let flags = [true, false, true, false];
        let batched = eigh_batch(&matrices, 4, n, &flags, bloch::BLOCH_EIGH, 3).unwrap();
        for (i, result) in batched.iter().enumerate() {
            let h = &matrices[i * n * n..(i + 1) * n * n];
            if flags[i] {
                let single = bloch::hermitian_eigh(h, n, bloch::BLOCH_EIGH).unwrap();
                assert_eq!(result.energies, single.0);
                assert_eq!(result.vectors, single.1);
            } else {
                let single = bloch::hermitian_eigvalsh(h, n, bloch::BLOCH_EIGH).unwrap();
                assert_eq!(result.energies, single);
                assert!(result.vectors.is_empty());
            }
        }
    }

    #[test]
    fn batch_bits_do_not_depend_on_threads() {
        let n = 17;
        let matrices: Vec<C64> = (0..5)
            .flat_map(|seed| random_hermitian(n, seed + 11))
            .collect();
        let flags = [false, true, false, true, true];
        let reference = eigh_batch(&matrices, 5, n, &flags, bloch::BLOCH_EIGH, 1).unwrap();
        for threads in [2, 3, 8] {
            let got = eigh_batch(&matrices, 5, n, &flags, bloch::BLOCH_EIGH, threads).unwrap();
            assert_eq!(got.len(), reference.len());
            for (a, b) in got.iter().zip(&reference) {
                assert_eq!(a.energies, b.energies);
                assert_eq!(a.vectors, b.vectors);
            }
        }
    }

    #[test]
    fn batch_rejects_bad_shapes() {
        let h = random_hermitian(3, 1);
        assert!(eigh_batch(&h, 2, 3, &[true], bloch::BLOCH_EIGH, 1).is_err());
        assert!(eigh_batch(&h, 1, 3, &[true, false], bloch::BLOCH_EIGH, 1).is_err());
        assert!(eigh_batch(&h[..8], 1, 3, &[true], bloch::BLOCH_EIGH, 1).is_err());
    }

    #[test]
    fn orbitals_match_the_direct_sum_and_ignore_threads() {
        let nx = 5;
        let ny = 4;
        let n_basis = 7;
        let n_states = 3;
        let x: Vec<f64> = (0..nx).map(|i| 0.3 * i as f64).collect();
        let y: Vec<f64> = (0..ny).map(|j| -0.2 * j as f64).collect();
        let inside: Vec<bool> = (0..nx * ny).map(|k| k % 3 != 0).collect();
        let kx: Vec<f64> = (0..n_basis).map(|b| 0.7 * b as f64 - 1.0).collect();
        let ky: Vec<f64> = (0..n_basis).map(|b| 0.4 * b as f64 - 0.5).collect();
        let coefficients: Vec<C64> = (0..n_basis * n_states)
            .map(|k| C64::new(0.01 * k as f64, -0.02 * k as f64))
            .collect();
        let offsets = [0usize, 2, 3];
        let area = 6.25;
        let reference =
            axial_orbitals(&x, &y, &inside, &kx, &ky, &coefficients, &offsets, area, 1).unwrap();
        assert_eq!(reference.len(), 2);
        assert_eq!(reference[0].len(), 2 * nx * ny);
        assert_eq!(reference[1].len(), nx * ny);
        for threads in [2, 5] {
            let got = axial_orbitals(
                &x,
                &y,
                &inside,
                &kx,
                &ky,
                &coefficients,
                &offsets,
                area,
                threads,
            )
            .unwrap();
            assert_eq!(got, reference);
        }
        // Spot-check one entry against the direct sum, and the mask.
        let s = 1usize; // second state of the first level
        let (i, j) = (2usize, 3usize);
        let mut acc = C64::new(0.0, 0.0);
        for b in 0..n_basis {
            acc += C64::new(0.0, x[i] * kx[b]).exp()
                * coefficients[b * n_states + s]
                * C64::new(0.0, y[j] * ky[b]).exp();
        }
        acc /= area.sqrt();
        assert_eq!(reference[0][s * nx * ny + i * ny + j], acc);
        if !inside[i * ny + j] {
            panic!("chosen entry must be inside");
        }
        let (oi, oj) = (0usize, 0usize); // k = 0 is outside (0 % 3 == 0)
        assert_eq!(reference[0][s * nx * ny + oi * ny + oj], C64::new(0.0, 0.0));
    }

    #[test]
    fn orbitals_reject_bad_inputs() {
        let x = vec![0.0, 1.0];
        let y = vec![0.0, 1.0];
        let inside = vec![true; 4];
        let kx = vec![0.1, 0.2];
        let ky = vec![0.1, 0.2];
        let coefficients = vec![C64::new(1.0, 0.0); 4]; // 2 basis x 2 states
        let offsets = [0usize, 2];
        assert!(
            axial_orbitals(
                &x,
                &y,
                &inside[..3],
                &kx,
                &ky,
                &coefficients,
                &offsets,
                1.0,
                1
            )
            .is_err()
        );
        assert!(
            axial_orbitals(
                &x,
                &y,
                &inside,
                &kx,
                &ky[..1],
                &coefficients,
                &offsets,
                1.0,
                1
            )
            .is_err()
        );
        assert!(axial_orbitals(&x, &y, &inside, &kx, &ky, &coefficients, &[0, 3], 1.0, 1).is_err());
        assert!(axial_orbitals(&x, &y, &inside, &kx, &ky, &coefficients, &[1, 2], 1.0, 1).is_err());
        assert!(
            axial_orbitals(&x, &y, &inside, &kx, &ky, &coefficients, &offsets, 0.0, 1).is_err()
        );
        assert!(
            axial_orbitals(
                &[0.0, f64::NAN],
                &y,
                &inside,
                &kx,
                &ky,
                &coefficients,
                &offsets,
                1.0,
                1
            )
            .is_err()
        );
    }
}
