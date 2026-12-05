//! Fused CPU line reductions without temporaries
//! (`montecarlo/spectrum/cxr/_cpu_reduce.py`).
//!
//! `sincsq_reduce` evaluates each `(line, energy)` `sinc^2` profile once and
//! accumulates the three target spectra; `grouped_formation_reduce` evaluates
//! the flight-grouped incoherent intensity
//! `sum_f sum_pol |sum_{j in f} c_pol,j F_j(E) exp(i phi_j(E))|^2` one
//! `(row, energy)` element at a time, for a single slab (`K = 1`) or a
//! K-layer stack.
//!
//! Validation: line-hkl-batch
//! Validation: coherent-formation-absorption
//! Validation: xray-layered-escape-phase

use crate::SpectrumError;
use crate::parallel::{for_each_mut, for_each3_mut};

/// `_PI` = np.pi = 3.141592653589793, pinned by its exact bit pattern.
pub const PI: f64 = f64::from_bits(0x4009_21FB_5444_2D18);

/// One `complex128` element of `coefs` (`numpy.complex128` without an external
/// dependency); the binding maps `numpy::Complex64` onto it.
#[derive(Clone, Copy, Debug)]
pub struct C64 {
    /// Real part (`c.real`).
    pub re: f64,
    /// Imaginary part (`c.imag`).
    pub im: f64,
}

/// `_sincsq_reduce`: `out[t, e] += sum_j weights[t, j] * sinc^2(x)` with
/// `x = a_width[j] * (E_grid[e] - E_r[j]) / pi` (an exact zero becomes 1e-20).
///
/// Numba twin: `cxr/_cpu_reduce.py::_sincsq_reduce`
/// (`@njit(parallel=True, cache=True)`). The `prange` over energies runs
/// through `parallel::for_each3_mut` — a cached rayon pool when `threads > 1`,
/// a plain iterator on the calling thread when `threads <= 1`: each iteration
/// writes only its own column `out[:, e]` — the three target rows are split
/// off with `split_at_mut` and zipped — and keeps `s0`/`s1`/`s2` per-iteration
/// locals, so no value is reduced across iterations and the result is
/// bit-identical for any thread count.
///
/// `weights` is the row-major `(3, n_lines)` array, `out` the row-major
/// `(3, n_E)` array updated in place.
///
/// Validation: line-hkl-batch
pub fn sincsq_reduce(
    e_r: &[f64],
    a_width: &[f64],
    weights: &[f64],
    e_grid: &[f64],
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumError> {
    let n_l = e_r.len();
    if a_width.len() != n_l {
        return Err(SpectrumError::LineArrayLengths);
    }
    if weights.len() != 3 * n_l {
        return Err(SpectrumError::WeightsShape);
    }
    let n_e = e_grid.len();
    if out.len() != 3 * n_e {
        return Err(SpectrumError::OutLength);
    }
    // The three target rows of the row-major `(3, n_E)` output, split so each
    // energy iteration owns its own `out[:, e]` column.
    let (row0, rest) = out.split_at_mut(n_e);
    let (row1, row2) = rest.split_at_mut(n_e);
    for_each3_mut(threads, row0, row1, row2, |e, o0, o1, o2| {
        let big_e = e_grid[e];
        let (mut s0, mut s1, mut s2) = (0.0, 0.0, 0.0);
        for j in 0..n_l {
            let mut x = a_width[j] * (big_e - e_r[j]) / PI;
            if x == 0.0 {
                x = 1.0e-20;
            }
            let y = PI * x;
            let s = y.sin() / y;
            let v = s * s;
            s0 += weights[j] * v;
            s1 += weights[n_l + j] * v;
            s2 += weights[2 * n_l + j] * v;
        }
        *o0 += s0;
        *o1 += s1;
        *o2 += s2;
    });
    Ok(())
}

/// `_grouped_formation_reduce`: per-energy flight-grouped intensity
/// `out[e] += sum_f sum_pol |field|^2`, updated in place.
///
/// Numba twin: `cxr/_cpu_reduce.py::_grouped_formation_reduce`
/// (`@njit(parallel=True, cache=True)`). The `prange` over energies runs
/// through `parallel::for_each_mut` — a cached rayon pool when `threads > 1`,
/// a plain iterator on the calling thread when `threads <= 1`: each iteration
/// writes only its own `out[e]` and keeps `total` and the field sums
/// per-iteration locals, so no value is reduced across iterations and the
/// result is bit-identical for any thread count.
///
/// Row arrays (`e_vac`, `a_vac`, `apb`, `bma`, `q`, `d`, `g_phase`) hold
/// `n_rows` entries; `half_dl` and `l_esc` are the row-major `(n_rows, K)`
/// per-layer arrays; `coefs` the row-major `(n_pol, n_rows)` polarization
/// coefficients; `starts` the `n_flights + 1` group offsets; `e_grid`,
/// `omega_grid` hold `n_E` entries; `delta_omega_grid` is the row-major
/// `(K, n_E)` per-layer grid; `out` holds `n_E` entries.
///
/// Validation: coherent-formation-absorption, xray-layered-escape-phase
#[allow(clippy::too_many_arguments)]
pub fn grouped_formation_reduce(
    e_vac: &[f64],
    a_vac: &[f64],
    half_dl: &[f64],
    apb: &[f64],
    bma: &[f64],
    q: &[f64],
    d: &[f64],
    g_phase: &[f64],
    l_esc: &[f64],
    coefs: &[C64],
    starts: &[i64],
    e_grid: &[f64],
    omega_grid: &[f64],
    delta_omega_grid: &[f64],
    series_w2: f64,
    out: &mut [f64],
    threads: usize,
) -> Result<(), SpectrumError> {
    let n_rows = e_vac.len();
    for arr in [a_vac, apb, bma, q, d, g_phase] {
        if arr.len() != n_rows {
            return Err(SpectrumError::RowArrayLengths);
        }
    }
    let n_e = e_grid.len();
    if omega_grid.len() != n_e || out.len() != n_e {
        return Err(SpectrumError::GridLengths);
    }
    if starts.is_empty() {
        return Err(SpectrumError::StartsInvalid);
    }
    for &s in starts {
        if s < 0 || s as usize > n_rows {
            return Err(SpectrumError::StartsInvalid);
        }
    }
    for pair in starts.windows(2) {
        if pair[0] > pair[1] {
            return Err(SpectrumError::StartsInvalid);
        }
    }
    if n_e == 0 {
        // The energy loop never runs; the binding has already checked shapes.
        return Ok(());
    }
    let n_layers = delta_omega_grid
        .len()
        .checked_div(n_e)
        .filter(|&n| n * n_e == delta_omega_grid.len())
        .ok_or(SpectrumError::LayerArrays)?;
    if half_dl.len() != n_rows * n_layers || l_esc.len() != n_rows * n_layers {
        return Err(SpectrumError::LayerArrays);
    }
    let n_pol = coefs
        .len()
        .checked_div(n_rows.max(1))
        .filter(|&n| n * n_rows == coefs.len())
        .ok_or(SpectrumError::CoefsShape)?;
    let n_flights = starts.len() - 1;
    for_each_mut(threads, out, |e, out_e| {
        let big_e = e_grid[e];
        let om = omega_grid[e];
        // K = 1: the row scalars multiply this grid value; K > 1: the per-row
        // sums below already carry delta_l omega, times 1.0.
        let dom = if n_layers == 1 {
            delta_omega_grid[e]
        } else {
            1.0
        };
        let mut total = 0.0;
        for f in 0..n_flights {
            let (mut s_re, mut s_im, mut p_re, mut p_im) = (0.0, 0.0, 0.0, 0.0);
            for j in starts[f] as usize..starts[f + 1] as usize {
                let (h_j, l_j) = if n_layers == 1 {
                    (half_dl[j], l_esc[j])
                } else {
                    let (mut h, mut l) = (0.0, 0.0);
                    for k in 0..n_layers {
                        h += half_dl[j * n_layers + k] * delta_omega_grid[k * n_e + e];
                        l += l_esc[j * n_layers + k] * delta_omega_grid[k * n_e + e];
                    }
                    (h, l)
                };
                let v = a_vac[j] * (big_e - e_vac[j]) - h_j * dom;
                let qj = q[j];
                let w2 = qj * qj + v * v;
                let (f_re, f_im) = if w2 < series_w2 {
                    let h = 0.5 * apb[j];
                    (h * (1.0 - qj * qj / 3.0 - v * v / 6.0), -h * qj * v / 3.0)
                } else {
                    let sv = v.sin();
                    let cv = v.cos();
                    let inv = 1.0 / (2.0 * w2);
                    (
                        (v * apb[j] * sv - qj * bma[j] * cv) * inv,
                        -(v * bma[j] * cv + qj * apb[j] * sv) * inv,
                    )
                };
                let arg = d[j] * om - g_phase[j] - l_j * dom;
                let ca = arg.cos();
                let sa = arg.sin();
                let x_re = f_re * ca - f_im * sa;
                let x_im = f_re * sa + f_im * ca;
                let c = coefs[j];
                s_re += c.re * x_re - c.im * x_im;
                s_im += c.re * x_im + c.im * x_re;
                if n_pol > 1 {
                    let c = coefs[n_rows + j];
                    p_re += c.re * x_re - c.im * x_im;
                    p_im += c.re * x_im + c.im * x_re;
                }
            }
            total += s_re * s_re + s_im * s_im + p_re * p_re + p_im * p_im;
        }
        *out_e += total;
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pi_holds_the_numpy_bits() {
        assert_eq!(PI.to_bits(), 0x4009_21FB_5444_2D18);
    }

    #[test]
    fn sincsq_reduce_hits_the_zero_guard_and_accumulates() {
        let e_r = [1.0, 2.0];
        let a_width = [0.5, 0.25];
        let weights = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // (3, 2) row-major
        let e_grid = [1.0, 3.0]; // first grid point hits e_r[0] exactly
        let mut out = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        sincsq_reduce(&e_r, &a_width, &weights, &e_grid, &mut out, 1).unwrap();
        // Row 0: x == 0 -> 1e-20 guard, sinc^2 ~ 1; second line x = 0.25/pi.
        let x1 = 0.25_f64 * (3.0 - 2.0) / PI;
        let s1 = (PI * x1).sin() / (PI * x1);
        let expect00 = 10.0 + 1.0 * 1.0 + 2.0 * s1 * s1;
        assert_eq!(out[0], expect00);
        // Any thread count gives bit-identical results (disjoint columns).
        let mut par = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        sincsq_reduce(&e_r, &a_width, &weights, &e_grid, &mut par, 7).unwrap();
        assert_eq!(out, par);
        assert_eq!(
            sincsq_reduce(&e_r, &a_width, &weights[..4], &e_grid, &mut out, 1)
                .unwrap_err()
                .message(),
            SpectrumError::WeightsShape.message()
        );
    }

    #[test]
    fn grouped_formation_reduce_single_slab_and_layers() {
        let e_vac = [1.0, 2.0, 3.0];
        let a_vac = [0.1, 0.2, 0.3];
        let apb = [1.0, 1.1, 1.2];
        let bma = [0.5, 0.6, 0.7];
        let q = [1.0e-4, 0.5, 0.6];
        let d = [10.0, 20.0, 30.0];
        let g_phase = [0.1, 0.2, 0.3];
        let coefs = [
            C64 { re: 1.0, im: 0.0 },
            C64 { re: 0.0, im: 1.0 },
            C64 { re: 0.5, im: -0.5 },
        ];
        let starts = [0, 2, 3];
        let e_grid = [1.0, 4.0];
        let omega_grid = [2.0, 8.0];
        // K = 1
        let half_dl = [0.0, 0.1, 0.2];
        let l_esc = [0.0, 0.3, 0.4];
        let dom_grid = [0.01, 0.02];
        let mut out = [1.0, 2.0];
        grouped_formation_reduce(
            &e_vac,
            &a_vac,
            &half_dl,
            &apb,
            &bma,
            &q,
            &d,
            &g_phase,
            &l_esc,
            &coefs,
            &starts,
            &e_grid,
            &omega_grid,
            &dom_grid,
            1.0e-6,
            &mut out,
            1,
        )
        .unwrap();
        assert!(out[0] > 1.0 && out[1] > 2.0);
        // Any thread count gives bit-identical results (disjoint `out[e]`).
        let mut par = [1.0, 2.0];
        grouped_formation_reduce(
            &e_vac,
            &a_vac,
            &half_dl,
            &apb,
            &bma,
            &q,
            &d,
            &g_phase,
            &l_esc,
            &coefs,
            &starts,
            &e_grid,
            &omega_grid,
            &dom_grid,
            1.0e-6,
            &mut par,
            7,
        )
        .unwrap();
        assert_eq!(out, par);
        // K = 2 layers
        let half_dl2 = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]; // (3, 2)
        let l_esc2 = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7];
        let dom2 = [0.01, 0.02, 0.03, 0.04]; // (2, 2)
        let mut out2 = [1.0, 2.0];
        grouped_formation_reduce(
            &e_vac,
            &a_vac,
            &half_dl2,
            &apb,
            &bma,
            &q,
            &d,
            &g_phase,
            &l_esc2,
            &coefs,
            &starts,
            &e_grid,
            &omega_grid,
            &dom2,
            1.0e-6,
            &mut out2,
            3,
        )
        .unwrap();
        assert!(out2[0] != out[0] || out2[1] != out[1]);
        // Bad starts are rejected, not panicked on.
        assert_eq!(
            grouped_formation_reduce(
                &e_vac,
                &a_vac,
                &half_dl,
                &apb,
                &bma,
                &q,
                &d,
                &g_phase,
                &l_esc,
                &coefs,
                &[0, 4],
                &e_grid,
                &omega_grid,
                &dom_grid,
                1.0e-6,
                &mut out,
                1,
            )
            .unwrap_err()
            .message(),
            SpectrumError::StartsInvalid.message()
        );
        assert_eq!(
            grouped_formation_reduce(
                &e_vac,
                &a_vac,
                &half_dl,
                &apb,
                &bma,
                &q,
                &d,
                &g_phase,
                &l_esc,
                &coefs,
                &[0, 2, 1],
                &e_grid,
                &omega_grid,
                &dom_grid,
                1.0e-6,
                &mut out,
                1,
            )
            .unwrap_err()
            .message(),
            SpectrumError::StartsInvalid.message()
        );
    }
}
