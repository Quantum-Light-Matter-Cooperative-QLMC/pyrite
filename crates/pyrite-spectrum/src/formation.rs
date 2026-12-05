//! The coherent formation factor's real and imaginary parts
//! (`montecarlo/spectrum/cxr/_formation.py::formation_factor`).
//!
//! `F = exp(-tau_c/2) sinh(w)/w` with `w = i v - q`, from the piece
//! coefficients `apb = a + b`, `bma = b - a` and `q`. Below
//! `w^2 = q^2 + v^2 < series_w2` the reference takes its series, otherwise
//! the closed form with `sin(v)` and `cos(v)`. NumPy evaluates both branches
//! of each `where` and keeps one; both are plain arithmetic, so evaluating
//! only the kept one gives the same value. Every expression keeps the
//! reference's grouping: `1.0 - q*q/3.0 - v*v/6.0` is `(1.0 - (q*q)/3.0) -
//! (v*v)/6.0`, `-half * q * v / 3.0` is `(((-half) * q) * v) / 3.0`, and
//! `-(..) / safe` negates before dividing. `sin` and `cos` are separate libm
//! calls (`pyrite_reference::libm_sin`/`libm_cos`), which NumPy's float64
//! `sin`/`cos` match bit for bit on this build (checked on 600,006 values,
//! contiguous and strided); a merged `sincos` would not. The complex
//! assembly `re + 1j * im` stays NumPy's. Every iteration writes only its own
//! output pair, so the result is bit-identical for any thread count.
//!
//! Validation: coherent-formation-absorption

use crate::parallel::run_parallel;
use crate::recoil::{BcastArg, BcastGrid, SpectrumHostError, check_args};
use pyrite_reference::{libm_cos, libm_sin};
use rayon::prelude::*;

/// The argument count of [`formation_factor`].
pub const FORMATION_ARGS: usize = 4;

/// One element's `(re, im)`: `v`, `apb`, `bma`, `q` as the reference names
/// them, `series_w2` its series switch.
#[inline]
fn formation_elem(v: f64, apb: f64, bma: f64, q: f64, series_w2: f64) -> (f64, f64) {
    let w2 = q * q + v * v;
    let half = 0.5 * apb;
    if w2 < series_w2 {
        (
            half * (1.0 - q * q / 3.0 - v * v / 6.0),
            -half * q * v / 3.0,
        )
    } else {
        let safe = 2.0 * w2;
        // Separate libm calls, as NumPy's ufuncs make them (no merged sincos).
        let sv = libm_sin(v);
        let cv = libm_cos(v);
        (
            (v * apb * sv - q * bma * cv) / safe,
            -(v * bma * cv + q * apb * sv) / safe,
        )
    }
}

/// `_formation.py::formation_factor` before its complex assembly: the real
/// and imaginary parts `(re, im)` on the broadcast grid.
///
/// `args` holds `v, apb, bma, q`, each broadcast over `grid` with NumPy's
/// rules; `series_w2` is `FORMATION_SERIES_W2`. NumPy twin:
/// `formation_factor` up to `re + 1j * im`, which the caller forms.
///
/// Validation: coherent-formation-absorption
pub fn formation_factor(
    args: &[BcastArg<'_>],
    grid: &BcastGrid,
    series_w2: f64,
    threads: usize,
) -> Result<(Vec<f64>, Vec<f64>), SpectrumHostError> {
    check_args(args, grid, FORMATION_ARGS)?;
    let n = grid.len();
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let outputs = (re.par_iter_mut(), im.par_iter_mut());
    run_parallel(threads, || {
        outputs.into_par_iter().enumerate().for_each(|(i, (r, m))| {
            let c = grid.split(i);
            let [v, apb, bma, q] = std::array::from_fn(|k| args[k].at_c(grid, &c));
            (*r, *m) = formation_elem(v, apb, bma, q, series_w2);
        });
    });
    Ok((re, im))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branches_follow_the_reference_expressions() {
        let switch = 1.0e-6;
        // Series branch: w^2 = 1e-8 < 1e-6.
        let (v, apb, q) = (1.0e-4_f64, 0.8_f64, 0.0_f64);
        let (re, im) = formation_elem(v, apb, 0.1, q, switch);
        let half = 0.5 * apb;
        assert_eq!(
            re.to_bits(),
            (half * (1.0 - q * q / 3.0 - v * v / 6.0)).to_bits()
        );
        assert_eq!(im.to_bits(), (-half * q * v / 3.0).to_bits());
        // Closed form.
        let (v, apb, bma, q) = (2.5_f64, 0.9_f64, -0.2_f64, 0.3_f64);
        let (re, im) = formation_elem(v, apb, bma, q, switch);
        let safe = 2.0 * (q * q + v * v);
        assert_eq!(
            re.to_bits(),
            ((v * apb * v.sin() - q * bma * v.cos()) / safe).to_bits()
        );
        assert_eq!(
            im.to_bits(),
            (-(v * bma * v.cos() + q * apb * v.sin()) / safe).to_bits()
        );
    }

    #[test]
    fn broadcast_rows_and_threads_agree() {
        let (nb, ne) = (5usize, 37usize);
        let grid = BcastGrid::new(vec![nb, ne]).unwrap();
        let v: Vec<f64> = (0..nb * ne).map(|i| (i as f64 - 90.0) * 0.07).collect();
        let col = |s: f64| (0..nb).map(|r| s * (r as f64 + 1.0)).collect::<Vec<f64>>();
        let (apb, bma, q) = (col(0.3), col(-0.05), col(0.01));
        let args = [
            BcastArg::new(&[nb, ne], &[nb, ne], &v[..]).unwrap(),
            BcastArg::new(&[nb, ne], &[nb, 1], &apb[..]).unwrap(),
            BcastArg::new(&[nb, ne], &[nb, 1], &bma[..]).unwrap(),
            BcastArg::new(&[nb, ne], &[nb, 1], &q[..]).unwrap(),
        ];
        let (re1, im1) = formation_factor(&args, &grid, 1.0e-6, 1).unwrap();
        let (re4, im4) = formation_factor(&args, &grid, 1.0e-6, 4).unwrap();
        for i in 0..nb * ne {
            let (r, c) = (i / ne, i % ne);
            let want = formation_elem(v[r * ne + c], apb[r], bma[r], q[r], 1.0e-6);
            assert_eq!(re1[i].to_bits(), want.0.to_bits());
            assert_eq!(im1[i].to_bits(), want.1.to_bits());
            assert_eq!(re4[i].to_bits(), re1[i].to_bits());
            assert_eq!(im4[i].to_bits(), im1[i].to_bits());
        }
    }
}
