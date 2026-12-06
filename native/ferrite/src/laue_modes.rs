//! Two-beam Laue mode grid adapted from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-spectrum/src/laue_modes.rs and crates/pyrite-py/src/spectrum_host.rs).
//! Validation: diffracted-bremsstrahlung, diffracted-characteristic-radiation

use numpy::ndarray::Array2;
use numpy::{
    Complex64, IntoPyArray, PyArray2, PyArrayDescrMethods, PyReadonlyArray1, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const TERMS: usize = 5;
const I: Complex64 = Complex64::new(0.0, 1.0);

type Grids<'py> = (
    Option<Bound<'py, PyArray2<f64>>>,
    Bound<'py, PyArray2<f64>>,
    Option<Bound<'py, PyArray2<Complex64>>>,
);

/// Evaluate complex expm1 without cancellation close to the origin.
fn expm1(z: Complex64) -> Complex64 {
    let (sin, cos) = z.im.sin_cos();
    let half_sin = (0.5 * z.im).sin();
    Complex64::new(
        z.re.exp_m1() * cos - 2.0 * half_sin * half_sin,
        z.re.exp() * sin,
    )
}

fn modeled(z: Complex64) -> bool {
    z.is_finite() && z.re < 709.0
}

/// Row-major grid from the common NumPy preparation, packed as
/// (polarization, energy, [split, lam2, lam2 - q - kaph, sqrt(b2), C]).
#[pyfunction]
pub(crate) fn spectrum_host_laue_modes<'py>(
    py: Python<'py>,
    depth: PyReadonlyArray1<'py, f64>,
    terms: PyReadonlyArray3<'py, Complex64>,
    transmitted: bool,
    cross: bool,
) -> PyResult<Option<Grids<'py>>> {
    if !depth.is_aligned()
        || depth.dtype().is_native_byteorder() == Some(false)
        || !terms.is_aligned()
        || terms.dtype().is_native_byteorder() == Some(false)
    {
        return Err(PyValueError::new_err(
            "inputs must be aligned and native-endian",
        ));
    }
    let u = contiguous("depth", &depth)?;
    let shape = terms.shape();
    let n_e = shape[1];
    if shape != [2, n_e, TERMS] {
        return Err(PyValueError::new_err(
            "terms must have shape (2, n_energy, 5)",
        ));
    }
    let terms = contiguous("terms", &terms)?;
    let (s, p) = terms.split_at(n_e * TERMS);
    if !terms.iter().all(|z| z.is_finite()) || !u.iter().all(|v| v.is_finite()) {
        return Ok(None);
    }
    let dims = (u.len(), n_e);
    let mut d2 = Array2::zeros(dims);
    let mut t2 = transmitted.then(|| Array2::zeros(dims));
    let mut x_sum = cross.then(|| Array2::zeros(dims));
    for (i, &depth) in u.iter().enumerate() {
        for (j, (s_terms, p_terms)) in s.chunks_exact(TERMS).zip(p.chunks_exact(TERMS)).enumerate()
        {
            let Some((diffracted, transmitted, interference)) =
                element(depth, [s_terms, p_terms], transmitted, cross)
            else {
                return Ok(None);
            };
            d2[(i, j)] = diffracted;
            if let Some(t2) = &mut t2 {
                t2[(i, j)] = transmitted;
            }
            if let Some(x_sum) = &mut x_sum {
                x_sum[(i, j)] = interference;
            }
        }
    }
    Ok(Some((
        t2.map(|a| a.into_pyarray(py)),
        d2.into_pyarray(py),
        x_sum.map(|a| a.into_pyarray(py)),
    )))
}

fn element(
    depth: f64,
    terms: [&[Complex64]; 2],
    transmitted: bool,
    cross: bool,
) -> Option<(f64, f64, Complex64)> {
    let (mut d2, mut t2, mut x_sum) = (0.0, 0.0, Complex64::default());
    for pol in terms {
        let &[split, lam2, mode, coupling, c] = pol else {
            unreachable!("validated term width");
        };
        let x = split * depth;
        let ix = I * x;
        let arg = I * lam2 * depth;
        if !modeled(ix) || !modeled(arg) {
            return None;
        }
        let ratio = if x.norm() > 1e-6 {
            let norm = split.norm_sqr();
            if !norm.is_normal() {
                return None;
            }
            expm1(ix) / split
        } else {
            I * depth * (1.0 + 0.5 * ix)
        };
        let phase = arg.exp();
        let diffracted = coupling.re * phase * ratio;
        d2 += 0.5 * diffracted.norm_sqr();
        if transmitted || cross {
            let t = phase * (mode * ratio + ix.exp());
            t2 += 0.5 * t.norm_sqr();
            if cross {
                x_sum += (c.re * t.conj()) * diffracted;
            }
        }
    }
    (d2.is_finite() && t2.is_finite() && x_sum.is_finite()).then_some((d2, t2, x_sum))
}
