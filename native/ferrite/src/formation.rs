//! Coherent formation factor, from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (`crates/pyrite-spectrum/src/formation.rs` and `crates/pyrite-py/src/spectrum_host.rs`).
//!
//! The dimensionless field is `exp(-tau_c/2) sinh(w)/w`, with `w = i v - q`.
//! The endpoint coefficients keep the closed form bounded for opaque pieces.
//! Validation: coherent-formation-absorption

use numpy::ndarray::{ArrayD, ArrayViewD, Zip};
use numpy::{
    IntoPyArray, PyArrayDescrMethods, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

// Separate calls prevent LLVM from fusing them into a platform sincos with
// different rounding from the separate NumPy ufuncs.
#[inline(never)]
fn sin(v: f64) -> f64 {
    v.sin()
}

#[inline(never)]
fn cos(v: f64) -> f64 {
    v.cos()
}

#[inline]
fn formation_parts(v: f64, apb: f64, bma: f64, q: f64, series_w2: f64) -> (f64, f64) {
    let w2 = q * q + v * v;
    if w2 < series_w2 {
        let half = 0.5 * apb;
        (
            half * (1.0 - q * q / 3.0 - v * v / 6.0),
            -half * q * v / 3.0,
        )
    } else {
        let safe = 2.0 * w2;
        let sv = sin(v);
        let cv = cos(v);
        (
            (v * apb * sv - q * bma * cv) / safe,
            -(v * bma * cv + q * apb * sv) / safe,
        )
    }
}

fn broadcast_shape(args: &[ArrayViewD<'_, f64>]) -> PyResult<Vec<usize>> {
    let rank = args.iter().map(|arg| arg.ndim()).max().unwrap_or(0);
    let mut shape = vec![1; rank];
    for arg in args {
        for (out, &extent) in shape.iter_mut().rev().zip(arg.shape().iter().rev()) {
            if *out == 1 {
                *out = extent;
            } else if extent != 1 && extent != *out {
                return Err(PyValueError::new_err(
                    "formation inputs cannot broadcast together",
                ));
            }
        }
    }
    Ok(shape)
}

type FormationArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Return separate real and imaginary parts on the broadcast grid.
///
/// Inputs are aligned native-endian float64 arrays, including 0-D scalars.
/// The serial pass holds the GIL and borrows strided inputs. NumPy takes
/// ownership of the two output buffers and assembles the complex result.
#[pyfunction]
pub(crate) fn spectrum_host_formation_factor<'py>(
    py: Python<'py>,
    v: PyReadonlyArrayDyn<'py, f64>,
    apb: PyReadonlyArrayDyn<'py, f64>,
    bma: PyReadonlyArrayDyn<'py, f64>,
    q: PyReadonlyArrayDyn<'py, f64>,
    series_w2: f64,
) -> PyResult<FormationArrays<'py>> {
    let inputs = [&v, &apb, &bma, &q];
    for (name, input) in ["v", "apb", "bma", "q"].into_iter().zip(inputs) {
        if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
            return Err(PyValueError::new_err(format!(
                "{name} must be aligned and native-endian"
            )));
        }
    }
    let args = inputs.map(PyReadonlyArrayDyn::as_array);
    let shape = broadcast_shape(&args)?;
    let bytes = shape
        .iter()
        .filter(|&&extent| extent != 0)
        .try_fold(size_of::<f64>(), |bytes, &extent| bytes.checked_mul(extent));
    if bytes.is_none_or(|bytes| bytes > isize::MAX as usize) {
        return Err(PyValueError::new_err(
            "formation broadcast grid is too large",
        ));
    }
    let [v, apb, bma, q] = args.each_ref().map(|arg| {
        arg.broadcast(shape.as_slice())
            .expect("broadcast shape was checked")
    });
    let mut re = ArrayD::zeros(shape.as_slice());
    let mut im = ArrayD::zeros(shape.as_slice());
    Zip::from(&mut re)
        .and(&mut im)
        .and(v)
        .and(apb)
        .and(bma)
        .and(q)
        .for_each(|re, im, &v, &apb, &bma, &q| {
            (*re, *im) = formation_parts(v, apb, bma, q, series_w2);
        });
    Ok((re.into_pyarray(py), im.into_pyarray(py)))
}
