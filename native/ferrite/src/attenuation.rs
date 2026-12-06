//! Ordered layer reduction adapted from Ferrite commit
//! 061da137324ce077e2d108e1075ac501777c3e58, crates/pyrite-materials/src/attenuation.rs
//! and crates/pyrite-py/src/materials.rs.

use numpy::{
    IntoPyArray, PyArrayDyn, PyReadonlyArrayDyn,
    ndarray::{ArrayD, Zip},
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type Layer<'py> = ([f64; 2], PyReadonlyArrayDyn<'py, f64>);

// Preserve NumPy's NaN propagation. The zero floor selects positive zero.
#[inline]
fn maximum(a: f64, b: f64) -> f64 {
    if a > b || a.is_nan() { a } else { b }
}

#[inline]
fn minimum(a: f64, b: f64) -> f64 {
    if a < b || a.is_nan() { a } else { b }
}

#[inline]
fn layer_dz(z: f64, toward_front: bool, top: f64, bottom: f64) -> f64 {
    if toward_front {
        maximum(minimum(z, bottom) - top, 0.0)
    } else {
        maximum(bottom - maximum(z, top), 0.0)
    }
}

#[inline]
fn layer_path_length(z: f64, n_z: f64, exit: f64, top: f64, bottom: f64) -> f64 {
    if n_z == 0.0 {
        return if z >= top && z < bottom { exit } else { 0.0 };
    }
    let t_top = (top - z) / n_z;
    let t_bot = (bottom - z) / n_z;
    let start = maximum(minimum(t_top, t_bot), 0.0);
    let end = minimum(maximum(t_top, t_bot), exit);
    maximum(end - start, 0.0)
}

/// Fold optical depth in layer order on the common float64 broadcast grid.
#[pyfunction]
#[pyo3(signature = (z, n_z, layers, exit=None))]
pub(crate) fn materials_stack_tau<'py>(
    py: Python<'py>,
    z: PyReadonlyArrayDyn<'py, f64>,
    n_z: f64,
    layers: Vec<Layer<'py>>,
    exit: Option<PyReadonlyArrayDyn<'py, f64>>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    // As with the RNG bindings, borrow strided and broadcast views under the GIL.
    let z = z.as_array();
    let exit = exit.as_ref().map(PyReadonlyArrayDyn::as_array);
    if exit.as_ref().is_some_and(|row| row.shape() != z.shape())
        || layers
            .iter()
            .any(|(_, mu)| mu.as_array().shape() != z.shape())
    {
        return Err(PyValueError::new_err(
            "z, exit and mu must have matching shapes",
        ));
    }

    let mut tau = ArrayD::zeros(z.raw_dim());
    let inv = 1.0 / maximum(n_z.abs(), 1e-12);
    for ([top, bottom], mu) in layers {
        let rays = Zip::from(&mut tau).and(&z).and(mu.as_array());
        if let Some(exit) = &exit {
            rays.and(exit).for_each(|out, &z, &mu, &exit| {
                *out += mu * layer_path_length(z, n_z, exit, top, bottom);
            });
        } else {
            rays.for_each(|out, &z, &mu| {
                *out += mu * layer_dz(z, n_z < 0.0, top, bottom) * inv;
            });
        }
    }
    Ok(tau.into_pyarray(py))
}
