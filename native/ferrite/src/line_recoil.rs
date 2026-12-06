//! CXR line recoil port from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (crates/pyrite-spectrum/src/recoil.rs and crates/pyrite-py/src/spectrum_host.rs).
//! Validation: line-recoil-in-medium-root

use numpy::ndarray::{ArrayD, ArrayViewD, Zip};
use numpy::{
    IntoPyArray, PyArrayDescrMethods, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::broadcast_shape;

fn apply_recoil(
    inverse: ArrayViewD<'_, f64>,
    term: ArrayViewD<'_, f64>,
    scale: impl Fn(f64) -> f64,
) -> PyResult<ArrayD<f64>> {
    let shape = broadcast_shape(&[inverse.view(), term.view()], "line recoil")?;
    let inverse = inverse.broadcast(shape.as_slice()).expect("checked shape");
    let term = term.broadcast(shape.as_slice()).expect("checked shape");
    Ok(Zip::from(term)
        .and(inverse)
        .map_collect(|&term, &inverse| scale(term) * inverse))
}

type RecoilArrays<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
);

/// Return (numerator shift, denominator shift, inverse energy) for the CPU route.
/// The inputs are aligned native-endian float64 arrays, including 0-D scalars.
/// PyRITE supplies its own hbar*c and rest energy. Each output preserves the
/// minimal broadcast shape of the current Python operation.
#[pyfunction]
pub(crate) fn spectrum_host_line_recoil_terms<'py>(
    py: Python<'py>,
    gamma: PyReadonlyArrayDyn<'py, f64>,
    g2: PyReadonlyArrayDyn<'py, f64>,
    n_dot_g: PyReadonlyArrayDyn<'py, f64>,
    hbarc_ev_ang: f64,
    rest_energy_ev: f64,
) -> PyResult<RecoilArrays<'py>> {
    let inputs = [&gamma, &g2, &n_dot_g];
    for (name, input) in ["gamma", "g2", "n_dot_g"].into_iter().zip(inputs) {
        if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
            return Err(PyValueError::new_err(format!(
                "{name} must be aligned and native-endian"
            )));
        }
    }
    let inverse = gamma
        .as_array()
        .mapv(|gamma| hbarc_ev_ang / (gamma * rest_energy_ev));
    let numerator = apply_recoil(inverse.view(), g2.as_array(), |g2| 0.5 * g2)?;
    let denominator = apply_recoil(inverse.view(), n_dot_g.as_array(), |n_dot_g| n_dot_g)?;
    Ok((
        numerator.into_pyarray(py),
        denominator.into_pyarray(py),
        inverse.into_pyarray(py),
    ))
}
