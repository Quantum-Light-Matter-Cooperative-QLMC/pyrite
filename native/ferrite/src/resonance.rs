//! NumPy binding for the opt-in CXR resonance bracket.

use ferrite_spectrum::line_interp::Bracket;
use ferrite_spectrum::resonance::ResonanceBracket;
use numpy::{PyArrayDyn, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;
use crate::line_interp::shaped;

type FusedBracket<'py> = (
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<bool>>,
    Bound<'py, PyArrayDyn<i64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<f64>>,
    Bound<'py, PyArrayDyn<bool>>,
    Bound<'py, PyArrayDyn<bool>>,
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn line_bracket_fused<'py>(
    py: Python<'py>,
    omega: PyReadonlyArray2<'py, f64>,
    delta: PyReadonlyArray2<'py, f64>,
    grad2: PyReadonlyArray2<'py, f64>,
    electrons: PyReadonlyArray2<'py, bool>,
    grid: PyReadonlyArray1<'py, f64>,
    hbarc: f64,
    lo_keep: f64,
    hi_keep: f64,
) -> PyResult<FusedBracket<'py>> {
    let shape = omega.shape();
    let [rows, cols] = [shape[0], shape[1]];
    if delta.shape() != shape || grad2.shape() != [rows, 1] || electrons.shape() != [rows, 1] {
        return Err(PyValueError::new_err(
            "incompatible CXR pair and row shapes",
        ));
    }
    let ResonanceBracket {
        k_mag,
        energy,
        keep,
        bracket:
            Bracket {
                idx,
                frac,
                log_frac,
                below,
                above,
            },
    } = ferrite_spectrum::resonance::line_bracket_fused(
        contiguous("omega", &omega)?,
        contiguous("delta", &delta)?,
        contiguous("grad2", &grad2)?,
        contiguous("electrons", &electrons)?,
        cols,
        contiguous("grid", &grid)?,
        hbarc,
        lo_keep,
        hi_keep,
    )
    .map_err(PyValueError::new_err)?;
    Ok((
        shaped(py, k_mag, shape)?,
        shaped(py, energy, shape)?,
        shaped(py, keep, shape)?,
        shaped(py, idx, shape)?,
        shaped(py, frac, shape)?,
        shaped(py, log_frac, shape)?,
        shaped(py, below, shape)?,
        shaped(py, above, shape)?,
    ))
}
