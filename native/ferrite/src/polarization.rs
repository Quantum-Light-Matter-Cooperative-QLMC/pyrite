//! CPU CXR polarization terms from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-spectrum/src/polarization.rs and crates/pyrite-py/src/spectrum_host.rs).
//! Validation: cbs-amplitude

use numpy::ndarray::{ArrayD, ArrayViewD, Zip};
use numpy::{
    IntoPyArray, PyArrayDescrMethods, PyArrayDyn, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::broadcast_shape;

fn projection(
    components: [ArrayViewD<'_, f64>; 6],
    shape: &[usize],
    refraction: Option<[ArrayViewD<'_, f64>; 2]>,
) -> ArrayD<f64> {
    let [x, y, z, ex, ey, ez] = components
        .each_ref()
        .map(|a| a.broadcast(shape).expect("checked shape"));
    // Keep the NumPy multiply and left-associated adds separately rounded.
    let mut out = Zip::from(x)
        .and(y)
        .and(ex)
        .and(ey)
        .map_collect(|&x, &y, &ex, &ey| x * ex + y * ey);
    let finish = Zip::from(&mut out).and(z).and(ez);
    if let Some([omega, delta]) = refraction {
        let omega = omega.broadcast(shape).expect("checked shape");
        let delta = delta.broadcast(shape).expect("checked shape");
        finish
            .and(omega)
            .and(delta)
            .for_each(|value, &z, &ez, &omega, &delta| {
                *value = (omega * delta) * (*value + z * ez)
            });
    } else {
        finish.for_each(|value, &z, &ez| *value += z * ez);
    }
    out
}

type PolarizationArrays<'py> = (Bound<'py, PyArrayDyn<f64>>, Bound<'py, PyArrayDyn<f64>>);

/// Evaluate one CPU polarization on borrowed, potentially strided float64 arrays.
/// Each result uses the minimal broadcast shape of its Python expression.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_host_polarization_terms<'py>(
    py: Python<'py>,
    vx: PyReadonlyArrayDyn<'py, f64>,
    vy: PyReadonlyArrayDyn<'py, f64>,
    vz: PyReadonlyArrayDyn<'py, f64>,
    ex: PyReadonlyArrayDyn<'py, f64>,
    ey: PyReadonlyArrayDyn<'py, f64>,
    ez: PyReadonlyArrayDyn<'py, f64>,
    g0: PyReadonlyArrayDyn<'py, f64>,
    g1: PyReadonlyArrayDyn<'py, f64>,
    g2: PyReadonlyArrayDyn<'py, f64>,
    omega: PyReadonlyArrayDyn<'py, f64>,
    delta: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<PolarizationArrays<'py>> {
    let inputs = [&vx, &vy, &vz, &ex, &ey, &ez, &g0, &g1, &g2, &omega, &delta];
    let names = [
        "vx", "vy", "vz", "ex", "ey", "ez", "g0", "g1", "g2", "omega", "delta",
    ];
    for (name, arg) in names.into_iter().zip(inputs) {
        if !arg.is_aligned() || arg.dtype().is_native_byteorder() == Some(false) {
            return Err(PyValueError::new_err(format!(
                "{name} must be aligned and native-endian"
            )));
        }
    }
    let [vx, vy, vz, ex, ey, ez, g0, g1, g2, omega, delta] = inputs.map(|arg| arg.as_array());
    let velocity_input = [vx, vy, vz, ex.view(), ey.view(), ez.view()];
    let velocity_shape = broadcast_shape(&velocity_input, "CXR polarization")?;
    let refracted_input = [g0, g1, g2, ex.view(), ey.view(), ez.view(), omega, delta];
    let refracted_shape = broadcast_shape(&refracted_input, "CXR polarization")?;
    let [g0, g1, g2, ex, ey, ez, omega, delta] = refracted_input;
    let velocity = projection(velocity_input, &velocity_shape, None);
    let refracted = projection(
        [g0, g1, g2, ex, ey, ez],
        &refracted_shape,
        Some([omega, delta]),
    );
    Ok((velocity.into_pyarray(py), refracted.into_pyarray(py)))
}
