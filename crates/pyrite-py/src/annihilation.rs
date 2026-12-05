//! Bindings for `montecarlo/transport/annihilation.py`.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt};

use pyrite_transport::annihilation::{self as ann, HeitlerError};

use crate::pair_production::{
    array_or_scalar, broadcast, broadcast_shape, direction3, output, owned, stream_keys,
};
use crate::rng::NumpyGenerator;

fn heitler_error(error: HeitlerError) -> PyErr {
    match error {
        HeitlerError::ZeroDivision => PyZeroDivisionError::new_err("float division by zero"),
        HeitlerError::RejectionLimit => {
            PyRuntimeError::new_err("Heitler annihilation sampling did not converge")
        }
    }
}

fn map_floats<'py>(
    py: Python<'py>,
    arg: &Bound<'py, PyAny>,
    name: &str,
    function: fn(f64) -> f64,
) -> PyResult<Bound<'py, PyAny>> {
    let array = array_or_scalar::<f64>(arg, name, "float64")?;
    let values = py.detach(|| array.iter().copied().map(function).collect());
    output(py, array.shape(), values)
}

/// `annihilation.annihilation_stream_keys`.
///
/// Validation: heitler-annihilation, positron-annihilation-at-rest
#[pyfunction]
#[pyo3(signature = (parent_keys, photon_ordinal, *, in_flight))]
fn annihilation_annihilation_stream_keys<'py>(
    py: Python<'py>,
    parent_keys: &Bound<'py, PyAny>,
    photon_ordinal: &Bound<'py, PyAny>,
    in_flight: bool,
) -> PyResult<Bound<'py, PyAny>> {
    stream_keys(py, parent_keys, photon_ordinal, move |parent, ordinal| {
        ann::annihilation_stream_keys(parent, ordinal, in_flight)
    })
}

/// `annihilation._gamma`.
#[pyfunction]
fn annihilation_gamma<'py>(
    py: Python<'py>,
    kinetic_kev: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    map_floats(py, kinetic_kev, "kinetic_kev", ann::gamma)
}

/// `annihilation.heitler_cross_section_ang2`.
///
/// Validation: heitler-annihilation
#[pyfunction]
fn annihilation_heitler_cross_section_ang2<'py>(
    py: Python<'py>,
    kinetic_kev: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    map_floats(
        py,
        kinetic_kev,
        "kinetic_kev",
        ann::heitler_cross_section_ang2,
    )
}

/// `annihilation._zeta_min`.
#[pyfunction]
fn annihilation_zeta_min<'py>(
    py: Python<'py>,
    g: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    map_floats(py, g, "g", ann::zeta_min)
}

/// `annihilation._S`.
#[pyfunction]
fn annihilation_s<'py>(
    py: Python<'py>,
    zeta: &Bound<'py, PyAny>,
    g: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    // NumPy scalars, like arrays, return IEEE values on zero division.
    let zeta_is_python_number =
        zeta.is_exact_instance_of::<PyFloat>() || zeta.is_instance_of::<PyInt>();
    let zeta = array_or_scalar::<f64>(zeta, "zeta", "float64")?;
    let g = array_or_scalar::<f64>(g, "g", "float64")?;
    let g_is_scalar = g.ndim() == 0;
    let shape = broadcast_shape(zeta.shape(), g.shape(), "g")?;
    let values = py.detach(|| {
        broadcast(&zeta, &shape, "zeta")?
            .iter()
            .zip(broadcast(&g, &shape, "g")?)
            .map(|(&zeta, &g)| {
                ann::s(zeta, g, zeta_is_python_number, g_is_scalar).map_err(heitler_error)
            })
            .collect::<PyResult<_>>()
    })?;
    output(py, &shape, values)
}

/// `annihilation.heitler_zeta_density`.
///
/// Validation: heitler-annihilation
#[pyfunction]
fn annihilation_heitler_zeta_density<'py>(
    py: Python<'py>,
    zeta: &Bound<'py, PyAny>,
    kinetic_kev: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let zeta = array_or_scalar::<f64>(zeta, "zeta", "float64")?;
    let values = py.detach(|| {
        ann::heitler_zeta_density(zeta.iter().copied(), kinetic_kev).map_err(heitler_error)
    })?;
    output(py, zeta.shape(), values)
}

/// `annihilation.sample_heitler_zeta`.
///
/// Validation: heitler-annihilation
#[pyfunction]
fn annihilation_sample_heitler_zeta(
    py: Python<'_>,
    kinetic_kev: f64,
    rng: &NumpyGenerator,
) -> PyResult<f64> {
    py.detach(|| {
        ann::sample_heitler_zeta(kinetic_kev, &mut *rng.lock_generator()?).map_err(heitler_error)
    })
}

type HeitlerSample<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>);

/// `annihilation.sample_heitler`.
///
/// Validation: heitler-annihilation
#[pyfunction]
fn annihilation_sample_heitler<'py>(
    py: Python<'py>,
    kinetic_kev: f64,
    direction: &Bound<'py, PyAny>,
    rng: &NumpyGenerator,
) -> PyResult<HeitlerSample<'py>> {
    let direction = direction3(direction, "direction")?;
    let (energies, directions) = py.detach(|| {
        ann::sample_heitler(kinetic_kev, direction, &mut *rng.lock_generator()?)
            .map_err(heitler_error)
    })?;
    Ok((
        energies.to_vec().into_pyarray(py),
        direction_matrix(py, directions),
    ))
}

fn direction_matrix(py: Python<'_>, directions: [[f64; 3]; 2]) -> Bound<'_, PyArray2<f64>> {
    numpy::ndarray::arr2(&directions).into_pyarray(py)
}

/// `annihilation.sample_at_rest_directions`.
///
/// Validation: positron-annihilation-at-rest
#[pyfunction]
fn annihilation_sample_at_rest_directions<'py>(
    py: Python<'py>,
    rng: &NumpyGenerator,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let directions =
        py.detach(|| Ok::<_, PyErr>(ann::sample_at_rest_directions(&mut *rng.lock_generator()?)))?;
    Ok(direction_matrix(py, directions))
}

fn row_energies(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<ArrayD<f64>> {
    let array = owned(arg, name, "float64")?;
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be one-dimensional"
        )));
    }
    Ok(array)
}

/// `annihilation.row_optical_depth`.
///
/// Validation: heitler-annihilation
#[pyfunction]
#[pyo3(signature = (e_start_kev, e_end_kev, l_ang, electron_density, fraction = None))]
fn annihilation_row_optical_depth<'py>(
    py: Python<'py>,
    e_start_kev: &Bound<'py, PyAny>,
    e_end_kev: &Bound<'py, PyAny>,
    l_ang: &Bound<'py, PyAny>,
    electron_density: &Bound<'py, PyAny>,
    fraction: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let start = row_energies(e_start_kev, "e_start_kev")?;
    let end = row_energies(e_end_kev, "e_end_kev")?;
    let length = array_or_scalar::<f64>(l_ang, "l_ang", "float64")?;
    let density = array_or_scalar::<f64>(electron_density, "electron_density", "float64")?;
    let fraction = match fraction {
        Some(fraction) => array_or_scalar::<f64>(fraction, "fraction", "float64")?,
        None => ArrayD::from_elem(IxDyn(&[]), 1.0),
    };
    let energy_shape = broadcast_shape(start.shape(), end.shape(), "e_end_kev")?;
    let shape = broadcast_shape(&energy_shape, length.shape(), "l_ang")?;
    let shape = broadcast_shape(&shape, density.shape(), "electron_density")?;
    let values = py.detach(|| {
        let fraction = broadcast(&fraction, start.shape(), "fraction")?;
        let starts = broadcast(&start, &energy_shape, "e_start_kev")?;
        let ends = broadcast(&end, &energy_shape, "e_end_kev")?;
        let fractions = fraction
            .broadcast(IxDyn(&energy_shape))
            .ok_or_else(|| PyValueError::new_err("fraction does not match the energy rows"))?;
        let means = ArrayD::from_shape_fn(IxDyn(&energy_shape), |i| {
            ann::row_mean_cross_section(starts[&i], ends[&i], fractions[&i], energy_shape[0] == 1)
        });
        let means = broadcast(&means, &shape, "energy rows")?;
        Ok::<_, PyErr>(
            broadcast(&density, &shape, "electron_density")?
                .iter()
                .zip(broadcast(&length, &shape, "l_ang")?)
                .zip(fraction.broadcast(IxDyn(&shape)).ok_or_else(|| {
                    PyValueError::new_err("fraction does not match the result shape")
                })?)
                .zip(means)
                .map(|(((&density, &length), &fraction), &mean)| {
                    ann::row_optical_depth(density, length, fraction, mean)
                })
                .collect(),
        )
    })?;
    output(py, &shape, values)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(annihilation_annihilation_stream_keys, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_gamma, m)?)?;
    m.add_function(wrap_pyfunction!(
        annihilation_heitler_cross_section_ang2,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(annihilation_zeta_min, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_s, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_heitler_zeta_density, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_sample_heitler_zeta, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_sample_heitler, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_sample_at_rest_directions, m)?)?;
    m.add_function(wrap_pyfunction!(annihilation_row_optical_depth, m)?)?;
    Ok(())
}
