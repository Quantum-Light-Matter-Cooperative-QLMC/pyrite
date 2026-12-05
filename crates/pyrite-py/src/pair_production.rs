//! Bindings for `montecarlo/transport/pair_production.py`.

use numpy::ndarray::{ArrayD, IxDyn};
use numpy::{
    Element, IntoPyArray, PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyValueError, PyZeroDivisionError};
use pyo3::prelude::*;

use pyrite_transport::pair_production::{self as pair, PairError};

use crate::rng::NumpyGenerator;

fn pair_error(error: PairError) -> PyErr {
    match error {
        PairError::AtomicNumber(z) => PyValueError::new_err(format!(
            "pair-production screening radius is tabulated for Z=1..99, not {z}"
        )),
        PairError::BelowThreshold => {
            PyValueError::new_err("pair production requires a photon energy above 2 m_e c^2")
        }
        PairError::ZeroDivision => PyZeroDivisionError::new_err("float division by zero"),
        PairError::RejectionLimit => {
            PyRuntimeError::new_err("pair reduced-energy rejection did not converge")
        }
    }
}

pub(super) fn owned<T: Element + Copy>(
    arg: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<ArrayD<T>> {
    let array = arg.cast::<PyArrayDyn<T>>().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a C-contiguous {dtype} array"))
    })?;
    if !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    let borrow = array
        .try_readonly()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?;
    let values = borrow
        .as_slice()
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))?;
    ArrayD::from_shape_vec(IxDyn(array.shape()), values.to_vec())
        .map_err(|error| PyValueError::new_err(format!("{name}: {error}")))
}

pub(super) fn array_or_scalar<'py, T: Element + Copy + for<'a> FromPyObject<'a, 'py>>(
    arg: &Bound<'py, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<ArrayD<T>> {
    if arg.is_instance_of::<PyUntypedArray>() {
        owned(arg, name, dtype)
    } else {
        Ok(ArrayD::from_elem(
            IxDyn(&[]),
            arg.extract::<T>().map_err(Into::into)?,
        ))
    }
}

pub(super) fn output<'py, T>(
    py: Python<'py>,
    shape: &[usize],
    mut values: Vec<T>,
) -> PyResult<Bound<'py, PyAny>>
where
    T: Element + IntoPyObject<'py>,
{
    if shape.is_empty() {
        return values
            .pop()
            .ok_or_else(|| PyValueError::new_err("missing scalar"))?
            .into_bound_py_any(py);
    }
    let array = ArrayD::from_shape_vec(IxDyn(shape), values)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(array.into_pyarray(py).into_any())
}

pub(super) fn broadcast_shape(
    left: &[usize],
    right: &[usize],
    right_name: &str,
) -> PyResult<Vec<usize>> {
    let ndim = left.len().max(right.len());
    let mut result = vec![1; ndim];
    for (offset, dim) in result.iter_mut().rev().enumerate() {
        let a = left.iter().rev().nth(offset).copied().unwrap_or(1);
        let b = right.iter().rev().nth(offset).copied().unwrap_or(1);
        *dim = if a == b || b == 1 {
            a
        } else if a == 1 {
            b
        } else {
            return Err(PyValueError::new_err(format!(
                "{right_name} has a shape that cannot be broadcast with {left:?}"
            )));
        };
    }
    Ok(result)
}

pub(super) fn broadcast<'a, T>(
    array: &'a ArrayD<T>,
    shape: &[usize],
    name: &str,
) -> PyResult<numpy::ndarray::ArrayViewD<'a, T>> {
    array
        .broadcast(IxDyn(shape))
        .ok_or_else(|| PyValueError::new_err(format!("{name} must broadcast to shape {shape:?}")))
}

pub(super) fn direction3(arg: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 3]> {
    let array = arg.cast::<PyArrayDyn<f64>>().map_err(|_| {
        PyValueError::new_err(format!(
            "{name} must be a C-contiguous float64 array of shape (3,)"
        ))
    })?;
    if array.shape() != [3] || !array.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be a C-contiguous float64 array of shape (3,)"
        )));
    }
    array
        .try_readonly()
        .ok()
        .and_then(|borrow| borrow.as_slice().ok()?.try_into().ok())
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "{name} must be a C-contiguous float64 array of shape (3,)"
            ))
        })
}

pub(super) fn stream_keys<'py>(
    py: Python<'py>,
    parent_keys: &Bound<'py, PyAny>,
    photon_ordinal: &Bound<'py, PyAny>,
    key: impl Fn(u64, u64) -> u64 + Sync,
) -> PyResult<Bound<'py, PyAny>> {
    let parent = array_or_scalar::<u64>(parent_keys, "parent_keys", "uint64")?;
    let ordinal = array_or_scalar::<u64>(photon_ordinal, "photon_ordinal", "uint64")?;
    let shape = broadcast_shape(parent.shape(), ordinal.shape(), "photon_ordinal")?;
    let values = py.detach(|| {
        Ok::<_, PyErr>(
            broadcast(&parent, &shape, "parent_keys")?
                .iter()
                .zip(broadcast(&ordinal, &shape, "photon_ordinal")?)
                .map(|(&parent, &ordinal)| key(parent, ordinal))
                .collect(),
        )
    })?;
    output(py, &shape, values)
}

/// `pair_production._screening_radius`.
#[pyfunction]
fn pair_production_screening_radius(z: i64) -> PyResult<f64> {
    pair::screening_radius(z).map_err(pair_error)
}

/// `pair_production._coulomb_correction`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_coulomb_correction(z: i64) -> f64 {
    pair::coulomb_correction(z)
}

/// `pair_production._low_energy_correction`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_low_energy_correction(kappa: f64, z: i64) -> PyResult<f64> {
    pair::low_energy_correction(kappa, z).map_err(pair_error)
}

/// `pair_production._phi`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_phi<'py>(
    py: Python<'py>,
    eps: &Bound<'py, PyAny>,
    kappa: f64,
    z: i64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let eps = array_or_scalar::<f64>(eps, "eps", "float64")?;
    let values = eps
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("eps must be C-contiguous"))?;
    let (first, second) = py
        .detach(|| pair::phi_array(values, kappa, z))
        .map_err(pair_error)?;
    Ok((
        output(py, eps.shape(), first)?,
        output(py, eps.shape(), second)?,
    ))
}

/// `pair_production.pair_reduced_energy_density`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_pair_reduced_energy_density<'py>(
    py: Python<'py>,
    eps: &Bound<'py, PyAny>,
    photon_energy_ev: f64,
    z: i64,
) -> PyResult<Bound<'py, PyAny>> {
    let eps = array_or_scalar::<f64>(eps, "eps", "float64")?;
    let values = eps
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("eps must be C-contiguous"))?;
    let density = py
        .detach(|| pair::pair_reduced_energy_density(values, photon_energy_ev, z, eps.ndim() == 0))
        .map_err(pair_error)?;
    output(py, eps.shape(), density)
}

/// `pair_production.sample_pair_reduced_energy`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_sample_pair_reduced_energy(
    py: Python<'_>,
    photon_energy_ev: f64,
    z: i64,
    rng: &NumpyGenerator,
) -> PyResult<f64> {
    py.detach(|| {
        pair::sample_pair_reduced_energy(photon_energy_ev, z, &mut *rng.lock_generator()?)
            .map_err(pair_error)
    })
}

/// `pair_production.sample_pair_polar_cosine`.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_sample_pair_polar_cosine<'py>(
    py: Python<'py>,
    kinetic_ev: &Bound<'py, PyAny>,
    uniform: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let kinetic = array_or_scalar::<f64>(kinetic_ev, "kinetic_ev", "float64")?;
    let uniform = array_or_scalar::<f64>(uniform, "uniform", "float64")?;
    let shape = broadcast_shape(kinetic.shape(), uniform.shape(), "uniform")?;
    let values = py.detach(|| {
        Ok::<_, PyErr>(
            broadcast(&kinetic, &shape, "kinetic_ev")?
                .iter()
                .zip(broadcast(&uniform, &shape, "uniform")?)
                .map(|(&energy, &draw)| pair::sample_pair_polar_cosine(energy, draw))
                .collect(),
        )
    })?;
    output(py, &shape, values)
}

/// `pair_production._rotate`.
#[pyfunction]
fn pair_production_rotate<'py>(
    py: Python<'py>,
    direction: &Bound<'py, PyAny>,
    cos_theta: f64,
    phi: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let direction = direction3(direction, "direction")?;
    Ok(py
        .detach(|| pair::rotate(direction, cos_theta, phi))
        .to_vec()
        .into_pyarray(py))
}

type PairSample<'py> = (
    f64,
    f64,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// `pair_production.sample_pair`, returning the four `PairProducts` fields.
///
/// Validation: pair-production-sampling
#[pyfunction]
fn pair_production_sample_pair<'py>(
    py: Python<'py>,
    photon_energy_ev: f64,
    z: i64,
    photon_direction: &Bound<'py, PyAny>,
    rng: &NumpyGenerator,
) -> PyResult<PairSample<'py>> {
    let direction = direction3(photon_direction, "photon_direction")?;
    let products = py.detach(|| {
        pair::sample_pair(photon_energy_ev, z, direction, &mut *rng.lock_generator()?)
            .map_err(pair_error)
    })?;
    Ok((
        products.electron_ev,
        products.positron_ev,
        products.electron_direction.to_vec().into_pyarray(py),
        products.positron_direction.to_vec().into_pyarray(py),
    ))
}

/// `pair_production.pair_photon_stream_key`.
///
/// Validation: photon-pair-first-interaction
#[pyfunction]
fn pair_production_pair_photon_stream_key<'py>(
    py: Python<'py>,
    parent_keys: &Bound<'py, PyAny>,
    photon_ordinal: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    stream_keys(
        py,
        parent_keys,
        photon_ordinal,
        pair::pair_photon_stream_key,
    )
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pair_production_screening_radius, m)?)?;
    m.add_function(wrap_pyfunction!(pair_production_coulomb_correction, m)?)?;
    m.add_function(wrap_pyfunction!(pair_production_low_energy_correction, m)?)?;
    m.add_function(wrap_pyfunction!(pair_production_phi, m)?)?;
    m.add_function(wrap_pyfunction!(
        pair_production_pair_reduced_energy_density,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        pair_production_sample_pair_reduced_energy,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        pair_production_sample_pair_polar_cosine,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(pair_production_rotate, m)?)?;
    m.add_function(wrap_pyfunction!(pair_production_sample_pair, m)?)?;
    m.add_function(wrap_pyfunction!(pair_production_pair_photon_stream_key, m)?)?;
    Ok(())
}
