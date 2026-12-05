//! Photon navigation and sampler bindings for `montecarlo/transport`.
//! The material tables stay Python-built.

use std::collections::HashMap;

use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArrayLikeDyn, PyReadonlyArray1,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{
    PyAssertionError, PyIndexError, PyKeyError, PyOverflowError, PyRuntimeError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use pyrite_transport::photoelectric::{self, PhotoelectricError, PhotoelectricTables};
use pyrite_transport::photon_navigation::{
    self, AxisBounds, Coefficients, FirstInteractions, Flights, Intervals, Layer, PhotonBox, Rays,
};
use pyrite_transport::photon_sampling::{
    self, ALPHA_FS, EPDL_E_MAX_EV, EPDL_E_MIN_EV, HC_EV_ANG, M_E_EV, MAX_REJECTIONS, PhotonError,
};
use pyrite_transport::photon_scattering::{self, ComptonShells, PhotonScatter, ShellSupport};
use pyrite_transport::relaxation::{
    self, Branch, Cascade, Daughters, EnergyBudget, RelaxationError, Shell, Transition, Vacancy,
};

use crate::common::{check_lengths, contiguous, matrix, owned};

/// Map a kernel error to the Python exception type of its twin.
fn photon_err(error: PhotonError) -> PyErr {
    match error {
        PhotonError::Value(message) => PyValueError::new_err(message),
        PhotonError::Runtime(message) => PyRuntimeError::new_err(message),
        PhotonError::Index(message) => PyIndexError::new_err(message),
        PhotonError::ZeroDivision => PyZeroDivisionError::new_err(error.message()),
    }
}

/// `direction.flags.writeable = False` of the Python twins.
fn set_readonly(array: &Bound<'_, PyArray1<f64>>) -> PyResult<()> {
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(())
}

/// The `PhotonScatter` fields as the Python tuple
/// `(photon_energy_eV, photon_direction, electron_energy_eV, electron_direction,
/// one_minus_cosine, draws_used, binding_energy_eV, subshell_designator)`.
type ScatterTuple<'py> = (
    f64,
    Bound<'py, PyArray1<f64>>,
    f64,
    Option<Bound<'py, PyArray1<f64>>>,
    f64,
    i64,
    f64,
    i64,
);

/// A pair of float64 arrays, e.g. a clipped table or a shell support.
type ArrayPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

fn scatter_tuple<'py>(py: Python<'py>, event: PhotonScatter) -> PyResult<ScatterTuple<'py>> {
    let photon_direction = event.photon_direction.to_vec().into_pyarray(py);
    set_readonly(&photon_direction)?;
    let electron_direction = match event.electron_direction {
        Some(direction) => {
            let array = direction.to_vec().into_pyarray(py);
            set_readonly(&array)?;
            Some(array)
        }
        None => None,
    };
    Ok((
        event.photon_energy_ev,
        photon_direction,
        event.electron_energy_ev,
        electron_direction,
        event.one_minus_cosine,
        event.draws_used as i64,
        event.binding_energy_ev,
        event.subshell_designator,
    ))
}

/// Copy the direction array; `incident_ray` itself checks the shape, after
/// the energy check as in Python.
fn owned_ray(direction: &PyReadonlyArray1<'_, f64>) -> PyResult<Vec<f64>> {
    owned("direction", direction)
}

/// `photon_sampling.MAX_REJECTIONS`.
#[pyfunction]
const fn photon_max_rejections() -> i64 {
    MAX_REJECTIONS as i64
}

/// `photon_cross_sections.EPDL_E_MIN_EV`.
#[pyfunction]
const fn photon_epdl_e_min_ev() -> f64 {
    EPDL_E_MIN_EV
}

/// `photon_cross_sections.EPDL_E_MAX_EV`.
#[pyfunction]
const fn photon_epdl_e_max_ev() -> f64 {
    EPDL_E_MAX_EV
}

/// `materials/crystal.py` `HC_EV_ANG` [eV Angstrom].
#[pyfunction]
const fn photon_hc_ev_ang() -> f64 {
    HC_EV_ANG
}

/// `materials/crystal.py` `ALPHA_FS`.
#[pyfunction]
const fn photon_alpha_fs() -> f64 {
    ALPHA_FS
}

/// `materials/crystal.py` `M_E_EV` [eV].
#[pyfunction]
const fn photon_m_e_ev() -> f64 {
    M_E_EV
}

/// PENELOPE profile constant `photon_scattering._D1 = sqrt(0.5)`.
#[pyfunction]
const fn photon_d1() -> f64 {
    photon_scattering::D1
}

/// PENELOPE profile constant `photon_scattering._D2 = sqrt(2)`.
#[pyfunction]
const fn photon_d2() -> f64 {
    photon_scattering::D2
}

/// Incident-ray validation (`photon_sampling.incident_ray`).
#[pyfunction]
fn photon_incident_ray<'py>(
    py: Python<'py>,
    energy_ev: f64,
    direction: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ray = owned_ray(&direction)?;
    let ray = photon_sampling::incident_ray(energy_ev, &ray).map_err(photon_err)?;
    Ok(ray.to_vec().into_pyarray(py))
}

/// Clipped lin-lin factor table (`photon_sampling.clipped_factor_table`).
#[pyfunction]
fn photon_clipped_factor_table<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    limit: f64,
) -> PyResult<ArrayPair<'py>> {
    let x = owned("x", &x)?;
    let values = owned("values", &values)?;
    check_lengths(&[("x", x.len()), ("values", values.len())])?;
    let (grid, factor) = py
        .detach(|| photon_sampling::clipped_factor_table(&x, &values, limit))
        .map_err(photon_err)?;
    Ok((grid.into_pyarray(py), factor.into_pyarray(py)))
}

/// Cumulative categorical weights (`photon_sampling.cumulative_weights`).
#[pyfunction]
fn photon_cumulative_weights<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let weights = owned("weights", &weights)?;
    let cumulative = py
        .detach(|| photon_sampling::cumulative_weights(&weights))
        .map_err(photon_err)?;
    Ok(cumulative.into_pyarray(py))
}

/// Strict inverse CDF (`photon_sampling.select_interval`).
#[pyfunction]
fn photon_select_interval(cumulative: PyReadonlyArray1<'_, f64>, draw: f64) -> PyResult<i64> {
    let cumulative = contiguous("cumulative", &cumulative)?;
    let slot = photon_sampling::select_interval(cumulative, draw).map_err(photon_err)?;
    Ok(slot as i64)
}

/// Sample-frame rotation (`photon_sampling.scatter_direction`): returns the
/// rotated direction (read-only) and its transverse azimuth vector.
///
/// Validation: photon-compton-scattering, photon-rayleigh-scattering,
///     photon-photoelectric-sampling
#[pyfunction]
fn photon_scatter_direction<'py>(
    py: Python<'py>,
    ray: PyReadonlyArray1<'py, f64>,
    delta: f64,
    azimuth: f64,
) -> PyResult<ArrayPair<'py>> {
    let ray = owned_ray(&ray)?;
    if ray.len() != 3 {
        return Err(PyValueError::new_err(
            "incident direction must have shape (3,) and be finite",
        ));
    }
    let (direction, transverse) =
        py.detach(|| photon_sampling::scatter_direction([ray[0], ray[1], ray[2]], delta, azimuth));
    let direction = direction.to_vec().into_pyarray(py);
    set_readonly(&direction)?;
    Ok((direction, transverse.to_vec().into_pyarray(py)))
}

/// Rayleigh final state (`photon_scattering.sample_rayleigh`) with the
/// coherent form-factor table passed in explicitly.
///
/// Validation: photon-rayleigh-scattering
#[pyfunction]
fn photon_sample_rayleigh<'py>(
    py: Python<'py>,
    form_x: PyReadonlyArray1<'py, f64>,
    form_values: PyReadonlyArray1<'py, f64>,
    energy_ev: f64,
    direction: PyReadonlyArray1<'py, f64>,
    uniforms: PyReadonlyArray1<'py, f64>,
) -> PyResult<ScatterTuple<'py>> {
    let form_x = owned("form_x", &form_x)?;
    let form_values = owned("form_values", &form_values)?;
    let ray = owned_ray(&direction)?;
    let uniforms = owned("uniforms", &uniforms)?;
    check_lengths(&[("form_x", form_x.len()), ("form_values", form_values.len())])?;
    let event = py
        .detach(|| {
            photon_scattering::sample_rayleigh(&form_x, &form_values, energy_ev, &ray, &uniforms)
        })
        .map_err(photon_err)?;
    scatter_tuple(py, event)
}

/// Butcher–Messel proposal (`photon_scattering._compton_proposal`): returns
/// `epsilon`, `1 - cos(theta)` and the draws consumed.
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_compton_proposal(
    alpha: f64,
    uniforms: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64, i64)> {
    let uniforms = owned("uniforms", &uniforms)?;
    let (epsilon, delta, count) =
        photon_scattering::compton_proposal(alpha, &uniforms).map_err(photon_err)?;
    Ok((epsilon, delta, count as i64))
}

/// Analytical one-electron Compton profile CDF (`photon_scattering._profile_cdf`).
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_profile_cdf(j0: f64, momentum: f64) -> f64 {
    photon_scattering::profile_cdf(j0, momentum)
}

/// Inverse analytical profile (`photon_scattering._profile_inverse`).
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_profile_inverse(j0: f64, level: f64) -> PyResult<f64> {
    photon_scattering::profile_inverse(j0, level).map_err(photon_err)
}

/// Projected struck-electron momentum (`photon_scattering._projected_momentum`).
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_projected_momentum(tau: f64, tau_c: f64, delta: f64) -> PyResult<f64> {
    photon_scattering::projected_momentum(tau, tau_c, delta).map_err(photon_err)
}

/// Scattered-energy ratio root (`photon_scattering._doppler_ratio`).
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_doppler_ratio(momentum: f64, tau_c: f64, delta: f64, tau_max: f64) -> PyResult<f64> {
    photon_scattering::doppler_ratio(momentum, tau_c, delta, tau_max).map_err(photon_err)
}

/// Copy the Compton-shell columns and require equal lengths (Python `zip(strict=True)`).
fn owned_shells(
    electrons: &PyReadonlyArray1<'_, f64>,
    binding_energy_ev: &PyReadonlyArray1<'_, f64>,
    profile_j0_au: &PyReadonlyArray1<'_, f64>,
) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let electrons = owned("electrons", electrons)?;
    let binding_energy_ev = owned("binding_energy_ev", binding_energy_ev)?;
    let profile_j0_au = owned("profile_j0_au", profile_j0_au)?;
    check_lengths(&[
        ("electrons", electrons.len()),
        ("binding_energy_eV", binding_energy_ev.len()),
        ("profile_j0_au", profile_j0_au.len()),
    ])?;
    Ok((electrons, binding_energy_ev, profile_j0_au))
}

/// Per-shell support (`photon_scattering._shell_support`): the `p_i,max`
/// limits and cumulative weights, or `None`.
///
/// Validation: photon-compton-scattering
#[pyfunction]
fn photon_shell_support<'py>(
    py: Python<'py>,
    energy_ev: f64,
    alpha: f64,
    delta: f64,
    electrons: PyReadonlyArray1<'py, f64>,
    binding_energy_ev: PyReadonlyArray1<'py, f64>,
    profile_j0_au: PyReadonlyArray1<'py, f64>,
) -> PyResult<Option<ArrayPair<'py>>> {
    let (electrons, binding, j0) = owned_shells(&electrons, &binding_energy_ev, &profile_j0_au)?;
    let shells = ComptonShells {
        designators: &[],
        electrons: &electrons,
        binding_energy_ev: &binding,
        profile_j0_au: &j0,
    };
    let support = py
        .detach(|| photon_scattering::shell_support(energy_ev, alpha, delta, &shells))
        .map_err(photon_err)?;
    Ok(support.map(|(limits, cumulative)| (limits.into_pyarray(py), cumulative.into_pyarray(py))))
}

/// Doppler-broadened energy (`photon_scattering._doppler_energy`): returns
/// the scattered energy [eV], the vacancy shell index and the draws consumed.
///
/// Validation: photon-compton-scattering
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn photon_doppler_energy<'py>(
    py: Python<'py>,
    energy_ev: f64,
    alpha: f64,
    delta: f64,
    electrons: PyReadonlyArray1<'py, f64>,
    binding_energy_ev: PyReadonlyArray1<'py, f64>,
    profile_j0_au: PyReadonlyArray1<'py, f64>,
    limits: PyReadonlyArray1<'py, f64>,
    cumulative: PyReadonlyArray1<'py, f64>,
    uniforms: PyReadonlyArray1<'py, f64>,
) -> PyResult<(f64, i64, i64)> {
    let (electrons, binding, j0) = owned_shells(&electrons, &binding_energy_ev, &profile_j0_au)?;
    let limits = owned("limits", &limits)?;
    let cumulative = owned("cumulative", &cumulative)?;
    let uniforms = owned("uniforms", &uniforms)?;
    check_lengths(&[
        ("electrons", electrons.len()),
        ("limits", limits.len()),
        ("cumulative", cumulative.len()),
    ])?;
    let shells = ComptonShells {
        designators: &[],
        electrons: &electrons,
        binding_energy_ev: &binding,
        profile_j0_au: &j0,
    };
    let support = ShellSupport {
        limits: &limits,
        cumulative: &cumulative,
    };
    let (energy, shell, count) = py
        .detach(|| {
            photon_scattering::doppler_energy(energy_ev, alpha, delta, &shells, &support, &uniforms)
        })
        .map_err(photon_err)?;
    Ok((energy, shell as i64, count as i64))
}

/// Compton final state (`photon_scattering.sample_compton`) with the
/// incoherent scattering function table and the Compton shells passed in
/// explicitly.
///
/// Validation: photon-compton-scattering
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn photon_sample_compton<'py>(
    py: Python<'py>,
    s_x: PyReadonlyArray1<'py, f64>,
    s_values: PyReadonlyArray1<'py, f64>,
    designators: PyReadonlyArray1<'py, i64>,
    electrons: PyReadonlyArray1<'py, f64>,
    binding_energy_ev: PyReadonlyArray1<'py, f64>,
    profile_j0_au: PyReadonlyArray1<'py, f64>,
    energy_ev: f64,
    direction: PyReadonlyArray1<'py, f64>,
    uniforms: PyReadonlyArray1<'py, f64>,
) -> PyResult<ScatterTuple<'py>> {
    let s_x = owned("s_x", &s_x)?;
    let s_values = owned("s_values", &s_values)?;
    let designators = owned("designators", &designators)?;
    let (electrons, binding, j0) = owned_shells(&electrons, &binding_energy_ev, &profile_j0_au)?;
    let ray = owned_ray(&direction)?;
    let uniforms = owned("uniforms", &uniforms)?;
    check_lengths(&[("s_x", s_x.len()), ("s_values", s_values.len())])?;
    check_lengths(&[
        ("designators", designators.len()),
        ("electrons", electrons.len()),
    ])?;
    let shells = ComptonShells {
        designators: &designators,
        electrons: &electrons,
        binding_energy_ev: &binding,
        profile_j0_au: &j0,
    };
    let event = py
        .detach(|| {
            photon_scattering::sample_compton(&s_x, &s_values, &shells, energy_ev, &ray, &uniforms)
        })
        .map_err(photon_err)?;
    scatter_tuple(py, event)
}

/// Register the native twins of the photon samplers.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(photon_max_rejections, m)?)?;
    m.add_function(wrap_pyfunction!(photon_epdl_e_min_ev, m)?)?;
    m.add_function(wrap_pyfunction!(photon_epdl_e_max_ev, m)?)?;
    m.add_function(wrap_pyfunction!(photon_hc_ev_ang, m)?)?;
    m.add_function(wrap_pyfunction!(photon_alpha_fs, m)?)?;
    m.add_function(wrap_pyfunction!(photon_m_e_ev, m)?)?;
    m.add_function(wrap_pyfunction!(photon_d1, m)?)?;
    m.add_function(wrap_pyfunction!(photon_d2, m)?)?;
    m.add_function(wrap_pyfunction!(photon_incident_ray, m)?)?;
    m.add_function(wrap_pyfunction!(photon_clipped_factor_table, m)?)?;
    m.add_function(wrap_pyfunction!(photon_cumulative_weights, m)?)?;
    m.add_function(wrap_pyfunction!(photon_select_interval, m)?)?;
    m.add_function(wrap_pyfunction!(photon_scatter_direction, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sample_rayleigh, m)?)?;
    m.add_function(wrap_pyfunction!(photon_compton_proposal, m)?)?;
    m.add_function(wrap_pyfunction!(photon_profile_cdf, m)?)?;
    m.add_function(wrap_pyfunction!(photon_profile_inverse, m)?)?;
    m.add_function(wrap_pyfunction!(photon_projected_momentum, m)?)?;
    m.add_function(wrap_pyfunction!(photon_doppler_ratio, m)?)?;
    m.add_function(wrap_pyfunction!(photon_shell_support, m)?)?;
    m.add_function(wrap_pyfunction!(photon_doppler_energy, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sample_compton, m)?)?;
    m.add_function(wrap_pyfunction!(photon_clip_axes, m)?)?;
    m.add_function(wrap_pyfunction!(photon_layer_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(photon_ray_layer_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(photon_box_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(photon_ray_box_intervals, m)?)?;
    m.add_function(wrap_pyfunction!(photon_collision_distances, m)?)?;
    m.add_function(wrap_pyfunction!(photon_interval_first_interactions, m)?)?;
    m.add_function(wrap_pyfunction!(photon_photon_first_interactions, m)?)?;
    m.add_function(wrap_pyfunction!(photon_scene_first_interactions, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sauter_delta, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sample_photoelectric, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sample_transition, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sampled_energy_budget, m)?)?;
    m.add_function(wrap_pyfunction!(photon_sample_relaxation_cascade, m)?)?;
    Ok(())
}

type FloatInput<'py> = PyArrayLikeDyn<'py, f64, AllowTypeChange>;
type MatrixPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type CollisionColumns<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);
type LayerInput = (f64, f64, Vec<(Py<PyAny>, f64)>);

fn vector<const N: usize>(array: &FloatInput<'_>, message: &str) -> PyResult<[f64; N]> {
    if array.shape() != [N] {
        return Err(PyValueError::new_err(message.to_owned()));
    }
    let mut result = [0.0; N];
    for (dst, &src) in result.iter_mut().zip(array.as_array().iter()) {
        *dst = src;
    }
    Ok(result)
}

fn rows<const N: usize>(array: &FloatInput<'_>, message: &str) -> PyResult<Vec<[f64; N]>> {
    if !matches!(array.shape(), [_, n] if *n == N) {
        return Err(PyValueError::new_err(message.to_owned()));
    }
    Ok(array
        .as_array()
        .outer_iter()
        .map(|row| {
            let mut result = [0.0; N];
            for (dst, &src) in result.iter_mut().zip(row.iter()) {
                *dst = src;
            }
            result
        })
        .collect())
}

fn ray_rows(array: &FloatInput<'_>) -> PyResult<Vec<[f64; 3]>> {
    rows(array, "origins and directions must both have shape (N, 3)")
}

fn input_layers(layers: Vec<LayerInput>) -> Vec<Layer> {
    layers
        .into_iter()
        .map(|(top, bottom, composition)| Layer {
            faces: [top, bottom],
            densities: composition.iter().map(|(_, density)| *density).collect(),
        })
        .collect()
}

fn input_boxes(py: Python<'_>, boxes: &[Py<PyAny>]) -> PyResult<Vec<PhotonBox>> {
    let message = "box center, axes and half extents must be (3,), (3, 3), (3,)";
    boxes
        .iter()
        .map(|b| {
            let b = b.bind(py);
            let center = vector(&b.getattr("center_ang")?.extract()?, message)?;
            let half = vector(&b.getattr("half_extent_ang")?.extract()?, message)?;
            let axes = rows::<3>(&b.getattr("axes")?.extract()?, message)?
                .try_into()
                .map_err(|_| PyValueError::new_err(message))?;
            Ok(PhotonBox { center, axes, half })
        })
        .collect()
}

fn interval_tuple(py: Python<'_>, intervals: Intervals) -> PyResult<MatrixPair<'_>> {
    let (n, k, start, end) = intervals.into_parts();
    Ok((matrix(py, n, k, start)?, matrix(py, n, k, end)?))
}

fn axis_faces(array: &FloatInput<'_>) -> PyResult<Vec<f64>> {
    if array.ndim() > 1 {
        return Err(PyValueError::new_err(
            "expected scalar or per-region axis faces",
        ));
    }
    Ok(array.as_array().iter().copied().collect())
}

/// `photon_navigation._clip_axes`.
///
/// Validation: photon-scene-navigation
#[pyfunction]
fn photon_clip_axes<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    bounds: Vec<(i64, FloatInput<'py>, FloatInput<'py>)>,
    k: i64,
) -> PyResult<MatrixPair<'py>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let k = usize::try_from(k)
        .map_err(|_| PyValueError::new_err("negative dimensions are not allowed"))?;
    let faces: Vec<_> = bounds
        .iter()
        .map(|(axis, lower, upper)| {
            let axis = match axis {
                -3..=-1 => axis + 3,
                0..=2 => *axis,
                _ => {
                    return Err(PyIndexError::new_err(
                        "axis is out of bounds for rays with shape (N, 3)",
                    ));
                }
            };
            Ok((axis as usize, axis_faces(lower)?, axis_faces(upper)?))
        })
        .collect::<PyResult<_>>()?;
    let bounds: Vec<_> = faces
        .iter()
        .map(|(axis, lower, upper)| AxisBounds {
            axis: *axis,
            lower,
            upper,
        })
        .collect();
    let result = py
        .detach(|| photon_navigation::clip_axes(&rays, &bounds, k))
        .map_err(photon_err)?;
    interval_tuple(py, result)
}

/// `photon_navigation._layer_intervals` with validated bounds.
#[pyfunction]
fn photon_layer_intervals<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    layers: Vec<LayerInput>,
    width_ang: Option<f64>,
    height_ang: Option<f64>,
) -> PyResult<MatrixPair<'py>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let footprint = match (width_ang, height_ang) {
        (Some(w), Some(h)) => Some([w, h]),
        (Some(_), None) => return Err(PyAssertionError::new_err(())),
        (None, _) => None,
    };
    let layers = input_layers(layers);
    let result = py
        .detach(|| photon_navigation::layer_intervals(&rays, &layers, footprint))
        .map_err(photon_err)?;
    interval_tuple(py, result)
}

/// `photon_navigation.ray_layer_intervals`.
///
/// Validation: photon-channel-first-interaction
#[pyfunction(signature = (origins, directions, layers, *, width_ang=None, height_ang=None))]
fn photon_ray_layer_intervals<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    layers: Vec<LayerInput>,
    width_ang: Option<f64>,
    height_ang: Option<f64>,
) -> PyResult<MatrixPair<'py>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let layers = input_layers(layers);
    let result = py
        .detach(|| photon_navigation::ray_layer_intervals(&rays, &layers, width_ang, height_ang))
        .map_err(photon_err)?;
    interval_tuple(py, result)
}

/// `photon_navigation._box_intervals` for validated rays and boxes.
#[pyfunction]
fn photon_box_intervals<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    boxes: Vec<Py<PyAny>>,
) -> PyResult<MatrixPair<'py>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let boxes = input_boxes(py, &boxes)?;
    let result = py
        .detach(|| photon_navigation::box_intervals(&rays, &boxes))
        .map_err(photon_err)?;
    interval_tuple(py, result)
}

/// `photon_navigation.ray_box_intervals`.
///
/// Validation: photon-scene-navigation
#[pyfunction]
fn photon_ray_box_intervals<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    boxes: Vec<Py<PyAny>>,
) -> PyResult<MatrixPair<'py>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let boxes = input_boxes(py, &boxes)?;
    let result = py
        .detach(|| photon_navigation::ray_box_intervals(&rays, &boxes))
        .map_err(photon_err)?;
    interval_tuple(py, result)
}

const ARRAY_SHAPE: &str = "incompatible photon array shapes";

fn input_intervals(start: &FloatInput<'_>, end: &FloatInput<'_>) -> PyResult<Intervals> {
    let &[n, k] = start.shape() else {
        return Err(PyValueError::new_err(ARRAY_SHAPE));
    };
    if end.shape() != [n, k] {
        return Err(PyValueError::new_err(ARRAY_SHAPE));
    }
    Intervals::new(
        n,
        k,
        start.as_array().iter().copied().collect(),
        end.as_array().iter().copied().collect(),
    )
    .map_err(photon_err)
}

fn input_vector(array: &FloatInput<'_>, message: &str) -> PyResult<Vec<f64>> {
    if array.ndim() != 1 {
        return Err(PyValueError::new_err(message.to_owned()));
    }
    Ok(array.as_array().iter().copied().collect())
}

/// `photon_navigation._collision_distances`.
#[pyfunction]
fn photon_collision_distances<'py>(
    py: Python<'py>,
    start: FloatInput<'py>,
    end: FloatInput<'py>,
    mu: FloatInput<'py>,
    optical_depth: FloatInput<'py>,
) -> PyResult<CollisionColumns<'py>> {
    let intervals = input_intervals(&start, &end)?;
    if start.shape() != mu.shape() {
        return Err(PyValueError::new_err(ARRAY_SHAPE));
    }
    let mu: Vec<_> = mu.as_array().iter().copied().collect();
    let optical_depth = input_vector(&optical_depth, ARRAY_SHAPE)?;
    let (distance, layer) = py
        .detach(|| photon_navigation::collision_distances(&intervals, &mu, &optical_depth))
        .map_err(photon_err)?;
    Ok((distance.into_pyarray(py), layer.into_pyarray(py)))
}

struct OwnedCoefficients {
    rows: usize,
    columns: usize,
    values: Vec<f64>,
}

fn input_coefficients(rates: &[FloatInput<'_>]) -> PyResult<Vec<OwnedCoefficients>> {
    rates
        .iter()
        .map(|r| {
            let &[rows, columns] = r.shape() else {
                return Err(PyValueError::new_err(ARRAY_SHAPE));
            };
            Ok(OwnedCoefficients {
                rows,
                columns,
                values: r.as_array().iter().copied().collect(),
            })
        })
        .collect()
}

fn rate_views(rates: &[OwnedCoefficients]) -> Vec<Coefficients<'_>> {
    rates
        .iter()
        .map(|r| Coefficients {
            rows: r.rows,
            columns: r.columns,
            values: &r.values,
        })
        .collect()
}

fn first_interactions_dict(
    py: Python<'_>,
    result: FirstInteractions,
) -> PyResult<Bound<'_, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("distance_ang", result.distance.into_pyarray(py))?;
    output.set_item("layer", result.layer.into_pyarray(py))?;
    output.set_item("channel", result.channel.into_pyarray(py))?;
    output.set_item("element", result.element.into_pyarray(py))?;
    Ok(output)
}

const FLIGHT_SHAPE: &str = "energies must have shape (N,) and uniforms (N, 2)";

/// `photon_navigation._interval_first_interactions` from precomputed EPDL rates.
///
/// Validation: photon-scene-navigation
#[pyfunction]
fn photon_interval_first_interactions<'py>(
    py: Python<'py>,
    start: FloatInput<'py>,
    end: FloatInput<'py>,
    rates: Vec<FloatInput<'py>>,
    energies_ev: FloatInput<'py>,
    uniforms: FloatInput<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let intervals = input_intervals(&start, &end)?;
    let rates = input_coefficients(&rates)?;
    let energies = input_vector(&energies_ev, FLIGHT_SHAPE)?;
    let uniforms = rows(&uniforms, FLIGHT_SHAPE)?;
    let result = py
        .detach(|| {
            photon_navigation::interval_first_interactions(
                &intervals,
                &rate_views(&rates),
                &energies,
                &uniforms,
            )
        })
        .map_err(photon_err)?;
    first_interactions_dict(py, result)
}

/// `photon_navigation.photon_first_interactions` with EPDL rates already evaluated.
///
/// Validation: photon-channel-first-interaction
#[pyfunction(signature = (origins, directions, energies_ev, uniforms, layers, rates, *, width_ang=None, height_ang=None))]
#[allow(clippy::too_many_arguments)]
fn photon_photon_first_interactions<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    energies_ev: FloatInput<'py>,
    uniforms: FloatInput<'py>,
    layers: Vec<LayerInput>,
    rates: Vec<FloatInput<'py>>,
    width_ang: Option<f64>,
    height_ang: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let energies = input_vector(&energies_ev, FLIGHT_SHAPE)?;
    let uniforms = rows(&uniforms, FLIGHT_SHAPE)?;
    let layers = input_layers(layers);
    let rates = input_coefficients(&rates)?;
    let flights = Flights {
        rays,
        energies: &energies,
        uniforms: &uniforms,
    };
    let result = py
        .detach(|| {
            photon_navigation::photon_first_interactions(
                &flights,
                &layers,
                &rate_views(&rates),
                width_ang,
                height_ang,
            )
        })
        .map_err(photon_err)?;
    first_interactions_dict(py, result)
}

/// `photon_navigation.scene_first_interactions` with EPDL rates already evaluated.
///
/// Validation: photon-scene-navigation
#[pyfunction(signature = (origins, directions, energies_ev, uniforms, layers, boxes, rates, *, width_ang=None, height_ang=None))]
#[allow(clippy::too_many_arguments)]
fn photon_scene_first_interactions<'py>(
    py: Python<'py>,
    origins: FloatInput<'py>,
    directions: FloatInput<'py>,
    energies_ev: FloatInput<'py>,
    uniforms: FloatInput<'py>,
    layers: Vec<LayerInput>,
    boxes: Vec<Py<PyAny>>,
    rates: Vec<FloatInput<'py>>,
    width_ang: Option<f64>,
    height_ang: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let origins = ray_rows(&origins)?;
    let directions = ray_rows(&directions)?;
    let rays = Rays::new(&origins, &directions).map_err(photon_err)?;
    let energies = input_vector(&energies_ev, FLIGHT_SHAPE)?;
    let uniforms = rows(&uniforms, FLIGHT_SHAPE)?;
    let layers = input_layers(layers);
    let boxes = input_boxes(py, &boxes)?;
    let rates = input_coefficients(&rates)?;
    let flights = Flights {
        rays,
        energies: &energies,
        uniforms: &uniforms,
    };
    let result = py
        .detach(|| {
            photon_navigation::scene_first_interactions(
                &flights,
                &layers,
                &boxes,
                &rate_views(&rates),
                width_ang,
                height_ang,
            )
        })
        .map_err(photon_err)?;
    first_interactions_dict(py, result)
}

type PackedTransition = (Vacancy, String, usize, Vec<i64>, f64);
type BudgetTuple = (f64, f64, f64, f64, f64);
type PackedCascade = (Vec<PackedTransition>, Vec<Vacancy>, BudgetTuple, usize);
type PhotoelectricTuple<'py> = (i64, f64, Bound<'py, PyArray1<f64>>, PackedCascade, usize);

fn relaxation_err(error: RelaxationError) -> PyErr {
    match error {
        RelaxationError::Photon(error) => photon_err(error),
        RelaxationError::MissingBinding(shell) => PyKeyError::new_err(shell),
        RelaxationError::SumOverflow => PyOverflowError::new_err("intermediate overflow in fsum"),
    }
}

fn photoelectric_err(error: PhotoelectricError) -> PyErr {
    match error {
        PhotoelectricError::Sampling(error) => relaxation_err(error),
        PhotoelectricError::SauterPowerOverflow => {
            PyOverflowError::new_err("Sauter gamma squared overflowed")
        }
    }
}

fn shell_column<T: numpy::Element + Clone + 'static>(
    shell: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Vec<T>> {
    let array = shell.getattr(name)?.extract::<PyReadonlyArray1<'_, T>>()?;
    Ok(array.as_array().iter().cloned().collect())
}

fn input_shell(shell: &Bound<'_, PyAny>) -> PyResult<Shell> {
    let r_final = shell_column::<i64>(shell, "radiative_final")?;
    let r_energy = shell_column::<f64>(shell, "radiative_energy_eV")?;
    let r_prob = shell_column::<f64>(shell, "radiative_probability")?;
    let a_first = shell_column::<i64>(shell, "auger_first")?;
    let a_second = shell_column::<i64>(shell, "auger_second")?;
    let a_energy = shell_column::<f64>(shell, "auger_energy_eV")?;
    let a_prob = shell_column::<f64>(shell, "auger_probability")?;
    check_lengths(&[
        ("radiative_final", r_final.len()),
        ("radiative_energy_eV", r_energy.len()),
        ("radiative_probability", r_prob.len()),
    ])?;
    check_lengths(&[
        ("auger_first", a_first.len()),
        ("auger_second", a_second.len()),
        ("auger_energy_eV", a_energy.len()),
        ("auger_probability", a_prob.len()),
    ])?;
    let radiative = r_final
        .into_iter()
        .zip(r_energy)
        .zip(r_prob)
        .map(|((daughter, energy_ev), probability)| Branch {
            daughters: Daughters::Radiative(daughter),
            energy_ev,
            probability,
        })
        .collect();
    let auger = a_first
        .into_iter()
        .zip(a_second)
        .zip(a_energy)
        .zip(a_prob)
        .map(|(((first, second), energy_ev), probability)| Branch {
            daughters: Daughters::Auger(first, second),
            energy_ev,
            probability,
        })
        .collect();
    Ok(Shell {
        designator: shell.getattr("shell_designator")?.extract()?,
        binding_ev: shell.getattr("binding_energy_eV")?.extract()?,
        radiative,
        auger,
    })
}

fn input_shells(relaxation: &Bound<'_, PyAny>) -> PyResult<Vec<Shell>> {
    relaxation
        .getattr("subshells")?
        .try_iter()?
        .map(|shell| input_shell(&shell?))
        .collect()
}

fn pack_transition(transition: Transition) -> PackedTransition {
    let (kind, daughters) = match transition.daughters {
        Daughters::Radiative(d) => ("photon", vec![d]),
        Daughters::Auger(a, b) => ("electron", vec![a, b]),
    };
    (
        transition.vacancy,
        kind.to_owned(),
        transition.index,
        daughters,
        transition.energy_ev,
    )
}

fn unpack_transition(
    (vacancy, kind, index, daughters, energy_ev): PackedTransition,
) -> PyResult<Transition> {
    let daughters = match (kind.as_str(), daughters.as_slice()) {
        ("photon", &[d]) => Daughters::Radiative(d),
        ("electron", &[a, b]) => Daughters::Auger(a, b),
        _ => {
            return Err(PyValueError::new_err(
                "expected one radiative or two Auger daughters",
            ));
        }
    };
    Ok(Transition {
        vacancy,
        index,
        daughters,
        energy_ev,
    })
}

fn pack_budget([primary, photon, electron, terminal, defect]: EnergyBudget) -> BudgetTuple {
    (primary, photon, electron, terminal, defect)
}

fn pack_cascade(cascade: Cascade) -> PackedCascade {
    let draws_used = cascade.transitions.len();
    (
        cascade
            .transitions
            .into_iter()
            .map(pack_transition)
            .collect(),
        cascade.terminal,
        pack_budget(cascade.budget),
        draws_used,
    )
}

/// `relaxation._sample_transition` using an array-backed EADL subshell.
///
/// Validation: eadl-sampled-relaxation
#[pyfunction]
fn photon_sample_transition(
    shell: &Bound<'_, PyAny>,
    draw: f64,
    vacancy: Vacancy,
) -> PyResult<PackedTransition> {
    let shell = input_shell(shell)?;
    relaxation::sample_transition(&shell, draw, vacancy)
        .map(pack_transition)
        .map_err(photon_err)
}

/// `relaxation._sampled_energy_budget` from packed transitions and terminal holes.
///
/// Validation: eadl-sampled-relaxation
#[pyfunction]
fn photon_sampled_energy_budget(
    py: Python<'_>,
    binding: HashMap<i64, f64>,
    primary: i64,
    transitions: Vec<PackedTransition>,
    terminal: Vec<Vacancy>,
) -> PyResult<BudgetTuple> {
    let transitions = transitions
        .into_iter()
        .map(unpack_transition)
        .collect::<PyResult<Vec<_>>>()?;
    py.detach(|| relaxation::sampled_energy_budget(&binding, primary, &transitions, &terminal))
        .map(pack_budget)
        .map_err(relaxation_err)
}

/// `relaxation.sample_relaxation_cascade` using a Python-built EADL table.
///
/// Validation: eadl-sampled-relaxation
#[pyfunction]
fn photon_sample_relaxation_cascade(
    py: Python<'_>,
    relaxation: &Bound<'_, PyAny>,
    primary_designator: i64,
    cutoff_ev: f64,
    uniforms: PyReadonlyArray1<'_, f64>,
) -> PyResult<PackedCascade> {
    let shells = input_shells(relaxation)?;
    let uniforms = owned("uniforms", &uniforms)?;
    py.detach(|| {
        relaxation::sample_relaxation_cascade(&shells, primary_designator, cutoff_ev, &uniforms)
    })
    .map(pack_cascade)
    .map_err(relaxation_err)
}

/// `photoelectric._sauter_delta` and its draw count.
///
/// Validation: photon-photoelectric-sampling
#[pyfunction]
fn photon_sauter_delta(
    kinetic_ev: f64,
    uniforms: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, usize)> {
    let uniforms = contiguous("uniforms", &uniforms)?;
    photoelectric::sauter_delta(kinetic_ev, uniforms).map_err(photoelectric_err)
}

/// `photoelectric.sample_photoelectric` with the EPDL subshell data passed in.
///
/// Validation: photon-photoelectric-sampling
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn photon_sample_photoelectric<'py>(
    py: Python<'py>,
    atomic_number: i64,
    energy_ev: f64,
    direction: FloatInput<'py>,
    relaxation: &Bound<'py, PyAny>,
    cutoff_ev: f64,
    uniforms: PyReadonlyArray1<'py, f64>,
    designators: PyReadonlyArray1<'py, i64>,
    rates: PyReadonlyArray1<'py, f64>,
    epdl_bindings: Vec<(i64, f64)>,
) -> PyResult<PhotoelectricTuple<'py>> {
    let direction = vector::<3>(
        &direction,
        "incident direction must have shape (3,) and be finite",
    )?;
    let relaxation_atomic_number = relaxation.getattr("atomic_number")?.extract()?;
    let shells = input_shells(relaxation)?;
    let uniforms = owned("uniforms", &uniforms)?;
    let designators = contiguous("designators", &designators)?;
    let rates = contiguous("rates", &rates)?;
    check_lengths(&[("designators", designators.len()), ("rates", rates.len())])?;
    let rates: Vec<_> = designators
        .iter()
        .copied()
        .zip(rates.iter().copied())
        .collect();
    let tables = PhotoelectricTables {
        atomic_number,
        relaxation_atomic_number,
        shells: &shells,
        rates: &rates,
        epdl_bindings: &epdl_bindings,
    };
    let event = py
        .detach(|| {
            photoelectric::sample_photoelectric(
                &tables, energy_ev, &direction, cutoff_ev, &uniforms,
            )
        })
        .map_err(photoelectric_err)?;
    let direction = event.direction.to_vec().into_pyarray(py);
    set_readonly(&direction)?;
    Ok((
        event.designator,
        event.energy_ev,
        direction,
        pack_cascade(event.cascade),
        event.draws_used,
    ))
}
