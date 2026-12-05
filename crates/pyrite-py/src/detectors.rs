//! Bindings of the EDS detector-response numerics
//! (`pyrite/detectors/response.py`, plus the array-numeric parts of
//! `pyrite/detectors/_si_sensor.py` and `pyrite/detectors/_tabulated.py`),
//! ported bit for bit by the `pyrite-detectors` crate.
//!
//! One function per Python function, named `detectors_` plus the Python name
//! without its leading underscore, plus the `_si_sensor` module constants.
//! The Henke attenuation lookups stay in Python: `detectors_detector_efficiency`
//! takes the per-element `mu` arrays that `_mu_total_inv_ang([(el, n_f)], E)`
//! returns, in the Python order C, H, N, O, Al. Arrays must be C-contiguous
//! with the expected dtype, else a `ValueError` naming the argument. Errors
//! map to the exception type the Python twin raises (`ValueError`,
//! `OverflowError`, `IndexError`, `MemoryError`).

// Python-facing argument names keep their `eV` casing (`fwhm_eV`, `e_grid_eV`).
#![allow(non_snake_case)]

use numpy::ndarray::ArrayD;
use numpy::{
    IntoPyArray, PyArray1, PyArrayDyn, PyReadonlyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use pyrite_detectors::DetectorError;
use pyrite_detectors::response::{self, DEFAULT_UNIFORM_RTOL};
use pyrite_detectors::si_sensor;
use pyrite_detectors::tabulated;

use crate::common::{contiguous, flat};

/// Map a kernel error to the exception the Python twin raises.
fn detectors_err(err: DetectorError) -> PyErr {
    match err {
        DetectorError::RadiusInfinite => PyOverflowError::new_err(err.message()),
        DetectorError::KernelTooLarge => PyMemoryError::new_err(err.message()),
        DetectorError::GridIndexOutOfBounds { .. } => PyIndexError::new_err(err.message()),
        _ => PyValueError::new_err(err.message()),
    }
}

/// An owned copy of a C-contiguous dynamically-shaped array, with its shape.
fn owned_dyn(name: &str, array: &PyReadonlyArrayDyn<'_, f64>) -> PyResult<(Vec<usize>, Vec<f64>)> {
    let shape = array.shape().to_vec();
    Ok((shape, flat(name, array)?.to_vec()))
}

/// Python's `str(tuple_of_ints)`, for the shape-carrying error messages.
fn tuple_repr(shape: &[usize]) -> String {
    if shape.len() == 1 {
        format!("({},)", shape[0])
    } else {
        let items: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        format!("({})", items.join(", "))
    }
}

/// Build a `PyArrayDyn` from a shape and flat values.
fn dyn_array<'py>(
    py: Python<'py>,
    shape: Vec<usize>,
    values: Vec<f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    Ok(ArrayD::from_shape_vec(shape, values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

/// The `(blurred, outside)` pair of one `convolve_detector` call.
type ConvolveOut = (Vec<f64>, Option<(Vec<f64>, Vec<f64>)>);

/// The `(edges, widths)` pair of `node_bin_edges_and_widths`.
type EdgesWidths<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// `detector_efficiency(E_eV, polymer_nm=300.0, al_nm=40.0, grid_open=0.78)`
/// with the Henke `mu` arrays of `_mu_total_inv_ang([(el, n_f)], E)` passed in
/// (`mu_c`, `mu_h`, `mu_n`, `mu_o`, `mu_al`, all shaped like `e_eV`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (e_eV, mu_c, mu_h, mu_n, mu_o, mu_al, polymer_nm = 300.0, al_nm = 40.0, grid_open = 0.78))]
fn detectors_detector_efficiency<'py>(
    py: Python<'py>,
    e_eV: PyReadonlyArrayDyn<'py, f64>,
    mu_c: PyReadonlyArrayDyn<'py, f64>,
    mu_h: PyReadonlyArrayDyn<'py, f64>,
    mu_n: PyReadonlyArrayDyn<'py, f64>,
    mu_o: PyReadonlyArrayDyn<'py, f64>,
    mu_al: PyReadonlyArrayDyn<'py, f64>,
    polymer_nm: f64,
    al_nm: f64,
    grid_open: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (shape, _e) = owned_dyn("e_eV", &e_eV)?;
    let (_s, mu_c) = owned_dyn("mu_c", &mu_c)?;
    let (_s, mu_h) = owned_dyn("mu_h", &mu_h)?;
    let (_s, mu_n) = owned_dyn("mu_n", &mu_n)?;
    let (_s, mu_o) = owned_dyn("mu_o", &mu_o)?;
    let (_s, mu_al) = owned_dyn("mu_al", &mu_al)?;
    let size: usize = shape.iter().product();
    for (name, v) in [
        ("mu_c", &mu_c),
        ("mu_h", &mu_h),
        ("mu_n", &mu_n),
        ("mu_o", &mu_o),
        ("mu_al", &mu_al),
    ] {
        if v.len() != size {
            return Err(PyValueError::new_err(format!(
                "{name} has {len} values, but e_eV has {size}",
                len = v.len()
            )));
        }
    }
    let out = py.detach(move || {
        response::detector_efficiency(
            &mu_c, &mu_h, &mu_n, &mu_o, &mu_al, polymer_nm, al_nm, grid_open,
        )
    });
    dyn_array(py, shape, out)
}

/// `scipy.ndimage.gaussian_filter1d(values, sigma, mode="constant", cval=0.0)`
/// along the last axis (order 0, truncate 4.0, the path
/// `convolve_detector`'s uniform branch takes).
#[pyfunction]
fn detectors_gaussian_filter1d<'py>(
    py: Python<'py>,
    values: PyReadonlyArrayDyn<'py, f64>,
    sigma: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (shape, flat_values) = owned_dyn("values", &values)?;
    let n = *shape.last().unwrap_or(&0);
    if n == 0 || flat_values.len() % n != 0 {
        return Err(PyValueError::new_err(format!(
            "values last dimension must divide its size ({})",
            flat_values.len()
        )));
    }
    let rows = flat_values.len() / n;
    let out = py
        .detach(move || {
            let radius = response::gaussian_radius(sigma)?;
            let kernel = response::gaussian_kernel1d(sigma, radius)?;
            let mut out = Vec::with_capacity(flat_values.len());
            for r in 0..rows {
                out.extend(response::correlate1d_constant(
                    &flat_values[r * n..(r + 1) * n],
                    &kernel,
                ));
            }
            Ok(out)
        })
        .map_err(detectors_err)?;
    dyn_array(py, shape, out)
}

/// `convolve_detector(E_grid_eV, spec, fwhm_eV, return_outside=False)`:
/// `blurred`, or `(blurred, (below, above))` with `return_outside` (floats
/// for a 1-D `spec`, arrays over the leading dimensions otherwise).
#[pyfunction]
#[pyo3(signature = (e_grid_eV, spec, fwhm_eV, return_outside = false))]
fn detectors_convolve_detector<'py>(
    py: Python<'py>,
    e_grid_eV: PyReadonlyArray1<'py, f64>,
    spec: PyReadonlyArrayDyn<'py, f64>,
    fwhm_eV: f64,
    return_outside: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    let (shape, values) = owned_dyn("spec", &spec)?;
    let n = e.len();
    let last = *shape.last().unwrap_or(&0);
    if last != n {
        return Err(PyValueError::new_err(
            DetectorError::SpecShapeMismatch {
                spec_last: last,
                grid: n,
            }
            .message(),
        ));
    }
    let rows = values.len().checked_div(n).unwrap_or(0);
    let leading: Vec<usize> = shape[..shape.len().saturating_sub(1)].to_vec();
    let out = py.detach(move || -> PyResult<ConvolveOut> {
        let blurred =
            response::convolve_detector_flat(&e, &values, rows, fwhm_eV).map_err(detectors_err)?;
        let outside = if return_outside {
            let sigma_eV = response::sigma_from_fwhm(fwhm_eV);
            Some(
                response::gaussian_outside_mass(&e, &values, rows, sigma_eV)
                    .map_err(detectors_err)?,
            )
        } else {
            None
        };
        Ok((blurred, outside))
    })?;
    let (blurred, outside) = out;
    let one_d = shape.len() == 1;
    let blurred = dyn_array(py, shape, blurred)?.into_any();
    if let Some((below, above)) = outside {
        let below = if one_d {
            below[0].into_pyobject(py)?.into_any()
        } else {
            dyn_array(py, leading.clone(), below)?.into_any()
        };
        let above = if one_d {
            above[0].into_pyobject(py)?.into_any()
        } else {
            dyn_array(py, leading, above)?.into_any()
        };
        let outside = PyTuple::new(py, [below, above])?.into_any();
        Ok(PyTuple::new(py, [blurred, outside])?.into_any())
    } else {
        Ok(blurred)
    }
}

/// `_gaussian_outside_mass(E_grid_eV, values, sigma_eV)`: `(below, above)`,
/// floats for a 1-D `values`, arrays over the leading dimensions otherwise.
#[pyfunction]
fn detectors_gaussian_outside_mass<'py>(
    py: Python<'py>,
    e_grid_eV: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArrayDyn<'py, f64>,
    sigma_eV: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    let (shape, flat_values) = owned_dyn("values", &values)?;
    let n = e.len();
    let last = *shape.last().unwrap_or(&0);
    if last != n {
        return Err(PyValueError::new_err(
            DetectorError::SpecShapeMismatch {
                spec_last: last,
                grid: n,
            }
            .message(),
        ));
    }
    let rows = flat_values.len().checked_div(n).unwrap_or(0);
    let leading: Vec<usize> = shape[..shape.len().saturating_sub(1)].to_vec();
    let one_d = shape.len() == 1;
    let (below, above) = py
        .detach(move || response::gaussian_outside_mass(&e, &flat_values, rows, sigma_eV))
        .map_err(detectors_err)?;
    let below = if one_d {
        below[0].into_pyobject(py)?.into_any()
    } else {
        dyn_array(py, leading.clone(), below)?.into_any()
    };
    let above = if one_d {
        above[0].into_pyobject(py)?.into_any()
    } else {
        dyn_array(py, leading, above)?.into_any()
    };
    Ok((below, above))
}

/// `pyrite._grid_semantics.node_bin_edges_and_widths(E_grid_eV)`:
/// `(edges, widths)`.
#[pyfunction]
fn detectors_node_bin_edges_and_widths<'py>(
    py: Python<'py>,
    e_grid_eV: PyReadonlyArray1<'py, f64>,
) -> PyResult<EdgesWidths<'py>> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    let (edges, widths) = py
        .detach(move || response::node_bin_edges_and_widths(&e))
        .map_err(detectors_err)?;
    Ok((edges.into_pyarray(py), widths.into_pyarray(py)))
}

/// `pyrite._grid_semantics.spacing_spread(E_grid_eV)`.
#[pyfunction]
fn detectors_spacing_spread(py: Python<'_>, e_grid_eV: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    Ok(py.detach(move || response::spacing_spread(&e)))
}

/// `pyrite._grid_semantics.is_uniform_grid(E_grid_eV, rtol=1e-9)`.
#[pyfunction]
#[pyo3(signature = (e_grid_eV, rtol = DEFAULT_UNIFORM_RTOL))]
fn detectors_is_uniform_grid(
    py: Python<'_>,
    e_grid_eV: PyReadonlyArray1<'_, f64>,
    rtol: f64,
) -> PyResult<bool> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    Ok(py.detach(move || response::is_uniform_grid(&e, rtol)))
}

/// `pyrite.detectors._si_sensor.prep_spectrum(spec, E_grid_eV, module_name)`:
/// NaN/inf samples become zero flux; a shape mismatch raises with the
/// module pointer.
#[pyfunction]
fn detectors_prep_spectrum<'py>(
    py: Python<'py>,
    spec: PyReadonlyArrayDyn<'py, f64>,
    e_grid_eV: PyReadonlyArray1<'py, f64>,
    module_name: String,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (shape, mut values) = owned_dyn("spec", &spec)?;
    let e_shape = e_grid_eV.shape().to_vec();
    let _e = contiguous("e_grid_eV", &e_grid_eV)?;
    if shape != e_shape {
        return Err(PyValueError::new_err(format!(
            "spec length {} != response grid {}. Build a matching response with \
             {module_name}.get_response(E_grid, ...).",
            tuple_repr(&shape),
            tuple_repr(&e_shape)
        )));
    }
    let out = py.detach(move || {
        si_sensor::prep_spectrum_in_place(&mut values);
        values
    });
    dyn_array(py, shape, out)
}

/// The `expected` counts of `pyrite.detectors._si_sensor.poisson_core`:
/// `np.clip(detected_per_s * widths * time_s, 0.0, None)` (the Poisson draw
/// itself stays with the caller's RNG).
#[pyfunction]
fn detectors_poisson_expected<'py>(
    py: Python<'py>,
    e_grid_eV: PyReadonlyArray1<'py, f64>,
    detected_per_s: PyReadonlyArrayDyn<'py, f64>,
    time_s: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let e = contiguous("e_grid_eV", &e_grid_eV)?.to_vec();
    let (d_shape, density) = owned_dyn("detected_per_s", &detected_per_s)?;
    let e_shape = vec![e.len()];
    if d_shape != e_shape {
        return Err(PyValueError::new_err(format!(
            "detected density shape {} != energy grid {}",
            tuple_repr(&d_shape),
            tuple_repr(&e_shape)
        )));
    }
    let out = py
        .detach(move || si_sensor::poisson_expected(&e, &density, time_s))
        .map_err(detectors_err)?;
    Ok(out.into_pyarray(py))
}

/// `TabulatedEfficiency.__call__`: `np.interp(E_eV, energy_eV, value,
/// left=0.0, right=0.0)`.
#[pyfunction]
fn detectors_tabulated_call<'py>(
    py: Python<'py>,
    e_eV: PyReadonlyArrayDyn<'py, f64>,
    energy_eV: PyReadonlyArray1<'py, f64>,
    value: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let (shape, queries) = owned_dyn("e_eV", &e_eV)?;
    let nodes = contiguous("energy_eV", &energy_eV)?.to_vec();
    let values = contiguous("value", &value)?.to_vec();
    if nodes.len() != values.len() {
        return Err(PyValueError::new_err(
            "energy_eV and value must have the same length".to_string(),
        ));
    }
    let out = py.detach(move || {
        queries
            .iter()
            .map(|&q| tabulated::tabulated_call(q, &nodes, &values))
            .collect::<Vec<f64>>()
    });
    dyn_array(py, shape, out)
}

/// `TabulatedEfficiency.covers(E_eV)`: `(E >= low) & (E <= high)` with the
/// band of the tabulated curve.
#[pyfunction]
fn detectors_tabulated_covers<'py>(
    py: Python<'py>,
    e_eV: PyReadonlyArrayDyn<'py, f64>,
    low: f64,
    high: f64,
) -> PyResult<Bound<'py, PyArrayDyn<bool>>> {
    let (shape, queries) = owned_dyn("e_eV", &e_eV)?;
    let out = py.detach(move || {
        queries
            .iter()
            .map(|&q| tabulated::tabulated_covers(q, low, high))
            .collect::<Vec<bool>>()
    });
    Ok(ArrayD::from_shape_vec(shape, out)
        .map_err(|err| PyValueError::new_err(err.to_string()))?
        .into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("detectors_W_EHP_EV", si_sensor::W_EHP_EV)?;
    m.add("detectors_FANO_SI", si_sensor::FANO_SI)?;
    m.add("detectors_SI_DENSITY_G_CM3", si_sensor::SI_DENSITY_G_CM3)?;
    m.add("detectors_SI_A", si_sensor::SI_A)?;
    m.add("detectors_SI_N_PER_ANG3", si_sensor::SI_N_PER_ANG3)?;
    m.add_function(wrap_pyfunction!(detectors_detector_efficiency, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_gaussian_filter1d, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_convolve_detector, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_gaussian_outside_mass, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_node_bin_edges_and_widths, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_spacing_spread, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_is_uniform_grid, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_prep_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_poisson_expected, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_tabulated_call, m)?)?;
    m.add_function(wrap_pyfunction!(detectors_tabulated_covers, m)?)?;
    Ok(())
}
