//! Bindings of the radiative family: `dielectric_radiative.py`, `_jit_radiative.py`,
//! `_jit_moment_lookup.py`, `radiative_moments.py`.
//!
//! One function per Numba kernel, named `radiative_` plus the Numba name without
//! its leading underscore. Packed tuples are flattened into their arrays and
//! scalars as separate arguments, in tuple order; `element_rates` is written
//! in place, as Numba does.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadonlyArray4, PyReadwriteArray1, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::dielectric_radiative;
use pyrite_transport::moment_lookup;
use pyrite_transport::radiative::{self, PackedShapes, RadiativeError};
use pyrite_transport::radiative_moments;

use crate::common::{flat, matrix, owned};

/// The flattened packed layer tables of `pack_radiative_layer_tables`, without
/// the number densities (which `_sample_hard_photon` does not take). The
/// buffers are owned copies of the Python arrays, so the GIL can be released
/// while the kernels run.
struct Packed {
    n_elements: Vec<i32>,
    n_incident: Vec<i32>,
    atomic_number: Vec<i32>,
    incident: Vec<f64>,
    nominal: Vec<f64>,
    top: Vec<f64>,
    sdcs: Vec<f64>,
    shapes: PackedShapes,
    n_layers: usize,
}

/// Validate and flatten the seven packed table arguments shared by every
/// layer-level kernel.
#[allow(clippy::too_many_arguments)]
fn packed(
    nel: &PyReadonlyArray1<'_, i32>,
    nt: &PyReadonlyArray2<'_, i32>,
    z: &PyReadonlyArray2<'_, i32>,
    incident: &PyReadonlyArray3<'_, f64>,
    nominal: &PyReadonlyArray3<'_, f64>,
    top: &PyReadonlyArray3<'_, f64>,
    chi: &PyReadonlyArray4<'_, f64>,
) -> PyResult<Packed> {
    let nel_shape = nel.shape();
    let nt_shape = nt.shape();
    let z_shape = z.shape();
    let incident_shape = incident.shape();
    let nominal_shape = nominal.shape();
    let top_shape = top.shape();
    let chi_shape = chi.shape();
    let n_elements = owned("nel", nel)?;
    let n_incident = owned("nt", nt)?;
    let atomic_number = owned("z", z)?;
    let incident = owned("incident", incident)?;
    let nominal = owned("nominal", nominal)?;
    let top = owned("top", top)?;
    let sdcs = owned("chi", chi)?;
    let n_layers = nel_shape[0];
    if n_layers == 0 {
        return Err(PyValueError::new_err("nel must hold at least one layer"));
    }
    let max_elements = nt_shape[1];
    if z_shape != [n_layers, max_elements]
        || n_incident.len() != n_layers * max_elements
        || atomic_number.len() != n_layers * max_elements
    {
        return Err(PyValueError::new_err(
            "nt and z must be (n_layers, max_elements) tables",
        ));
    }
    let max_incident = incident_shape[2];
    if top_shape != [n_layers, max_elements, max_incident]
        || incident.len() != n_layers * max_elements * max_incident
        || top.len() != n_layers * max_elements * max_incident
    {
        return Err(PyValueError::new_err(
            "incident and top must be (n_layers, max_elements, max_incident) tables",
        ));
    }
    let n_reduced = nominal_shape[2];
    if nominal.len() != n_layers * max_elements * n_reduced {
        return Err(PyValueError::new_err(
            "nominal must be a (n_layers, max_elements, n_reduced) table",
        ));
    }
    if chi_shape != [n_layers, max_elements, max_incident, n_reduced]
        || sdcs.len() != n_layers * max_elements * max_incident * n_reduced
    {
        return Err(PyValueError::new_err(
            "chi must be a (n_layers, max_elements, max_incident, n_reduced) table",
        ));
    }
    Ok(Packed {
        n_elements,
        n_incident,
        atomic_number,
        incident,
        nominal,
        top,
        sdcs,
        shapes: PackedShapes {
            max_elements,
            max_incident,
            n_reduced,
        },
        n_layers,
    })
}

/// The number-density table of the packed tables, validated against `Packed`.
fn density_owned(density_cm3: &PyReadonlyArray2<'_, f64>, p: &Packed) -> PyResult<Vec<f64>> {
    let density = owned("density_cm3", density_cm3)?;
    if density_cm3.shape() != [p.n_layers, p.shapes.max_elements]
        || density.len() != p.n_layers * p.shapes.max_elements
    {
        return Err(PyValueError::new_err(
            "density_cm3 must be a (n_layers, max_elements) table",
        ));
    }
    Ok(density)
}

/// A Numba `layer` index: negative values wrap as Python indexing, out-of-range
/// values raise instead of reading out of bounds.
fn layer_index(layer: i64, n_layers: usize) -> PyResult<usize> {
    let n = n_layers as i64;
    let mut index = layer;
    if index < 0 {
        index += n;
    }
    if index < 0 || index >= n {
        return Err(PyValueError::new_err(format!(
            "layer {layer} out of range for {n_layers} layers"
        )));
    }
    Ok(index as usize)
}

/// The writable `element_rates` scratch, checked against the layer's element count.
fn rates_scratch<'a>(
    element_rates: &'a mut PyReadwriteArray1<'_, f64>,
    count: usize,
) -> PyResult<&'a mut [f64]> {
    let rates = element_rates
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("element_rates must be a C-contiguous 1-D array"))?;
    if rates.len() < count {
        return Err(PyValueError::new_err(format!(
            "element_rates has length {}, but the layer has {count} elements",
            rates.len()
        )));
    }
    Ok(rates)
}

/// Map the kernel error to the Numba twin's `ValueError` message.
fn radiative_err(err: RadiativeError) -> PyErr {
    PyValueError::new_err(err.message())
}

/// `dielectric_radiative.dielectric_scale_eV`: gamma*Ep in eV.
#[pyfunction]
#[pyo3(name = "radiative_dielectric_scale_ev")]
fn dielectric_scale_ev(kinetic_ev: f64, plasma_energy_ev: f64) -> f64 {
    dielectric_radiative::dielectric_scale_ev(kinetic_ev, plasma_energy_ev)
}

/// `dielectric_radiative.dielectric_cell_moments`: analytic suppressed cell moments.
#[pyfunction]
#[pyo3(name = "radiative_dielectric_cell_moments")]
fn dielectric_cell_moments(
    left: f64,
    right: f64,
    chi_left: f64,
    chi_right: f64,
    scale_ev: f64,
) -> (f64, f64) {
    dielectric_radiative::dielectric_cell_moments(left, right, chi_left, chi_right, scale_ev)
}

/// `_jit_radiative._incident_row`: `(row, fraction)` of `energy_ev` on the keV grid.
#[pyfunction]
#[pyo3(name = "radiative_incident_row")]
fn incident_row(incident_kev: PyReadonlyArray1<'_, f64>, energy_ev: f64) -> PyResult<(i64, f64)> {
    let grid = flat("incident_kev", &incident_kev)?;
    if grid.len() < 2 {
        return Err(PyValueError::new_err(
            "incident_kev must hold at least two energies",
        ));
    }
    Ok(radiative::incident_row(grid, energy_ev))
}

/// `_jit_radiative._scaled_sdcs_at`: bilinear scaled SDCS at a reduced energy.
#[pyfunction]
#[pyo3(name = "radiative_scaled_sdcs_at")]
fn scaled_sdcs_at(
    reduced: f64,
    row: i64,
    fraction: f64,
    nominal: PyReadonlyArray1<'_, f64>,
    top: PyReadonlyArray1<'_, f64>,
    scaled_sdcs: PyReadonlyArray2<'_, f64>,
) -> PyResult<f64> {
    let nominal = flat("nominal", &nominal)?;
    let top = flat("top", &top)?;
    let sdcs = flat("scaled_sdcs", &scaled_sdcs)?;
    if nominal.len() < 2 {
        return Err(PyValueError::new_err(
            "nominal must hold at least two nodes",
        ));
    }
    let rows = scaled_sdcs.shape()[0];
    if scaled_sdcs.shape()[1] != nominal.len() || sdcs.len() != rows * nominal.len() {
        return Err(PyValueError::new_err(
            "scaled_sdcs must have one column per nominal node",
        ));
    }
    if row < 0 || row as usize + 1 >= rows || top.len() <= row as usize + 1 {
        return Err(PyValueError::new_err(
            "row exceeds the scaled_sdcs or top rows",
        ));
    }
    Ok(radiative::scaled_sdcs_at(
        reduced, row, fraction, nominal, top, sdcs,
    ))
}

/// `_jit_radiative._photon_nodes`: sorted unique photon-energy nodes in eV.
#[pyfunction]
#[pyo3(name = "radiative_photon_nodes")]
fn photon_nodes<'py>(
    py: Python<'py>,
    energy_ev: f64,
    cutoff_ev: f64,
    row: i64,
    nominal: PyReadonlyArray1<'py, f64>,
    top: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nominal = flat("nominal", &nominal)?;
    let top = flat("top", &top)?;
    if nominal.len() < 2 {
        return Err(PyValueError::new_err(
            "nominal must hold at least two nodes",
        ));
    }
    if row < 0 || top.len() < row as usize + 2 {
        return Err(PyValueError::new_err("row exceeds the top rows"));
    }
    let nodes = radiative::photon_nodes(energy_ev, cutoff_ev, row, nominal, top);
    Ok(nodes.into_pyarray(py))
}

/// `_jit_radiative._linear_cell`: exact moments of a linear chi cell.
#[pyfunction]
#[pyo3(name = "radiative_linear_cell")]
fn linear_cell(left: f64, right: f64, chi_left: f64, chi_right: f64) -> (f64, f64) {
    radiative::linear_cell(left, right, chi_left, chi_right)
}

/// The four flattened per-element tables of the scalar kernels.
type ElementTables<'a> = (&'a [f64], &'a [f64], &'a [f64], &'a [f64]);

/// Shared table checks of the per-element scalar kernels.
fn element_tables<'a>(
    incident_kev: &'a PyReadonlyArray1<'a, f64>,
    nominal: &'a PyReadonlyArray1<'a, f64>,
    top: &'a PyReadonlyArray1<'a, f64>,
    scaled_sdcs: &'a PyReadonlyArray2<'a, f64>,
) -> PyResult<ElementTables<'a>> {
    let incident = flat("incident_kev", incident_kev)?;
    let nominal = flat("nominal", nominal)?;
    let top = flat("top", top)?;
    let sdcs = flat("scaled_sdcs", scaled_sdcs)?;
    if incident.len() < 2 {
        return Err(PyValueError::new_err(
            "incident_kev must hold at least two energies",
        ));
    }
    if top.len() != incident.len() {
        return Err(PyValueError::new_err(
            "top must have one entry per incident_kev row",
        ));
    }
    if scaled_sdcs.shape() != [incident.len(), nominal.len()] {
        return Err(PyValueError::new_err(
            "scaled_sdcs must have shape (incident_kev.size, nominal.size)",
        ));
    }
    Ok((incident, nominal, top, sdcs))
}

/// `_jit_radiative.radiative_moments_scalar`: (soft first, hard zeroth, hard first).
#[pyfunction]
#[pyo3(name = "radiative_radiative_moments_scalar")]
#[pyo3(signature = (incident_kev, nominal, top, scaled_sdcs, atomic_number, energy_ev, cutoff_ev, plasma_energy_ev = 0.0))]
#[allow(clippy::too_many_arguments)]
fn radiative_moments_scalar(
    incident_kev: PyReadonlyArray1<'_, f64>,
    nominal: PyReadonlyArray1<'_, f64>,
    top: PyReadonlyArray1<'_, f64>,
    scaled_sdcs: PyReadonlyArray2<'_, f64>,
    atomic_number: f64,
    energy_ev: f64,
    cutoff_ev: f64,
    plasma_energy_ev: f64,
) -> PyResult<(f64, f64, f64)> {
    let (incident, nominal, top, sdcs) =
        element_tables(&incident_kev, &nominal, &top, &scaled_sdcs)?;
    Ok(radiative::radiative_moments_scalar(
        incident,
        nominal,
        top,
        sdcs,
        atomic_number,
        energy_ev,
        cutoff_ev,
        plasma_energy_ev,
    ))
}

/// `_jit_radiative.sample_hard_photon_energy_scalar`: inverse-CDF photon energy in eV.
#[pyfunction]
#[pyo3(name = "radiative_sample_hard_photon_energy_scalar")]
#[pyo3(signature = (incident_kev, nominal, top, scaled_sdcs, atomic_number, energy_ev, cutoff_ev, uniform, plasma_energy_ev = 0.0))]
#[allow(clippy::too_many_arguments)]
fn sample_hard_photon_energy_scalar(
    incident_kev: PyReadonlyArray1<'_, f64>,
    nominal: PyReadonlyArray1<'_, f64>,
    top: PyReadonlyArray1<'_, f64>,
    scaled_sdcs: PyReadonlyArray2<'_, f64>,
    atomic_number: f64,
    energy_ev: f64,
    cutoff_ev: f64,
    uniform: f64,
    plasma_energy_ev: f64,
) -> PyResult<f64> {
    let (incident, nominal, top, sdcs) =
        element_tables(&incident_kev, &nominal, &top, &scaled_sdcs)?;
    radiative::sample_hard_photon_energy_scalar(
        incident,
        nominal,
        top,
        sdcs,
        atomic_number,
        energy_ev,
        cutoff_ev,
        uniform,
        plasma_energy_ev,
    )
    .map_err(radiative_err)
}

/// `_jit_radiative.radiative_layer_moments_scalar`: (soft eV/Angstrom, hard 1/Angstrom).
#[pyfunction]
#[pyo3(name = "radiative_radiative_layer_moments_scalar")]
#[pyo3(signature = (n_elements, n_incident, atomic_number, density_cm3, incident_kev, nominal, top, scaled_sdcs, layer, energy_ev, cutoff_ev, element_rates, plasma_energy_ev_by_layer = None))]
#[allow(clippy::too_many_arguments)]
fn radiative_layer_moments_scalar(
    py: Python<'_>,
    n_elements: PyReadonlyArray1<'_, i32>,
    n_incident: PyReadonlyArray2<'_, i32>,
    atomic_number: PyReadonlyArray2<'_, i32>,
    density_cm3: PyReadonlyArray2<'_, f64>,
    incident_kev: PyReadonlyArray3<'_, f64>,
    nominal: PyReadonlyArray3<'_, f64>,
    top: PyReadonlyArray3<'_, f64>,
    scaled_sdcs: PyReadonlyArray4<'_, f64>,
    layer: i64,
    energy_ev: f64,
    cutoff_ev: f64,
    mut element_rates: PyReadwriteArray1<'_, f64>,
    plasma_energy_ev_by_layer: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<(f64, f64)> {
    let p = packed(
        &n_elements,
        &n_incident,
        &atomic_number,
        &incident_kev,
        &nominal,
        &top,
        &scaled_sdcs,
    )?;
    let density = density_owned(&density_cm3, &p)?;
    let layer = layer_index(layer, p.n_layers)?;
    let plasma_ev = match &plasma_energy_ev_by_layer {
        Some(array) => {
            let energies = owned("plasma_energy_ev_by_layer", array)?;
            if energies.len() <= layer {
                return Err(PyValueError::new_err(
                    "plasma_energy_ev_by_layer must have one entry per layer",
                ));
            }
            energies[layer]
        }
        None => 0.0,
    };
    let count = p.n_elements[layer].max(0) as usize;
    // Compute into an owned buffer, then copy it back into the caller's array
    // while holding the GIL, so the GIL-released kernel never holds a slice
    // into a Python-owned buffer and the caller sees exactly the Numba twin's
    // `element_rates`.
    let mut rates_owned = element_rates
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("element_rates must be a C-contiguous 1-D array"))?
        .to_vec();
    if rates_owned.len() < count {
        return Err(PyValueError::new_err(format!(
            "element_rates has length {}, but the layer has {count} elements",
            rates_owned.len()
        )));
    }
    let result = py.detach(|| {
        radiative::layer_moments_scalar(
            &p.n_elements,
            &p.n_incident,
            &p.atomic_number,
            &density,
            &p.incident,
            &p.nominal,
            &p.top,
            &p.sdcs,
            p.shapes,
            layer,
            energy_ev,
            cutoff_ev,
            &mut rates_owned,
            plasma_ev,
        )
    });
    let (soft, hard) = result.map_err(radiative_err)?;
    element_rates
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("element_rates must be a C-contiguous 1-D array"))?
        .copy_from_slice(&rates_owned);
    Ok((soft, hard))
}

/// `_jit_radiative._sample_hard_photon`: (photon energy eV, emitting Z).
#[pyfunction]
#[pyo3(name = "radiative_sample_hard_photon")]
#[allow(clippy::too_many_arguments)]
fn sample_hard_photon(
    target: f64,
    u_k: f64,
    layer: i64,
    n_elements: PyReadonlyArray1<'_, i32>,
    n_incident: PyReadonlyArray2<'_, i32>,
    atomic_number: PyReadonlyArray2<'_, i32>,
    incident_kev: PyReadonlyArray3<'_, f64>,
    nominal: PyReadonlyArray3<'_, f64>,
    top: PyReadonlyArray3<'_, f64>,
    scaled_sdcs: PyReadonlyArray4<'_, f64>,
    energy_ev: f64,
    cutoff_ev: f64,
    element_rates: PyReadonlyArray1<'_, f64>,
    plasma: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, i32)> {
    let p = packed(
        &n_elements,
        &n_incident,
        &atomic_number,
        &incident_kev,
        &nominal,
        &top,
        &scaled_sdcs,
    )?;
    let layer = layer_index(layer, p.n_layers)?;
    let rates = flat("element_rates", &element_rates)?;
    let plasma = flat("plasma", &plasma)?;
    let count = p.n_elements[layer].max(0) as usize;
    if count == 0 {
        return Err(PyValueError::new_err(
            "the layer must hold at least one element",
        ));
    }
    if rates.len() < count {
        return Err(PyValueError::new_err(format!(
            "element_rates has length {}, but the layer has {count} elements",
            rates.len()
        )));
    }
    if plasma.len() <= layer {
        return Err(PyValueError::new_err(
            "plasma must have one entry per layer",
        ));
    }
    radiative::sample_hard_photon(
        target,
        u_k,
        &p.n_elements,
        &p.n_incident,
        &p.atomic_number,
        &p.incident,
        &p.nominal,
        &p.top,
        &p.sdcs,
        p.shapes,
        layer,
        energy_ev,
        cutoff_ev,
        rates,
        plasma,
    )
    .map_err(radiative_err)
}

/// `_jit_moment_lookup.transport_layer_moments`: (soft eV/Angstrom, hard 1/Angstrom).
#[pyfunction]
#[pyo3(name = "radiative_transport_layer_moments")]
#[allow(clippy::too_many_arguments)]
fn transport_layer_moments(
    nel: PyReadonlyArray1<'_, i32>,
    nt: PyReadonlyArray2<'_, i32>,
    z: PyReadonlyArray2<'_, i32>,
    density: PyReadonlyArray2<'_, f64>,
    incident: PyReadonlyArray3<'_, f64>,
    nominal: PyReadonlyArray3<'_, f64>,
    top: PyReadonlyArray3<'_, f64>,
    chi: PyReadonlyArray4<'_, f64>,
    layer: i64,
    energy_ev: f64,
    cutoff_ev: f64,
    mut element_rates: PyReadwriteArray1<'_, f64>,
    plasma: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let p = packed(&nel, &nt, &z, &incident, &nominal, &top, &chi)?;
    let density = density_owned(&density, &p)?;
    let layer = layer_index(layer, p.n_layers)?;
    let plasma = flat("plasma", &plasma)?;
    // Exact mode is the per-layer vector; anything longer must be the packed
    // moment table, which needs its 3 * n_layers header at least.
    if plasma.len() != p.n_layers && plasma.len() < 3 * p.n_layers {
        return Err(PyValueError::new_err(
            "plasma is too short for the per-layer or moment-table layout",
        ));
    }
    let count = p.n_elements[layer].max(0) as usize;
    let rates = rates_scratch(&mut element_rates, count)?;
    moment_lookup::transport_layer_moments(
        &p.n_elements,
        &p.n_incident,
        &p.atomic_number,
        &density,
        &p.incident,
        &p.nominal,
        &p.top,
        &p.sdcs,
        p.shapes,
        layer,
        energy_ev,
        cutoff_ev,
        rates,
        plasma,
    )
    .map_err(radiative_err)
}

/// `_jit_moment_lookup.table_moments`: (soft, hard) from the packed moment buffer.
#[pyfunction]
#[pyo3(name = "radiative_table_moments")]
fn table_moments(
    plasma: PyReadonlyArray1<'_, f64>,
    n_layers: i64,
    layer: i64,
    energy_ev: f64,
) -> PyResult<(f64, f64)> {
    let plasma = flat("plasma", &plasma)?;
    if n_layers < 1 {
        return Err(PyValueError::new_err("n_layers must be positive"));
    }
    let n_layers = n_layers as usize;
    let layer = layer_index(layer, n_layers)?;
    if plasma.len() < 3 * n_layers {
        return Err(PyValueError::new_err(
            "plasma is too short for the moment-table layout",
        ));
    }
    moment_lookup::table_moments(plasma, n_layers, layer, energy_ev).map_err(radiative_err)
}

/// `_jit_moment_lookup.exact_moments`: `transport_layer_moments` on the transport
/// tuple's members; the stream keys are accepted but never read, as in Numba.
#[pyfunction]
#[pyo3(name = "radiative_exact_moments")]
#[allow(clippy::too_many_arguments)]
fn exact_moments(
    keys: PyReadonlyArray1<'_, u64>,
    cutoff_ev: f64,
    nel: PyReadonlyArray1<'_, i32>,
    nt: PyReadonlyArray2<'_, i32>,
    z: PyReadonlyArray2<'_, i32>,
    density: PyReadonlyArray2<'_, f64>,
    incident: PyReadonlyArray3<'_, f64>,
    nominal: PyReadonlyArray3<'_, f64>,
    top: PyReadonlyArray3<'_, f64>,
    chi: PyReadonlyArray4<'_, f64>,
    plasma: PyReadonlyArray1<'_, f64>,
    layer: i64,
    energy_ev: f64,
    mut element_rates: PyReadwriteArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let _ = flat("keys", &keys)?;
    let p = packed(&nel, &nt, &z, &incident, &nominal, &top, &chi)?;
    let density = density_owned(&density, &p)?;
    let layer = layer_index(layer, p.n_layers)?;
    let plasma = flat("plasma", &plasma)?;
    if plasma.len() != p.n_layers && plasma.len() < 3 * p.n_layers {
        return Err(PyValueError::new_err(
            "plasma is too short for the per-layer or moment-table layout",
        ));
    }
    let count = p.n_elements[layer].max(0) as usize;
    let rates = rates_scratch(&mut element_rates, count)?;
    moment_lookup::exact_moments(
        cutoff_ev,
        &p.n_elements,
        &p.n_incident,
        &p.atomic_number,
        &density,
        &p.incident,
        &p.nominal,
        &p.top,
        &p.sdcs,
        p.shapes,
        layer,
        energy_ev,
        rates,
        plasma,
    )
    .map_err(radiative_err)
}

/// `radiative_moments.interpolate_moments`: the interpolated (soft, hard, first) row.
#[pyfunction]
#[pyo3(name = "radiative_interpolate_moments")]
fn interpolate_moments<'py>(
    py: Python<'py>,
    energy: PyReadonlyArray1<'py, f64>,
    log_energy: PyReadonlyArray1<'py, f64>,
    moments: PyReadonlyArray2<'py, f64>,
    energy_ev: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_nodes = energy.shape()[0];
    let moments_shape = moments.shape();
    let energy = flat("energy", &energy)?;
    let log_energy = flat("log_energy", &log_energy)?;
    let moments = flat("moments", &moments)?;
    if energy.is_empty() {
        return Err(PyValueError::new_err("energy must hold at least one node"));
    }
    if log_energy.len() != energy.len() || moments_shape != [n_nodes, 3] {
        return Err(PyValueError::new_err(
            "log_energy and moments must match the energy grid with three columns",
        ));
    }
    let row = radiative_moments::interpolate_moments(energy, log_energy, moments, energy_ev)
        .map_err(radiative_err)?;
    Ok(row.to_vec().into_pyarray(py))
}

/// `radiative_moments._exact_layer`: the exact (n_energies, 3) table of a layer.
#[pyfunction]
#[pyo3(name = "radiative_exact_layer")]
#[pyo3(signature = (nel, nt, z, density, incident, nominal, top, chi, plasma, layer, energies_ev, cutoff_ev, uncut = false))]
#[allow(clippy::too_many_arguments)]
fn exact_layer<'py>(
    py: Python<'py>,
    nel: PyReadonlyArray1<'_, i32>,
    nt: PyReadonlyArray2<'_, i32>,
    z: PyReadonlyArray2<'_, i32>,
    density: PyReadonlyArray2<'_, f64>,
    incident: PyReadonlyArray3<'_, f64>,
    nominal: PyReadonlyArray3<'_, f64>,
    top: PyReadonlyArray3<'_, f64>,
    chi: PyReadonlyArray4<'_, f64>,
    plasma: PyReadonlyArray1<'_, f64>,
    layer: i64,
    energies_ev: PyReadonlyArray1<'_, f64>,
    cutoff_ev: f64,
    uncut: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p = packed(&nel, &nt, &z, &incident, &nominal, &top, &chi)?;
    let density = density_owned(&density, &p)?;
    let layer = layer_index(layer, p.n_layers)?;
    let plasma = owned("plasma", &plasma)?;
    if plasma.len() <= layer {
        return Err(PyValueError::new_err(
            "plasma must have one entry per layer",
        ));
    }
    let energies = owned("energies_ev", &energies_ev)?;
    let values = py
        .detach(|| {
            radiative_moments::exact_layer(
                &p.n_elements,
                &p.n_incident,
                &p.atomic_number,
                &density,
                &p.incident,
                &p.nominal,
                &p.top,
                &p.sdcs,
                p.shapes,
                layer,
                &energies,
                cutoff_ev,
                uncut,
                &plasma,
            )
        })
        .map_err(radiative_err)?;
    matrix(py, energies.len(), 3, values)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dielectric_scale_ev, m)?)?;
    m.add_function(wrap_pyfunction!(dielectric_cell_moments, m)?)?;
    m.add_function(wrap_pyfunction!(incident_row, m)?)?;
    m.add_function(wrap_pyfunction!(scaled_sdcs_at, m)?)?;
    m.add_function(wrap_pyfunction!(photon_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(linear_cell, m)?)?;
    m.add_function(wrap_pyfunction!(radiative_moments_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(sample_hard_photon_energy_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(radiative_layer_moments_scalar, m)?)?;
    m.add_function(wrap_pyfunction!(sample_hard_photon, m)?)?;
    m.add_function(wrap_pyfunction!(transport_layer_moments, m)?)?;
    m.add_function(wrap_pyfunction!(table_moments, m)?)?;
    m.add_function(wrap_pyfunction!(exact_moments, m)?)?;
    m.add_function(wrap_pyfunction!(interpolate_moments, m)?)?;
    m.add_function(wrap_pyfunction!(exact_layer, m)?)?;
    Ok(())
}
