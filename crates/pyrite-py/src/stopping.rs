//! Bindings of the collision stopping powers (`montecarlo/transport/stopping.py`).

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use pyrite_transport::stopping;

use crate::common::{check_lengths, owned};

/// Joy--Luo compound stopping power at each energy (`stopping._dEds_compound`).
#[pyfunction]
fn stopping_joy_luo_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, k, coeff) = (
        owned("j_kev", &j_kev)?,
        owned("k", &k)?,
        owned("coeff", &coeff)?,
    );
    check_lengths(&[
        ("j_kev", j_kev.len()),
        ("k", k.len()),
        ("coeff", coeff.len()),
    ])?;
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::joy_luo_compound(&j_kev, &k, &coeff, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// Berger--Seltzer compound stopping power at each energy (`stopping._dEds_bs_compound`).
#[pyfunction]
fn stopping_bethe_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, coeff) = (owned("j_kev", &j_kev)?, owned("coeff", &coeff)?);
    check_lengths(&[("j_kev", j_kev.len()), ("coeff", coeff.len())])?;
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::bethe_compound(&j_kev, &coeff, delta, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// Spliced compound stopping power at each energy (`stopping._dEds_spliced_compound`).
#[pyfunction]
fn stopping_spliced_compound<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    e_cross_kev: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (j_kev, k, coeff) = (
        owned("j_kev", &j_kev)?,
        owned("k", &k)?,
        owned("coeff", &coeff)?,
    );
    let e_cross_kev = owned("e_cross_kev", &e_cross_kev)?;
    check_lengths(&[
        ("j_kev", j_kev.len()),
        ("k", k.len()),
        ("coeff", coeff.len()),
        ("e_cross_kev", e_cross_kev.len()),
    ])?;
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::spliced_compound(&j_kev, &k, &coeff, &e_cross_kev, delta, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

/// One element's spliced stopping power at each energy
/// (`straggling._dEds_spliced_element_scalar`).
#[pyfunction]
fn stopping_spliced_element<'py>(
    py: Python<'py>,
    j_kev: f64,
    k: f64,
    coeff: f64,
    e_cross_kev: f64,
    delta: f64,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Vec<f64> = energies
        .iter()
        .map(|&e| stopping::spliced_element(j_kev, k, coeff, e_cross_kev, delta, e))
        .collect();
    Ok(out.into_pyarray(py))
}

/// SBETHE log-log stopping power at each energy (`stopping._dEds_sbethe_scalar`).
#[pyfunction]
fn stopping_sbethe<'py>(
    py: Python<'py>,
    log_energy_kev: PyReadonlyArray1<'py, f64>,
    log_stopping: PyReadonlyArray1<'py, f64>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = owned("log_energy_kev", &log_energy_kev)?;
    let values = owned("log_stopping", &log_stopping)?;
    check_lengths(&[
        ("log_energy_kev", nodes.len()),
        ("log_stopping", values.len()),
    ])?;
    if nodes.is_empty() {
        return Err(PyValueError::new_err("the SBETHE table is empty"));
    }
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Vec<f64> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::sbethe(&nodes, &values, e))
            .collect()
    });
    Ok(out.into_pyarray(py))
}

fn invalid_row_or_count() -> PyErr {
    PyValueError::new_err("packed stopping row or count is out of bounds")
}

fn packed_indices(
    layer: &Bound<'_, PyAny>,
    count: &Bound<'_, PyAny>,
    width: usize,
) -> PyResult<(usize, usize)> {
    let row = layer
        .extract::<usize>()
        .map_err(|_| invalid_row_or_count())?;
    let count = count
        .extract::<usize>()
        .map_err(|_| invalid_row_or_count())?;
    if width == 0 || count > width {
        return Err(invalid_row_or_count());
    }
    Ok((row, count))
}

fn packed_table(
    name: &str,
    array: &PyReadonlyArray2<'_, f64>,
    width: usize,
    row: usize,
) -> PyResult<Vec<f64>> {
    if array.shape()[1] != width {
        return Err(PyValueError::new_err(format!(
            "{name} must have {width} columns"
        )));
    }
    if row >= array.shape()[0] {
        return Err(invalid_row_or_count());
    }
    owned(name, array)
}

/// SBETHE stopping power on a packed layer (`stopping._dEds_sbethe_packed_scalar`).
#[pyfunction]
fn stopping_sbethe_packed<'py>(
    py: Python<'py>,
    log_energy_kev: PyReadonlyArray2<'py, f64>,
    log_stopping: PyReadonlyArray2<'py, f64>,
    layer: &Bound<'_, PyAny>,
    count: &Bound<'_, PyAny>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let width = log_energy_kev.shape()[1];
    let (row, count) = packed_indices(layer, count, width)?;
    if count == 0 {
        return Err(invalid_row_or_count());
    }
    let nodes = packed_table("log_energy_kev", &log_energy_kev, width, row)?;
    let values = packed_table("log_stopping", &log_stopping, width, row)?;
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Option<Vec<f64>> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::sbethe_packed(&nodes, &values, width, row, count, e))
            .collect()
    });
    Ok(out.ok_or_else(invalid_row_or_count)?.into_pyarray(py))
}

/// Berger--Seltzer stopping power on a packed layer (`stopping._dEds_bs_packed_scalar`).
#[pyfunction]
fn stopping_bethe_packed<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray2<'py, f64>,
    coeff: PyReadonlyArray2<'py, f64>,
    deltas: PyReadonlyArray1<'py, f64>,
    layer: &Bound<'_, PyAny>,
    n_el: &Bound<'_, PyAny>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let width = j_kev.shape()[1];
    let (row, n_el) = packed_indices(layer, n_el, width)?;
    let j_kev = packed_table("j_kev", &j_kev, width, row)?;
    let coeff = packed_table("coeff", &coeff, width, row)?;
    let deltas = owned("deltas", &deltas)?;
    if row >= deltas.len() {
        return Err(invalid_row_or_count());
    }
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Option<Vec<f64>> = py.detach(|| {
        energies
            .iter()
            .map(|&e| stopping::bethe_packed(&j_kev, &coeff, &deltas, width, row, n_el, e))
            .collect()
    });
    Ok(out.ok_or_else(invalid_row_or_count)?.into_pyarray(py))
}

/// Spliced stopping power on a packed layer (`stopping._dEds_spliced_packed_scalar`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn stopping_spliced_packed<'py>(
    py: Python<'py>,
    j_kev: PyReadonlyArray2<'py, f64>,
    k: PyReadonlyArray2<'py, f64>,
    coeff: PyReadonlyArray2<'py, f64>,
    e_cross_kev: PyReadonlyArray2<'py, f64>,
    delta: f64,
    layer: &Bound<'_, PyAny>,
    n_el: &Bound<'_, PyAny>,
    energy_kev: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let width = j_kev.shape()[1];
    let (row, n_el) = packed_indices(layer, n_el, width)?;
    let j_kev = packed_table("j_kev", &j_kev, width, row)?;
    let k = packed_table("k", &k, width, row)?;
    let coeff = packed_table("coeff", &coeff, width, row)?;
    let e_cross_kev = packed_table("e_cross_kev", &e_cross_kev, width, row)?;
    let energies = owned("energy_kev", &energy_kev)?;
    let out: Option<Vec<f64>> = py.detach(|| {
        energies
            .iter()
            .map(|&e| {
                stopping::spliced_packed(
                    &j_kev,
                    &k,
                    &coeff,
                    &e_cross_kev,
                    delta,
                    width,
                    row,
                    n_el,
                    e,
                )
            })
            .collect()
    });
    Ok(out.ok_or_else(invalid_row_or_count)?.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(stopping_joy_luo_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_bethe_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_spliced_compound, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_spliced_element, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_sbethe, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_sbethe_packed, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_bethe_packed, m)?)?;
    m.add_function(wrap_pyfunction!(stopping_spliced_packed, m)?)?;
    Ok(())
}
