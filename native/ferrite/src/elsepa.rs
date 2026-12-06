//! Qualification batches over one element in PyRITE's packed ELSEPA tables.

use std::ops::Range;

use ferrite_transport::elsepa;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn table_error() -> PyErr {
    PyValueError::new_err("incompatible ELSEPA table shapes, active rows, or guide")
}

fn active_rows(start: usize, length: usize, total: usize) -> PyResult<Range<usize>> {
    let end = start.checked_add(length).ok_or_else(table_error)?;
    if length < 2 || end > total {
        return Err(table_error());
    }
    Ok(start..end)
}

#[pyfunction]
pub(crate) fn elsepa_rate_batch<'py>(
    py: Python<'py>,
    log_energy: PyReadonlyArray1<'py, f64>,
    log_rate: PyReadonlyArray1<'py, f64>,
    start: usize,
    length: usize,
    energies: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = contiguous("log_energy", &log_energy)?;
    let rates = contiguous("log_rate", &log_rate)?;
    if nodes.len() != rates.len() {
        return Err(table_error());
    }
    let rows = active_rows(start, length, nodes.len())?;
    let nodes = &nodes[rows.clone()];
    let rates = &rates[rows];
    let result: Vec<_> = contiguous("energies", &energies)?
        .iter()
        .map(|&energy| elsepa::rate(nodes, rates, energy))
        .collect();
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn elsepa_cosine_batch<'py>(
    py: Python<'py>,
    log_energy: PyReadonlyArray1<'py, f64>,
    cdf: PyReadonlyArray2<'py, f64>,
    pdf: PyReadonlyArray2<'py, f64>,
    mu: PyReadonlyArray1<'py, f64>,
    guide: PyReadonlyArray2<'py, i32>,
    start: usize,
    length: usize,
    energies: PyReadonlyArray1<'py, f64>,
    uniforms: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = contiguous("log_energy", &log_energy)?;
    let mu = contiguous("mu", &mu)?;
    let nrows = nodes.len();
    let width = mu.len();
    let guide_width = guide.shape()[1];
    if cdf.shape() != [nrows, width] || cdf.shape() != pdf.shape() || guide.shape()[0] != nrows {
        return Err(table_error());
    }
    let rows = active_rows(start, length, nrows)?;
    let angular = rows.start * width..rows.end * width;
    let guide_rows = rows.start * guide_width..rows.end * guide_width;
    let angles = elsepa::Angles::new(
        &nodes[rows],
        &contiguous("cdf", &cdf)?[angular.clone()],
        &contiguous("pdf", &pdf)?[angular],
        mu,
        &contiguous("guide", &guide)?[guide_rows],
        guide_width,
    )
    .ok_or_else(table_error)?;
    let energies = contiguous("energies", &energies)?;
    let uniforms = contiguous("uniforms", &uniforms)?;
    if energies.len() != uniforms.len() {
        return Err(PyValueError::new_err(
            "energies and uniforms must have the same length",
        ));
    }

    let mut result = Vec::with_capacity(energies.len());
    for (&energy, &xi) in energies.iter().zip(uniforms) {
        result.push(angles.cosine(energy, xi).ok_or_else(table_error)?);
    }
    Ok(result.into_pyarray(py))
}
