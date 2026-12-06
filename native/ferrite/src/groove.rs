//! Batched qualification of the archived PyO3 geometry bindings
//! (crates/pyrite-py/src/geometry.rs).

use ferrite_transport::groove;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type Rays<'a> = (&'a [[f64; 3]], &'a [[f64; 3]]);
type Reentry<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<bool>>);

fn as_rays<'a>(
    positions: &'a PyReadonlyArray2<'_, f64>,
    directions: &'a PyReadonlyArray2<'_, f64>,
    [spacing, depth, st, ct]: [f64; 4],
) -> PyResult<Rays<'a>> {
    if [spacing, depth, st, ct]
        .iter()
        .any(|v| !v.is_finite() || *v <= 0.0)
        || !(spacing * st).is_normal()
        || !(spacing * ct).is_normal()
    {
        return Err(PyValueError::new_err("invalid packed groove geometry"));
    }
    if positions.shape() != directions.shape() || positions.shape()[1] != 3 {
        return Err(PyValueError::new_err(
            "positions and directions must have matching shapes (n, 3)",
        ));
    }
    let (positions, _) = contiguous("positions", positions)?.as_chunks::<3>();
    let (directions, _) = contiguous("directions", directions)?.as_chunks::<3>();
    Ok((positions, directions))
}

fn check_ray(position: [f64; 3], direction: [f64; 3]) -> PyResult<()> {
    if position.iter().chain(&direction).any(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(
            "ray coordinates and directions must be finite",
        ));
    }
    Ok(())
}

fn facet_period_error(_: groove::FacetPeriodOutOfRange) -> PyErr {
    PyValueError::new_err("ray projects outside the supported facet period range")
}

#[pyfunction]
pub(crate) fn groove_first_surface_batch<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f64>,
    directions: PyReadonlyArray2<'py, f64>,
    geometry: [f64; 4],
    transition: i64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if !(0..=2).contains(&transition) {
        return Err(PyValueError::new_err("transition must be 0, 1, or 2"));
    }
    let (positions, directions) = as_rays(&positions, &directions, geometry)?;
    let mut distances = Vec::with_capacity(positions.len());
    for (&position, &direction) in positions.iter().zip(directions) {
        check_ray(position, direction)?;
        distances.push(
            groove::first_surface_event_scalar(position, direction, geometry, transition)
                .map_err(facet_period_error)?,
        );
    }
    Ok(distances.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn groove_reentry_batch<'py>(
    py: Python<'py>,
    positions: PyReadonlyArray2<'py, f64>,
    directions: PyReadonlyArray2<'py, f64>,
    geometry: [f64; 4],
    footprint: Option<[f64; 3]>,
) -> PyResult<Reentry<'py>> {
    if footprint.is_some_and(|dims| dims.iter().any(|x| !x.is_finite() || *x <= 0.0)) {
        return Err(PyValueError::new_err(
            "footprint dimensions must be finite and positive",
        ));
    }
    let (positions, directions) = as_rays(&positions, &directions, geometry)?;
    let mut distances = Vec::with_capacity(positions.len());
    let mut side_exits = Vec::with_capacity(positions.len());
    for (&position, &direction) in positions.iter().zip(directions) {
        check_ray(position, direction)?;
        let (distance, side_exit) =
            groove::groove_reentry_scalar(position, direction, geometry, footprint)
                .map_err(facet_period_error)?;
        distances.push(distance);
        side_exits.push(side_exit);
    }
    Ok((distances.into_pyarray(py), side_exits.into_pyarray(py)))
}
