//! Borrowed qualification bindings adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (crates/pyrite-py/src/photon.rs).

use ferrite_transport::photon_navigation::{self, AxisBounds, BadShape};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
    ndarray::Array2,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type BoundInput<'py> = (
    usize,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);
type MatrixPair<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>);
type CollisionColumns<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<i64>>);

fn shape_error(_: BadShape) -> PyErr {
    PyValueError::new_err("incompatible photon navigation array shapes")
}

#[pyfunction]
fn photon_clip_axes<'py>(
    py: Python<'py>,
    origins: PyReadonlyArray2<'py, f64>,
    directions: PyReadonlyArray2<'py, f64>,
    bounds: Vec<BoundInput<'py>>,
    regions: usize,
) -> PyResult<MatrixPair<'py>> {
    if origins.shape()[1] != 3 || directions.shape()[1] != 3 {
        return Err(shape_error(BadShape));
    }
    let n = origins.shape()[0];
    let (origins, _) = contiguous("origins", &origins)?.as_chunks::<3>();
    let (directions, _) = contiguous("directions", &directions)?.as_chunks::<3>();
    let bounds = bounds
        .iter()
        .map(|(axis, lower, upper)| {
            Ok(AxisBounds {
                axis: *axis,
                lower: contiguous("lower faces", lower)?,
                upper: contiguous("upper faces", upper)?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let (start, end) =
        photon_navigation::clip_axes(origins, directions, &bounds, regions).map_err(shape_error)?;
    let matrix = |values| {
        Array2::from_shape_vec((n, regions), values)
            .map(|array| array.into_pyarray(py))
            .map_err(|_| shape_error(BadShape))
    };
    Ok((matrix(start)?, matrix(end)?))
}

#[pyfunction]
fn photon_collision_distances<'py>(
    py: Python<'py>,
    start: PyReadonlyArray2<'py, f64>,
    end: PyReadonlyArray2<'py, f64>,
    mu: PyReadonlyArray2<'py, f64>,
    optical_depth: PyReadonlyArray1<'py, f64>,
) -> PyResult<CollisionColumns<'py>> {
    if start.shape() != end.shape()
        || start.shape() != mu.shape()
        || optical_depth.shape()[0] != start.shape()[0]
    {
        return Err(shape_error(BadShape));
    }
    let (distance, layer) = photon_navigation::collision_distances(
        contiguous("start", &start)?,
        contiguous("end", &end)?,
        contiguous("mu", &mu)?,
        contiguous("optical depth", &optical_depth)?,
        start.shape()[1],
    )
    .map_err(shape_error)?;
    Ok((distance.into_pyarray(py), layer.into_pyarray(py)))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(photon_clip_axes, module)?)?;
    module.add_function(wrap_pyfunction!(photon_collision_distances, module)?)
}
