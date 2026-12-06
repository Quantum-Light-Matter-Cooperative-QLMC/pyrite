//! Batched qualification binding for the deterministic subset of the scalar
//! Ferrite bindings in 061da137324ce077e2d108e1075ac501777c3e58 (mixed_elastic.rs).

use ferrite_transport::mixed_elastic::Tables;
use numpy::{
    Element, IntoPyArray, PyArray2, PyArrayDescrMethods, PyReadonlyArray, PyReadonlyArray1,
    PyReadonlyArray2, PyUntypedArrayMethods, ndarray::Array2, ndarray::Dimension,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

type Moments<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);

fn native_slice<'a, T: Element, D: Dimension>(
    name: &str,
    input: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    if !input.is_aligned() || input.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    contiguous(name, input)
}

/// Queries are (energy, lower and upper window energies in keV, step in Å).
/// The result columns are (hard rate, bound, soft 1, soft 2, first and second moment).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mixed_elastic_batch<'py>(
    py: Python<'py>,
    counts: PyReadonlyArray1<'py, i64>,
    starts: PyReadonlyArray2<'py, i64>,
    lengths: PyReadonlyArray2<'py, i64>,
    nodes: PyReadonlyArray1<'py, f64>,
    log_rates: PyReadonlyArray1<'py, f64>,
    moments: Moments<'py>,
    layers: PyReadonlyArray1<'py, i64>,
    queries: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let width = starts.shape()[1];
    if starts.shape() != lengths.shape()
        || counts.len() != starts.shape()[0]
        || queries.shape() != [layers.len(), 4]
        || layers.len() > isize::MAX as usize / (6 * size_of::<f64>())
    {
        return Err(PyValueError::new_err("incompatible mixed-elastic shapes"));
    }
    let counts = native_slice("counts", &counts)?;
    let starts = native_slice("starts", &starts)?;
    let lengths = native_slice("lengths", &lengths)?;
    let layers = native_slice("layers", &layers)?;
    let queries = native_slice("queries", &queries)?;
    let columns = [
        native_slice("hard fraction", &moments.0)?,
        native_slice("first moment lower", &moments.1)?,
        native_slice("first moment upper", &moments.2)?,
        native_slice("second moment lower", &moments.3)?,
        native_slice("second moment cross", &moments.4)?,
        native_slice("second moment upper", &moments.5)?,
    ];
    let tables = Tables::new(
        native_slice("nodes", &nodes)?,
        native_slice("log rates", &log_rates)?,
        columns,
    )
    .ok_or_else(|| PyValueError::new_err("incompatible mixed-elastic node tables"))?;
    let mut result = Vec::with_capacity(layers.len() * 6);
    for (&layer, query) in layers.iter().zip(queries.chunks_exact(4)) {
        let [energy, low, high, step] = [query[0], query[1], query[2], query[3]];
        if !query.iter().all(|v| v.is_finite())
            || energy <= 0.0
            || low <= 0.0
            || high < low
            || step < 0.0
            || energy.max(high) > f64::MAX / 1e3
        {
            return Err(PyValueError::new_err("invalid mixed-elastic query"));
        }
        let (start, end) = active_slots(counts, width, layer)
            .ok_or_else(|| PyValueError::new_err("invalid mixed-elastic layer or element count"))?;
        let values = tables
            .layer(
                &starts[start..end],
                &lengths[start..end],
                energy,
                low,
                high,
                step,
            )
            .ok_or_else(|| PyValueError::new_err("invalid mixed-elastic packed element"))?;
        result.extend(values);
    }
    Ok(Array2::from_shape_vec((layers.len(), 6), result)
        .map_err(|_| PyValueError::new_err("invalid mixed-elastic output shape"))?
        .into_pyarray(py))
}

fn active_slots(counts: &[i64], width: usize, layer: i64) -> Option<(usize, usize)> {
    let layer = usize::try_from(layer).ok()?;
    let count = usize::try_from(*counts.get(layer)?).ok()?;
    let start = layer * width;
    (count <= width).then(|| (start, start + count))
}
