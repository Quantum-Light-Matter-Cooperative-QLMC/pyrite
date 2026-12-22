//! Counter stream bindings adapted from crates/pyrite-py/src/rng.rs at
//! 061da137324ce077e2d108e1075ac501777c3e58.

use ferrite_rng::{counter, lineage};
use ferrite_special::cephes;
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayDyn, PyReadonlyArrayDyn,
    ndarray::{Array2, ArrayD, Zip},
};
use pyo3::exceptions::{PyMemoryError, PyOverflowError, PyValueError};
use pyo3::prelude::*;

fn reserved_vec<T>(size: usize) -> PyResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(size)
        .map_err(|err| PyMemoryError::new_err(err.to_string()))?;
    Ok(values)
}

#[pyfunction]
pub(crate) fn stream_keys<'py>(
    py: Python<'py>,
    seed: u64,
    count: usize,
    start: u64,
) -> PyResult<Bound<'py, PyArray1<u64>>> {
    // np.arange converts its first two elements to uint64 before filling.
    if start == u64::MAX && count > 1 {
        return Err(PyOverflowError::new_err(
            "second electron index exceeds uint64",
        ));
    }
    let mut keys = reserved_vec(count)?;
    keys.extend(
        (0..count).map(|offset| counter::stream_key(seed, start.wrapping_add(offset as u64))),
    );
    Ok(keys.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn daughter_keys<'py>(
    py: Python<'py>,
    parents: PyReadonlyArrayDyn<'py, u64>,
    process: u64,
    ordinals: PyReadonlyArrayDyn<'py, u64>,
) -> PyResult<Bound<'py, PyArrayDyn<u64>>> {
    // Borrow the broadcast views under the GIL, including zero-stride axes.
    let parents = parents.as_array();
    let ordinals = ordinals.as_array();
    if parents.shape() != ordinals.shape() {
        return Err(PyValueError::new_err(
            "parents and ordinals must have the same shape",
        ));
    }
    let mut keys = reserved_vec(parents.len())?;
    keys.resize(parents.len(), 0);
    let mut array = ArrayD::from_shape_vec(parents.raw_dim(), keys)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Zip::from(&mut array)
        .and(parents)
        .and(ordinals)
        .for_each(|key, &parent, &ordinal| {
            *key = lineage::daughter_key(parent, process, ordinal);
        });
    Ok(array.into_pyarray(py))
}

#[pyfunction]
pub(crate) fn keyed_uniforms<'py>(
    py: Python<'py>,
    keys: PyReadonlyArrayDyn<'py, u64>,
    n_draws: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let keys = keys.as_array();
    // NumPy requires the product of nonzero dimensions to fit even for empty arrays.
    let max_elements = isize::MAX as usize / size_of::<f64>();
    if n_draws.max(1) > max_elements / keys.len().max(1) {
        return Err(PyValueError::new_err("requested RNG array is too large"));
    }
    let shape = (keys.len(), n_draws);
    let mut values = reserved_vec(keys.len() * n_draws)?;
    for &key in &keys {
        values.extend((0..n_draws as u64).map(|draw| counter::stream_uniform(key, draw)));
    }
    let array = Array2::from_shape_vec(shape, values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}

/// Standard normals `ndtri(u(e, c))` for electrons `start..start + n_electrons`
/// (`kinematics.counter_normals`).
///
/// The uniforms are bit-exact; `ndtri` is the Cephes port held to a ULP budget
/// against SciPy. No input arrays are borrowed, so the fill runs detached.
#[pyfunction]
pub(crate) fn counter_normals<'py>(
    py: Python<'py>,
    root: u64,
    n_electrons: usize,
    n_draws: usize,
    start: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let max_elements = isize::MAX as usize / size_of::<f64>();
    if n_draws.max(1) > max_elements / n_electrons.max(1) {
        return Err(PyValueError::new_err("requested RNG array is too large"));
    }
    let mut values = reserved_vec(n_electrons * n_draws)?;
    py.detach(|| {
        // Expose fixed loop bounds for energy and bunch draws (1) and spots (2).
        let fill = |values: &mut Vec<f64>, width: usize| {
            for offset in 0..n_electrons as u64 {
                let key = counter::stream_key(root, start.wrapping_add(offset));
                values.extend((0..width as u64).map(|draw| counter::open_uniform(key, draw)));
            }
        };
        match n_draws {
            0 => return,
            1 => fill(&mut values, 1),
            2 => fill(&mut values, 2),
            width => fill(&mut values, width),
        }
        cephes::ndtri_open_batch(&mut values);
    });
    let array = Array2::from_shape_vec((n_electrons, n_draws), values)
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    Ok(array.into_pyarray(py))
}
