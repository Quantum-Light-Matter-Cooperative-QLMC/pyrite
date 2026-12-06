//! Batched qualification bindings adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (crates/pyrite-py/src).
//! Borrow each input under the GIL and write directly to the output buffers.

use ferrite_transport::{stopping, straggling};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

fn packed_row<'a>(
    name: &str,
    table: &'a PyReadonlyArray2<'_, f64>,
    layer: usize,
    count: usize,
) -> PyResult<&'a [f64]> {
    let shape = table.shape();
    if layer >= shape[0] || count > shape[1] {
        return Err(PyValueError::new_err(format!(
            "{name}: layer or count out of range"
        )));
    }
    let offset = layer * shape[1];
    Ok(&contiguous(name, table)?[offset..offset + count])
}

#[pyfunction]
pub(crate) fn stopping_sbethe_packed<'py>(
    py: Python<'py>,
    log_energy: PyReadonlyArray2<'py, f64>,
    log_stopping: PyReadonlyArray2<'py, f64>,
    layer: usize,
    count: usize,
    energies: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if count == 0 || log_energy.shape() != log_stopping.shape() {
        return Err(PyValueError::new_err("incompatible SBETHE tables or count"));
    }
    let grid = packed_row("log_energy", &log_energy, layer, count)?;
    let rates = packed_row("log_stopping", &log_stopping, layer, count)?;
    let energies = contiguous("energies", &energies)?;
    let result: Vec<_> = energies
        .iter()
        .map(|&energy| stopping::sbethe(grid, rates, energy))
        .collect();
    Ok(result.into_pyarray(py))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(crate) fn stopping_spliced_packed<'py>(
    py: Python<'py>,
    j: PyReadonlyArray2<'py, f64>,
    k: PyReadonlyArray2<'py, f64>,
    coeff: PyReadonlyArray2<'py, f64>,
    crossover: PyReadonlyArray2<'py, f64>,
    delta: f64,
    layer: usize,
    count: usize,
    energies: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let j = packed_row("j", &j, layer, count)?;
    let k = packed_row("k", &k, layer, count)?;
    let coeff = packed_row("coeff", &coeff, layer, count)?;
    let crossover = packed_row("crossover", &crossover, layer, count)?;
    let energies = contiguous("energies", &energies)?;
    let result: Vec<_> = energies
        .iter()
        .map(|&energy| stopping::spliced_compound(j, k, coeff, crossover, delta, energy))
        .collect();
    Ok(result.into_pyarray(py))
}

type LossesAndCounters<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<u64>>);

#[pyfunction]
#[pyo3(signature = (z, j, k, coeff, crossover, delta, energies, steps, keys, counters, stopping_scale = 1.0))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn urban_sample_compound_batch<'py>(
    py: Python<'py>,
    z: PyReadonlyArray1<'py, f64>,
    j: PyReadonlyArray1<'py, f64>,
    k: PyReadonlyArray1<'py, f64>,
    coeff: PyReadonlyArray1<'py, f64>,
    crossover: PyReadonlyArray1<'py, f64>,
    delta: f64,
    energies: PyReadonlyArray1<'py, f64>,
    steps: PyReadonlyArray1<'py, f64>,
    keys: PyReadonlyArray1<'py, u64>,
    counters: PyReadonlyArray1<'py, u64>,
    stopping_scale: f64,
) -> PyResult<LossesAndCounters<'py>> {
    let table = straggling::ElementTable::new(
        contiguous("z", &z)?,
        contiguous("j", &j)?,
        contiguous("k", &k)?,
        contiguous("coeff", &coeff)?,
        contiguous("crossover", &crossover)?,
    )
    .ok_or_else(|| PyValueError::new_err("element table columns differ in length"))?;
    let energies = contiguous("energies", &energies)?;
    let steps = contiguous("steps", &steps)?;
    let keys = contiguous("keys", &keys)?;
    let counters = contiguous("counters", &counters)?;
    if [steps.len(), keys.len(), counters.len()]
        .iter()
        .any(|&len| len != energies.len())
    {
        return Err(PyValueError::new_err("flight columns differ in length"));
    }

    let mut losses = Vec::with_capacity(energies.len());
    let mut advanced = Vec::with_capacity(energies.len());
    for (((&energy, &step), &key), &counter) in energies.iter().zip(steps).zip(keys).zip(counters) {
        let (loss, next) =
            straggling::sample_compound(&table, delta, energy, step, key, counter, stopping_scale)
                .ok_or_else(|| PyValueError::new_err("Poisson mean is non-finite or too large"))?;
        losses.push(loss);
        advanced.push(next);
    }
    Ok((losses.into_pyarray(py), advanced.into_pyarray(py)))
}
