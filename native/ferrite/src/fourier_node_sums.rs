//! Fourier envelope-image node sums from Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113
//! (crates/pyrite-spectrum/src/fourier_host.rs and crates/pyrite-py/src/spectrum.rs).
//! Validation: cxr-line-fourier-reduction

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyArrayDescrMethods, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const NODE_SUM_BLOCK: usize = 1 << 16;

fn node_sum(e: &[f64], q: &[f64], node: f64, scale: f64) -> f64 {
    let mut sum = 0.0;
    for (&energy, &weight) in e.iter().zip(q) {
        let x = scale * (node - energy);
        let y = x * x;
        let g = if x.abs() < 0.2 {
            let tail = 2.0 / 10395.0 + y * (1382.0 / 58046625.0 + y * (4.0 / 1403325.0));
            1.0 / 3.0 + y * (1.0 / 15.0 + y * (2.0 / 189.0 + y * (1.0 / 675.0 + y * tail)))
        } else {
            let sx = x.sin();
            1.0 / (sx * sx) - 1.0 / y
        };
        sum += weight * g;
    }
    sum
}

fn node_sum_blocks(e: &[f64], q: &[f64], nodes: &[f64], scale: f64, partial: &mut Array2<f64>) {
    for ((energies, weights), mut row) in e
        .chunks(NODE_SUM_BLOCK)
        .zip(q.chunks(NODE_SUM_BLOCK))
        .zip(partial.rows_mut())
    {
        for (slot, &node) in row.iter_mut().zip(nodes) {
            *slot = node_sum(energies, weights, node, scale);
        }
    }
}

#[pyfunction]
pub(crate) fn spectrum_node_sum_blocks<'py>(
    py: Python<'py>,
    e: PyReadonlyArray1<'py, f64>,
    q: PyReadonlyArray1<'py, f64>,
    nodes: PyReadonlyArray1<'py, f64>,
    scale: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    for (name, array) in [("E", &e), ("q", &q), ("nodes", &nodes)] {
        if !array.is_aligned() || array.dtype().is_native_byteorder() == Some(false) {
            return Err(PyValueError::new_err(format!(
                "{name} must be aligned and native-endian"
            )));
        }
    }
    let e = contiguous("E", &e)?;
    let q = contiguous("q", &q)?;
    let nodes = contiguous("nodes", &nodes)?;
    if e.len() != q.len() {
        return Err(PyValueError::new_err("E and q must have the same length"));
    }

    // Own only the output. Borrow the staged Python inputs while holding the
    // GIL, then hand the blocks to the caller for the same NumPy reduction.
    let mut partial = Array2::zeros((e.len().div_ceil(NODE_SUM_BLOCK), nodes.len()));
    node_sum_blocks(e, q, nodes, scale, &mut partial);
    Ok(partial.into_pyarray(py))
}
