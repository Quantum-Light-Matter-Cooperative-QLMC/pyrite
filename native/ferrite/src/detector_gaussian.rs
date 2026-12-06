//! Last-axis Gaussian filtering adapted from Ferrite
//! 061da137324ce077e2d108e1075ac501777c3e58 (the uniform path in
//! crates/pyrite-detectors/src/response.rs and crates/pyrite-py/src/detectors.rs).
//!
//! Adapts SciPy 1.18.1's ndimage/_filters.py and ndimage/src/ni_filters.c
//! (Copyright 2003–2005 Peter J. Verveer, see LICENSE-SCIPY-NDIMAGE).
//! Use portable multiply/add rather than modeling the contraction choices
//! of one SciPy binary. This qualification targets numerical parity.

use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyMemoryError, PyValueError};
use pyo3::prelude::*;

use crate::arrays::contiguous;

// Retain Ferrite's bound on the logical full kernel size.
const MAX_RADIUS: usize = (1 << 27) - 1;

fn radius(sigma: f64) -> PyResult<usize> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(PyValueError::new_err("sigma must be finite and positive"));
    }
    let radius = (4.0 * sigma + 0.5).trunc();
    if radius > MAX_RADIUS as f64 {
        return Err(PyValueError::new_err("Gaussian filter radius is too large"));
    }
    Ok(radius as usize)
}

fn reserved_buffer(len: usize) -> PyResult<Vec<f64>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err("could not allocate Gaussian filter buffer"))?;
    Ok(buffer)
}

fn gaussian_weights(sigma: f64, radius: usize) -> PyResult<Vec<f64>> {
    // Store the center and positive offsets of the symmetric kernel.
    let scale = -0.5 / (sigma * sigma);
    let mut weights = reserved_buffer(radius + 1)?;
    weights.extend((0..=radius).map(|offset| {
        let offset = offset as f64;
        (scale * (offset * offset)).exp()
    }));

    // Compensated sum over positive offsets, each of which occurs twice.
    let mut sum = 0.0;
    let mut correction = 0.0;
    for &weight in &weights[1..] {
        let term = weight - correction;
        let next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    let norm = weights[0] + 2.0 * sum;
    for weight in &mut weights {
        *weight /= norm;
    }
    Ok(weights)
}

fn correlate_rows(values: &[f64], cols: usize, weights: &[f64]) -> PyResult<Vec<f64>> {
    let mut output = reserved_buffer(values.len())?;
    let radius = weights.len() - 1;
    if radius == 0 {
        output.extend(values.iter().map(|&value| value * weights[0]));
        return Ok(output);
    }

    let padded_len = cols
        .checked_add(2 * radius)
        .ok_or_else(|| PyMemoryError::new_err("Gaussian filter row is too large"))?;
    let mut padded = reserved_buffer(padded_len)?;
    padded.resize(padded_len, 0.0);
    for row in values.chunks_exact(cols) {
        padded[radius..radius + cols].copy_from_slice(row);
        for window in padded.windows(2 * radius + 1) {
            let mut sum = window[radius] * weights[0];
            let pairs = window[..radius]
                .iter()
                .zip(window[radius + 1..].iter().rev());
            for ((left, right), weight) in pairs.zip(weights[1..].iter().rev()) {
                sum += (left + right) * weight;
            }
            output.push(sum);
        }
    }
    Ok(output)
}

/// Filter a C-contiguous float64 spectrum or batch, using sigma in bins.
#[pyfunction]
pub(crate) fn detector_gaussian_filter<'py>(
    py: Python<'py>,
    values: PyReadonlyArrayDyn<'py, f64>,
    sigma: f64,
) -> PyResult<Bound<'py, PyArrayDyn<f64>>> {
    let shape = values.shape();
    let Some(&cols) = shape.last() else {
        return Err(PyValueError::new_err("spectrum must have a last axis"));
    };
    let input = contiguous("values", &values)?;
    let radius = radius(sigma)?;
    // Borrow the input under the GIL and transfer the output buffer to NumPy.
    let output = if input.is_empty() {
        Vec::new()
    } else {
        correlate_rows(input, cols, &gaussian_weights(sigma, radius)?)?
    };
    output.into_pyarray(py).reshape(shape)
}
