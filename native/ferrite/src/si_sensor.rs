//! Adapted from crates/pyrite-detectors/src/{si_sensor,response}.rs and
//! crates/pyrite-py/src/detectors.rs at 061da137324ce077e2d108e1075ac501777c3e58.

use numpy::{IntoPyArray, PyArray1, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::iter::once;

const UNIFORM_RTOL: f64 = 1e-9;
const REPRESENTATION_ULPS: f64 = 16.0;

fn median_spacing(grid: &[f64]) -> f64 {
    let mut steps: Vec<_> = grid.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let even = steps.len().is_multiple_of(2);
    let mid = steps.len() / 2;
    let (below, upper, _) = steps.select_nth_unstable_by(mid, f64::total_cmp);
    if even {
        let lower = below.iter().copied().reduce(f64::max).unwrap();
        (lower + *upper) * 0.5
    } else {
        *upper
    }
}

// Validate the grid and return the historical scalar width when uniform.
fn uniform_width(grid: &[f64]) -> PyResult<Option<f64>> {
    let grid_error =
        || PyValueError::new_err("energy-grid nodes must be finite and strictly increasing");
    let first = grid[0];
    if !first.is_finite() {
        return Err(grid_error());
    }
    let mut min = f64::INFINITY;
    let mut max: f64 = 0.0;
    for pair in grid.windows(2) {
        if !pair[1].is_finite() || pair[1] <= pair[0] {
            return Err(grid_error());
        }
        let step = pair[1] - pair[0];
        min = min.min(step);
        max = max.max(step);
    }
    let first_step = grid[1] - first;
    if grid.len() == 2 {
        return Ok(Some(first_step));
    }

    let largest = first.abs().max(grid[grid.len() - 1].abs());
    let floor = REPRESENTATION_ULPS * (largest.next_up() - largest);
    let raw_spread = max - min - floor;
    // Preserve NaN from overflow, as in Python's max(raw_spread, 0.0).
    let spread = if raw_spread < 0.0 { 0.0 } else { raw_spread };

    // The median is between the smallest and largest steps. Use these bounds
    // when they settle the comparison and even-median addition cannot overflow.
    if max <= f64::MAX * 0.5 {
        if spread / min <= UNIFORM_RTOL {
            return Ok(Some(first_step));
        }
        if spread / max > UNIFORM_RTOL {
            return Ok(None);
        }
    }
    let reference = median_spacing(grid);
    let uniform = reference.is_finite() && spread / reference <= UNIFORM_RTOL;
    Ok(uniform.then_some(first_step))
}

fn clipped_bin_count(density: f64, width: f64, time_s: f64) -> f64 {
    let value = (density * width) * time_s;
    if value.is_nan() || value > 0.0 {
        value
    } else {
        0.0
    }
}

/// Expected counts for one spectrum. Python owns the acquisition RNG.
#[pyfunction]
pub(crate) fn si_poisson_expected<'py>(
    py: Python<'py>,
    grid: PyReadonlyArrayDyn<'py, f64>,
    density: PyReadonlyArrayDyn<'py, f64>,
    time_s: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    if grid.ndim() != 1 || grid.len() < 2 {
        return Err(PyValueError::new_err(
            "energy grid must be 1-D with at least two nodes",
        ));
    }
    // Borrow the contiguous float64 inputs while holding the GIL.
    let nodes = grid
        .as_slice()
        .map_err(|_| PyValueError::new_err("energy grid must be contiguous and aligned"))?;
    let width = uniform_width(nodes)?;
    if density.shape() != grid.shape() {
        return Err(PyValueError::new_err(
            "detected density shape must match energy grid",
        ));
    }
    let density = density
        .as_slice()
        .map_err(|_| PyValueError::new_err("detected density must be contiguous and aligned"))?;

    let mut counts = Vec::with_capacity(nodes.len());
    if let Some(width) = width {
        counts.extend(
            density
                .iter()
                .map(|&rate| clipped_bin_count(rate, width, time_s)),
        );
    } else {
        let last = nodes.len() - 1;
        let mut left = nodes[0] - 0.5 * (nodes[1] - nodes[0]);
        let rightmost = nodes[last] + 0.5 * (nodes[last] - nodes[last - 1]);
        let right_edges = nodes.windows(2).map(|pair| 0.5 * (pair[0] + pair[1]));
        for (&rate, right) in density.iter().zip(right_edges.chain(once(rightmost))) {
            counts.push(clipped_bin_count(rate, right - left, time_s));
            left = right;
        }
    }
    Ok(counts.into_pyarray(py))
}
