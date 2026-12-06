//! Energy-grid diagnostics from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Sources: crates/pyrite-core/src/energy_grid.rs and crates/pyrite-py/src/grids.rs.
//!
//! Validate the NumPy layout while attached. Snapshot inputs before detaching:
//! a NumPy read-only borrow does not prevent writes through a Python alias.
//! Detached kernels use only Rust-owned buffers and scalars. Callers must
//! synchronize any native writers with the input copy.

use std::borrow::Cow;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::{contiguous, pairwise_sum};

fn midpoint_cells(nodes: &[f64]) -> Result<Vec<f64>, &'static str> {
    let n = nodes.len();
    if n < 2 {
        return Err("characteristic spectrum requires at least two energy-bin centres");
    }
    if nodes.iter().any(|x| !x.is_finite()) || nodes.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err("characteristic energy-bin centres must be finite and strictly increasing");
    }
    let mut edges = Vec::with_capacity(n + 1);
    let first = nodes[0] - 0.5 * (nodes[1] - nodes[0]);
    edges.push(if first > 0.0 { first } else { 0.0 });
    edges.extend(nodes.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])));
    edges.push(nodes[n - 1] + 0.5 * (nodes[n - 1] - nodes[n - 2]));
    Ok(edges)
}

fn cells(nodes: &[f64], bin_mean: bool) -> Result<Cow<'_, [f64]>, &'static str> {
    if bin_mean {
        return midpoint_cells(nodes).map(Cow::Owned);
    }
    Ok(Cow::Borrowed(nodes))
}

fn require_matching(a: &[f64], b: &[f64]) -> PyResult<()> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err(
            "diagnostic arrays must have matching lengths",
        ));
    }
    Ok(())
}

fn moments(nodes: &[f64], density: &[f64], positive_only: bool) -> (f64, f64) {
    // Reuse the trapezoid buffer for the first moment. Each endpoint product
    // rounds before addition, as in NumPy's elementwise density * nodes.
    let mut integrands: Vec<_> = nodes
        .windows(2)
        .zip(density.windows(2))
        .map(|(x, y)| (x[1] - x[0]) * (y[1] + y[0]) / 2.0)
        .collect();
    let total = 0.0 + pairwise_sum(&integrands);
    let centroid_defined = if positive_only {
        total > 0.0
    } else {
        total != 0.0
    };
    if !centroid_defined {
        return (total, f64::NAN);
    }
    for ((integrand, x), y) in integrands
        .iter_mut()
        .zip(nodes.windows(2))
        .zip(density.windows(2))
    {
        *integrand = (x[1] - x[0]) * (x[1] * y[1] + x[0] * y[0]) / 2.0;
    }
    (total, (0.0 + pairwise_sum(&integrands)) / total)
}

struct CellMasses<'a> {
    coords: &'a [f64],
    density: &'a [f64],
    bin_mean: bool,
}

impl<'a> CellMasses<'a> {
    fn new(coords: &'a [f64], density: &'a [f64], bin_mean: bool) -> Result<Self, &'static str> {
        if coords.is_empty() || coords.len() - usize::from(bin_mean) != density.len() {
            return Err("coordinates and density must describe the same cells");
        }
        Ok(Self {
            coords,
            density,
            bin_mean,
        })
    }

    fn mass(&self, i: usize) -> f64 {
        let height = if self.bin_mean {
            self.density[i]
        } else {
            0.5 * (self.density[i + 1] + self.density[i])
        };
        height * (self.coords[i + 1] - self.coords[i])
    }

    fn bin_masses(&self, edges: &[f64]) -> Vec<f64> {
        if edges.len() < 2 {
            return Vec::new();
        }
        // Match NumPy cumsum's sequential order, including its first value.
        let mut cumulative = Vec::with_capacity(self.coords.len());
        cumulative.push(0.0);
        if self.coords.len() > 1 {
            let mut sum = self.mass(0);
            cumulative.push(sum);
            for i in 1..self.coords.len() - 1 {
                sum += self.mass(i);
                cumulative.push(sum);
            }
        }
        let mut previous = interp(edges[0], self.coords, &cumulative);
        edges[1..]
            .iter()
            .map(|&edge| {
                let value = interp(edge, self.coords, &cumulative);
                let mass = value - previous;
                previous = value;
                mass
            })
            .collect()
    }
}

fn interp(query: f64, coords: &[f64], values: &[f64]) -> f64 {
    if coords.len() == 1 || query < coords[0] {
        return values[0];
    }
    if query.is_nan() {
        return query;
    }
    if query >= coords[coords.len() - 1] {
        return values[values.len() - 1];
    }
    let upper = coords.partition_point(|&x| x <= query);
    let lower = upper.saturating_sub(1);
    if upper == 0 || upper == coords.len() || coords[lower] == query {
        return values[lower];
    }
    let slope = (values[upper] - values[lower]) / (coords[upper] - coords[lower]);
    let at = |i| {
        // NumPy's scalar interpolation on the qualification platforms.
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            slope.mul_add(query - coords[i], values[i])
        } else {
            slope * (query - coords[i]) + values[i]
        }
    };
    let value = at(lower);
    if value.is_nan() {
        let retry = at(upper);
        if retry.is_nan() && values[lower] == values[upper] {
            return values[lower];
        }
        return retry;
    }
    value
}

fn peak(values: &[f64]) -> f64 {
    values
        .iter()
        .copied()
        .fold(0.0, |a, b| if a.is_nan() || a > b { a } else { b })
}

fn deviations(reference: &[f64], candidate: &[f64]) -> (f64, f64) {
    let mut absolute: Vec<_> = reference.iter().map(|v| v.abs()).collect();
    let total = pairwise_sum(&absolute);
    let reference_peak = peak(&absolute);
    if total <= 0.0 || total.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    for ((value, a), b) in absolute.iter_mut().zip(reference).zip(candidate) {
        *value = (b - a).abs();
    }
    (
        pairwise_sum(&absolute) / total,
        peak(&absolute) / reference_peak,
    )
}

#[pyfunction]
fn grid_midpoint_cells<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = contiguous("nodes", &nodes)?.to_vec();
    let edges = py
        .detach(move || midpoint_cells(&nodes))
        .map_err(PyValueError::new_err)?;
    Ok(edges.into_pyarray(py))
}

#[pyfunction]
fn grid_yield_and_centroid(
    py: Python<'_>,
    nodes: PyReadonlyArray1<'_, f64>,
    density: PyReadonlyArray1<'_, f64>,
    positive_only: bool,
) -> PyResult<(f64, f64)> {
    let nodes = contiguous("nodes", &nodes)?;
    let density = contiguous("density", &density)?;
    require_matching(nodes, density)?;
    let (nodes, density) = (nodes.to_vec(), density.to_vec());
    Ok(py.detach(move || moments(&nodes, &density, positive_only)))
}

#[pyfunction]
fn grid_bin_masses<'py>(
    py: Python<'py>,
    nodes: PyReadonlyArray1<'py, f64>,
    density: PyReadonlyArray1<'py, f64>,
    edges: PyReadonlyArray1<'py, f64>,
    bin_mean: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = contiguous("nodes", &nodes)?;
    let density = contiguous("density", &density)?;
    let edges = contiguous("edges", &edges)?;
    let (nodes, density, edges) = (nodes.to_vec(), density.to_vec(), edges.to_vec());
    let masses = py
        .detach(move || -> Result<_, &'static str> {
            let coords = cells(&nodes, bin_mean)?;
            Ok(CellMasses::new(&coords, &density, bin_mean)?.bin_masses(&edges))
        })
        .map_err(PyValueError::new_err)?;
    Ok(masses.into_pyarray(py))
}

#[pyfunction]
fn grid_histogram_deviation(
    py: Python<'_>,
    reference: PyReadonlyArray1<'_, f64>,
    candidate: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let reference = contiguous("reference", &reference)?;
    let candidate = contiguous("candidate", &candidate)?;
    require_matching(reference, candidate)?;
    let (reference, candidate) = (reference.to_vec(), candidate.to_vec());
    Ok(py.detach(move || deviations(&reference, &candidate)))
}

#[pyfunction]
fn grid_intrinsic_deviation(
    py: Python<'_>,
    reference_nodes: PyReadonlyArray1<'_, f64>,
    reference: PyReadonlyArray1<'_, f64>,
    candidate_cells: PyReadonlyArray1<'_, f64>,
    candidate: PyReadonlyArray1<'_, f64>,
    edges: PyReadonlyArray1<'_, f64>,
    bin_mean: bool,
) -> PyResult<(f64, f64, f64)> {
    let reference_nodes = contiguous("reference nodes", &reference_nodes)?;
    let reference = contiguous("reference density", &reference)?;
    let candidate_cells = contiguous("candidate cells", &candidate_cells)?;
    let candidate = contiguous("candidate density", &candidate)?;
    let edges = contiguous("diagnostic edges", &edges)?;
    let (reference_nodes, reference, candidate_cells, candidate, edges) = (
        reference_nodes.to_vec(),
        reference.to_vec(),
        candidate_cells.to_vec(),
        candidate.to_vec(),
        edges.to_vec(),
    );
    py.detach(move || -> Result<_, &'static str> {
        let ref_coords = cells(&reference_nodes, bin_mean)?;
        let ref_cells = CellMasses::new(&ref_coords, &reference, bin_mean)?;
        let cand_cells = CellMasses::new(&candidate_cells, &candidate, bin_mean)?;
        let ref_masses = ref_cells.bin_masses(&edges);
        let cand_masses = cand_cells.bin_masses(&edges);
        let (l1, worst) = deviations(&ref_masses, &cand_masses);
        let total = pairwise_sum(&ref_masses);
        let bound = if total > 0.0 {
            let interior = &edges[1..edges.len() - 1];
            let holding: Vec<_> = interior
                .iter()
                .map(|&edge| {
                    let index = ref_coords.partition_point(|&x| x <= edge).saturating_sub(1);
                    ref_cells.mass(index.min(ref_coords.len() - 2))
                })
                .collect();
            2.0 * pairwise_sum(&holding) / total
        } else {
            f64::NAN
        };
        Ok((l1, worst, bound))
    })
    .map_err(PyValueError::new_err)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(grid_midpoint_cells, module)?)?;
    module.add_function(wrap_pyfunction!(grid_yield_and_centroid, module)?)?;
    module.add_function(wrap_pyfunction!(grid_bin_masses, module)?)?;
    module.add_function(wrap_pyfunction!(grid_histogram_deviation, module)?)?;
    module.add_function(wrap_pyfunction!(grid_intrinsic_deviation, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clips_support_and_splits_cell_mass() {
        let coords = midpoint_cells(&[1.0, 5.0, 9.0]).unwrap();
        assert_eq!(coords, [0.0, 3.0, 7.0, 11.0]);
        let cells = CellMasses::new(&coords, &[0.0, 2.0, 0.0], true).unwrap();
        assert_eq!(
            cells.bin_masses(&[-2.0, 0.0, 3.0, 5.0, 7.0, 14.0]),
            [0.0, 0.0, 4.0, 4.0, 0.0]
        );
    }

    #[test]
    fn retains_centroid_rules_for_nonpositive_yield() {
        assert_eq!(moments(&[1.0, 3.0], &[-2.0, -2.0], false), (-4.0, 2.0));
        let (total, centroid) = moments(&[1.0, 3.0], &[-2.0, -2.0], true);
        assert_eq!(total, -4.0);
        assert!(centroid.is_nan());
        assert!(moments(&[], &[], false).1.is_nan());
    }
}
