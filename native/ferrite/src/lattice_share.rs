//! Lattice-share interpolation from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Sources: crates/pyrite-spectrum/src/lattice_share.rs and crates/pyrite-py/src/spectrum_host.rs.
//! Validation: brem-lattice-coherent-fraction

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

/// Match NumPy's sum over the contiguous photon axis.
/// Adapted from numpy/_core/src/umath/loops_utils.h.src, NumPy Developers (BSD-3-Clause).
/// See LICENSE-NUMPY.
fn pairwise_sum(values: &[f64]) -> f64 {
    const BLOCK: usize = 128;
    if values.len() < 8 {
        return values.iter().copied().fold(-0.0, |sum, x| sum + x);
    }
    if values.len() <= BLOCK {
        let mut accum = [0.0; 8];
        accum.copy_from_slice(&values[..8]);
        let chunks = values[8..].chunks_exact(8);
        let remainder = chunks.remainder();
        for chunk in chunks {
            for (sum, &x) in accum.iter_mut().zip(chunk) {
                *sum += x;
            }
        }
        let sum = ((accum[0] + accum[1]) + (accum[2] + accum[3]))
            + ((accum[4] + accum[5]) + (accum[6] + accum[7]));
        return remainder.iter().copied().fold(sum, |sum, x| sum + x);
    }
    let mid = (values.len() / 2) & !7;
    pairwise_sum(&values[..mid]) + pairwise_sum(&values[mid..])
}

fn left_bracket(nodes: &[f64], value: f64) -> usize {
    let upper = if value.is_nan() {
        nodes.len()
    } else {
        nodes.partition_point(|&x| x < value)
    };
    upper.saturating_sub(1).min(nodes.len() - 2)
}

/// The kinetic-energy cell and logarithmic interpolation fraction.
struct EnergyBracket {
    index: usize,
    fraction: f64,
}

impl EnergyBracket {
    fn new(log_t_nodes: &[f64], log_t: f64) -> Option<Self> {
        if !(log_t_nodes[0] <= log_t && log_t <= log_t_nodes[log_t_nodes.len() - 1]) {
            return None;
        }
        let index = left_bracket(log_t_nodes, log_t);
        let fraction = (log_t - log_t_nodes[index]) / (log_t_nodes[index + 1] - log_t_nodes[index]);
        Some(Self { index, fraction })
    }
}

fn interpolate_mass(a: &[f64], b: &[f64], w: f64, out: &mut Vec<f64>) {
    let ta = pairwise_sum(a);
    let tb = pairwise_sum(b);
    let both = ta > 0.0 && tb > 0.0;
    let total = if both {
        ((1.0 - w) * ta.ln() + w * tb.ln()).exp()
    } else {
        (1.0 - w) * ta + w * tb
    };
    for (&a, &b) in a.iter().zip(b) {
        let shape_a = if ta > 0.0 { a / ta } else { 0.0 };
        let shape_b = if tb > 0.0 { b / tb } else { 0.0 };
        let shape = if both {
            (1.0 - w) * shape_a + w * shape_b
        } else if ta > 0.0 {
            shape_a
        } else {
            shape_b
        };
        out.push(total * shape);
    }
}

fn kernel_at_t(
    mass: &[f64],
    dims: [usize; 4],
    rows: impl ExactSizeIterator<Item = usize>,
    bracket: EnergyBracket,
) -> Vec<f64> {
    let [_, nt, ntheta, nx] = dims;
    let panel_len = ntheta * nx;
    let mut out = Vec::with_capacity(rows.len() * panel_len);
    for row in rows {
        let start = (row * nt + bracket.index) * panel_len;
        let a = &mass[start..start + panel_len];
        let b = &mass[start + panel_len..start + 2 * panel_len];
        for (a, b) in a.chunks_exact(nx).zip(b.chunks_exact(nx)) {
            interpolate_mass(a, b, bracket.fraction, &mut out);
        }
    }
    out
}

fn checked_mass_dims(
    mass: &PyReadonlyArray4<'_, f64>,
    log_t_nodes: &[f64],
) -> PyResult<[usize; 4]> {
    let dims = mass.shape();
    let [ng, nt, ntheta, nx] = [dims[0], dims[1], dims[2], dims[3]];
    if ng < 2 || nt < 2 || ntheta == 0 || nx < 2 || log_t_nodes.len() != nt {
        return Err(PyValueError::new_err(
            "mass and kinetic-energy nodes must describe a matching kernel grid",
        ));
    }
    Ok([ng, nt, ntheta, nx])
}

#[pyfunction]
pub(crate) fn spectrum_host_kernel_at_t<'py>(
    py: Python<'py>,
    mass: PyReadonlyArray4<'_, f64>,
    log_t_nodes: PyReadonlyArray1<'_, f64>,
    rows: Option<PyReadonlyArray1<'_, i64>>,
    log_t: f64,
) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
    let log_t_nodes = contiguous("log_t_nodes", &log_t_nodes)?;
    let dims = checked_mass_dims(&mass, log_t_nodes)?;
    let mass = contiguous("mass", &mass)?;
    let Some(bracket) = EnergyBracket::new(log_t_nodes, log_t) else {
        return Ok(None);
    };
    let [ng, _, ntheta, nx] = dims;
    let (size, values) = if let Some(rows) = &rows {
        let rows = contiguous("rows", rows)?;
        if rows.iter().any(|&row| row < 0 || row as u64 >= ng as u64) {
            return Err(PyValueError::new_err("rows must index the kernel g axis"));
        }
        let values = kernel_at_t(mass, dims, rows.iter().map(|&row| row as usize), bracket);
        (rows.len(), values)
    } else {
        (ng, kernel_at_t(mass, dims, 0..ng, bracket))
    };
    Ok(Some(values.into_pyarray(py).reshape([size, ntheta, nx])?))
}

struct ProfileGrid<'a> {
    mass: &'a [f64],
    dims: [usize; 4],
    g_nodes: &'a [f64],
    x_edges: &'a [f64],
    angle_denominator: &'a [f64],
    beta: f64,
    hbarc: f64,
}

/// Interpolate adjacent photon nodes from each of the two selected g panels.
fn profile_density(
    centres: &[f64],
    edge: f64,
    a: &[f64],
    b: &[f64],
    weight: f64,
    scale: f64,
    photon: f64,
) -> f64 {
    let x = photon / scale;
    let j = left_bracket(centres, x);
    let f = ((x - centres[j]) / (centres[j + 1] - centres[j])).clamp(0.0, 1.0);
    let at_a = (1.0 - f) * a[j] + f * a[j + 1];
    let at_b = (1.0 - f) * b[j] + f * b[j + 1];
    let inside = f64::from(x <= edge);
    ((1.0 - weight) * at_a + weight * at_b) * inside / scale
}

fn share_profiles(
    grid: &ProfileGrid<'_>,
    bracket: EnergyBracket,
    g: &[f64],
    selected: &[usize],
    photons: &[f64],
) -> PyResult<Vec<f64>> {
    let [_, _, ntheta, nx] = grid.dims;
    let nx_theta = ntheta * nx;
    let output_len = selected
        .len()
        .checked_mul(ntheta)
        .and_then(|rows| rows.checked_mul(photons.len()))
        .ok_or_else(|| PyValueError::new_err("too many profile values"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(output_len)
        .map_err(|_| PyValueError::new_err("too many profile values"))?;
    if photons.is_empty() {
        return Ok(out);
    }
    let log_nodes: Vec<f64> = grid.g_nodes.iter().map(|x| x.ln()).collect();
    let brackets: Vec<(usize, f64)> = selected
        .iter()
        .map(|&row| {
            let log_g = g[row].ln();
            let i = left_bracket(&log_nodes, log_g);
            let weight = (log_g - log_nodes[i]) / (log_nodes[i + 1] - log_nodes[i]);
            (i, weight)
        })
        .collect();
    let mut nodes: Vec<usize> = brackets.iter().flat_map(|&(i, _)| [i, i + 1]).collect();
    nodes.sort_unstable();
    nodes.dedup();
    let mut rho = kernel_at_t(grid.mass, grid.dims, nodes.iter().copied(), bracket);
    let widths: Vec<f64> = grid
        .x_edges
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .collect();
    for row in rho.chunks_exact_mut(nx) {
        for (value, &width) in row.iter_mut().zip(&widths) {
            *value /= width;
        }
    }
    let centres: Vec<f64> = grid
        .x_edges
        .windows(2)
        .map(|pair| 0.5 * (pair[0] + pair[1]))
        .collect();
    let edge = grid.x_edges[nx];
    for (&row, (i, weight)) in selected.iter().zip(brackets) {
        let node = nodes.partition_point(|&n| n < i);
        let first = node * nx_theta;
        let a = &rho[first..first + nx_theta];
        let b = &rho[first + nx_theta..first + 2 * nx_theta];
        let numerator = grid.hbarc * g[row] * grid.beta;
        for ((a, b), &denominator) in a
            .chunks_exact(nx)
            .zip(b.chunks_exact(nx))
            .zip(grid.angle_denominator)
        {
            let scale = numerator / denominator;
            out.extend(
                photons
                    .iter()
                    .map(|&photon| profile_density(&centres, edge, a, b, weight, scale, photon)),
            );
        }
    }
    Ok(out)
}

type ProfileArrays<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray3<f64>>);

/// Borrow the read-only C-contiguous mass table under the GIL.
/// The caller supplies NumPy-computed kinetic-energy logarithms, beta and
/// angle denominators to preserve the exact energy and photon-support cuts.
#[pyfunction]
#[pyo3(signature = (g_nodes, g, log_t_nodes, mass, x_edges, angle_denominator, beta, hbarc, log_t, photons, used=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectrum_host_share_profiles<'py>(
    py: Python<'py>,
    g_nodes: PyReadonlyArray1<'_, f64>,
    g: PyReadonlyArray1<'_, f64>,
    log_t_nodes: PyReadonlyArray1<'_, f64>,
    mass: PyReadonlyArray4<'_, f64>,
    x_edges: PyReadonlyArray1<'_, f64>,
    angle_denominator: PyReadonlyArray1<'_, f64>,
    beta: f64,
    hbarc: f64,
    log_t: f64,
    photons: PyReadonlyArray1<'_, f64>,
    used: Option<PyReadonlyArray1<'_, bool>>,
) -> PyResult<Option<ProfileArrays<'py>>> {
    let log_t_nodes = contiguous("log_t_nodes", &log_t_nodes)?;
    let dims = checked_mass_dims(&mass, log_t_nodes)?;
    let [ng, _, ntheta, nx] = dims;
    let g_nodes = contiguous("g_nodes", &g_nodes)?;
    let g = contiguous("g", &g)?;
    let x_edges = contiguous("x_edges", &x_edges)?;
    let angle_denominator = contiguous("angle_denominator", &angle_denominator)?;
    let photons = contiguous("photons", &photons)?;
    let used = used
        .as_ref()
        .map(|array| contiguous("used", array))
        .transpose()?;
    if g_nodes.len() != ng || x_edges.len() != nx + 1 || angle_denominator.len() != ntheta {
        return Err(PyValueError::new_err("axes must match the kernel grid"));
    }
    if used.is_some_and(|mask| mask.len() != g.len()) {
        return Err(PyValueError::new_err("used mask must match g"));
    }
    let grid = ProfileGrid {
        mass: contiguous("mass", &mass)?,
        dims,
        g_nodes,
        x_edges,
        angle_denominator,
        beta,
        hbarc,
    };
    let Some(bracket) = EnergyBracket::new(log_t_nodes, log_t) else {
        return Ok(None);
    };
    let selected: Vec<usize> = (0..g.len())
        .filter(|&i| {
            g_nodes[0] <= g[i] && g[i] <= g_nodes[ng - 1] && used.is_none_or(|mask| mask[i])
        })
        .collect();
    if selected.is_empty() {
        return Ok(None);
    }
    let dens = share_profiles(&grid, bracket, g, &selected, photons)?;
    let shape = [selected.len(), ntheta, photons.len()];
    let selected: Vec<i64> = selected.into_iter().map(|i| i as i64).collect();
    Ok(Some((
        selected.into_pyarray(py),
        dens.into_pyarray(py).reshape(shape)?,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_mass_when_one_energy_node_is_empty() {
        let mut out = Vec::new();
        interpolate_mass(&[0.0, 0.0], &[1.0, 3.0], 0.25, &mut out);
        assert_eq!(out, [0.25, 0.75]);
    }
}

/// Integrate DDCS on the selected incident-energy rows. The angle coefficients
/// come from the NumPy caller's piecewise-linear solid-angle rule.
#[pyfunction]
pub(crate) fn spectrum_host_share_integrals<'py>(
    py: Python<'py>,
    ddcs: PyReadonlyArray3<'_, f64>,
    touched: PyReadonlyArray1<'_, bool>,
    geometry: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let [nt, nk, ntheta] = [ddcs.shape()[0], ddcs.shape()[1], ddcs.shape()[2]];
    if ntheta == 0 || geometry.shape() != [3, ntheta - 1] || touched.len() != nt {
        return Err(PyValueError::new_err(
            "touched and geometry must match ddcs axes",
        ));
    }
    let ddcs = contiguous("ddcs", &ddcs)?;
    let touched = contiguous("touched", &touched)?;
    let geometry = contiguous("geometry", &geometry)?;
    let mut terms = vec![0.0; ntheta - 1];
    let mut out = Vec::new();
    let count = nt
        .checked_mul(nk)
        .ok_or_else(|| PyValueError::new_err("too many DDCS rows"))?;
    out.try_reserve_exact(count)
        .map_err(|_| PyValueError::new_err("too many DDCS rows"))?;
    for (&active, row) in touched.iter().zip(ddcs.chunks((nk * ntheta).max(1))) {
        for values in row.chunks_exact(ntheta) {
            let value = if active {
                let n = terms.len();
                for (i, term) in terms.iter_mut().enumerate() {
                    let a = values[i];
                    let b = values[i + 1];
                    *term = a * geometry[n + i] + (b - a) / geometry[i] * geometry[2 * n + i];
                }
                (2.0 * std::f64::consts::PI) * (0.0 + pairwise_sum(&terms))
            } else {
                0.0
            };
            out.push(value);
        }
    }
    out.into_pyarray(py).reshape([nt, nk])
}

/// Interpolate all photon columns, writing in the table's (k, theta) order.
#[pyfunction]
pub(crate) fn spectrum_host_share_theta_delta<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'_, f64>,
    nodes: PyReadonlyArray1<'_, f64>,
    delta: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let [nrows, nk] = [delta.shape()[0], delta.shape()[1]];
    let theta = contiguous("theta", &theta)?;
    let nodes = contiguous("nodes", &nodes)?;
    let delta = contiguous("delta", &delta)?;
    if nodes.is_empty()
        || nodes.len() != nrows
        || nodes.iter().any(|v| !v.is_finite())
        || nodes.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(PyValueError::new_err(
            "delta rows must match finite, increasing theta nodes",
        ));
    }
    let count = theta
        .len()
        .checked_mul(nk)
        .ok_or_else(|| PyValueError::new_err("too many angular corrections"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| PyValueError::new_err("too many angular corrections"))?;
    let brackets: Vec<_> = theta
        .iter()
        .map(|&x| nodes.partition_point(|&node| node <= x).saturating_sub(1))
        .collect();
    for k in 0..nk {
        for (&x, &j) in theta.iter().zip(&brackets) {
            let a = delta[j * nk + k];
            let y = if nodes.len() == 1 || j == nodes.len() - 1 || x <= nodes[j] {
                a
            } else if x.is_nan() {
                x
            } else {
                let b = delta[(j + 1) * nk + k];
                let slope = (b - a) / (nodes[j + 1] - nodes[j]);
                let mut y = slope * (x - nodes[j]) + a;
                if y.is_nan() {
                    y = slope * (x - nodes[j + 1]) + b;
                    if y.is_nan() && a == b {
                        y = a;
                    }
                }
                y
            };
            out.push(y);
        }
    }
    out.into_pyarray(py).reshape([nk, theta.len()])
}
