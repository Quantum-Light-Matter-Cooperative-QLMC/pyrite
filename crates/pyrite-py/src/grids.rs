//! Bindings of the continuum energy-grid node placement
//! (`pyrite/_continuum_grid.py`), ported bit for bit by the `pyrite-core`
//! crate.
//!
//! One function per Python function, named `grids_` plus the Python name
//! without its leading underscore, plus the module constants. The material
//! lookups the Python functions perform (absorption edges, `case_endpoint_ev`,
//! `_medium_elements`, `_stack_floor_ev`, `continuum_refinement_marks`, and the
//! `RefinementMark` construction) stay in Python: every function here takes the
//! plain numbers and arrays those lookups produced. A mark is passed as a
//! `(kind, label, anchors_eV, first_eV, last_eV, spacing_eV, centred)` tuple,
//! the `RefinementMark` fields in order, with `anchors_eV` a C-contiguous
//! float64 array. Arrays must be C-contiguous with the expected dtype, else a
//! `ValueError` naming the argument. Errors map to the exception type the
//! Python twin raises (`ValueError`, or `OverflowError` where Python's
//! `int()` raises it).

use std::collections::BTreeMap;

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{
    PyIndexError, PyKeyError, PyMemoryError, PyOverflowError, PyValueError, PyZeroDivisionError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyTuple};

use pyrite_core::GridError;
use pyrite_core::continuum_grid::{
    self, CONTINUUM_LOG_STEP, CONTINUUM_RATIO, MERGE_FRACTION, Mark, RefineSummary,
};

use pyrite_core::energy_grid::{self, EnergyGridError};

use crate::common::{matrix, owned};

/// A `RefinementMark` as plain inputs: `(kind, label, anchors_eV, first_eV,
/// last_eV, spacing_eV, centred)`.
type PyMark<'py> = (
    String,
    String,
    PyReadonlyArray1<'py, f64>,
    f64,
    f64,
    f64,
    bool,
);

/// Map the kernel error to the exception the Python twin raises.
fn grid_err(err: GridError) -> PyErr {
    match err {
        GridError::NumInfinite | GridError::CountInfinite => {
            PyOverflowError::new_err(err.message())
        }
        _ => PyValueError::new_err(err.message()),
    }
}

/// Extract the mark tuples into owned [`Mark`] values (the anchor arrays are
/// copied, so nothing Python-owned is held across `py.detach`).
fn extract_marks(marks: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<Mark>> {
    let mut out = Vec::with_capacity(marks.len());
    for mark in marks {
        let (kind, label, anchors, first, last, spacing, centred): PyMark<'_> = mark.extract()?;
        let anchors = owned("mark_anchors_eV", &anchors)?;
        out.push(Mark {
            kind,
            label,
            anchors,
            first,
            last,
            spacing,
            centred,
        });
    }
    Ok(out)
}

/// Build the summary dict of a refinement, matching the keys of the Python
/// twin's early and full returns; `marks` adds the `marks` key of
/// `_refine_baseline` when given.
fn summary_dict<'py>(
    py: Python<'py>,
    summary: &RefineSummary,
    marks: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("baseline_nodes", summary.baseline_nodes)?;
    dict.set_item("added_nodes", summary.added_nodes)?;
    if !summary.early {
        dict.set_item("displaced_baseline_nodes", summary.displaced_baseline_nodes)?;
        dict.set_item("mark_nodes", summary.mark_nodes)?;
        dict.set_item("joined_anchor_pairs", summary.joined_anchor_pairs)?;
        dict.set_item("split_anchor_pairs", &summary.split_anchor_pairs)?;
    }
    if let Some(marks) = marks {
        dict.set_item("marks", marks)?;
    }
    Ok(dict)
}

/// `exp(x)` by a fixed-length Taylor sum (`_continuum_grid._exp_series`).
#[pyfunction]
#[pyo3(signature = (x, terms = 14))]
fn grids_exp_series(x: f64, terms: i64) -> f64 {
    // Python's range(1, terms + 1) is empty for terms < 1.
    let terms = usize::try_from(terms).unwrap_or(0);
    continuum_grid::exp_series(x, terms)
}

/// `floor * ratio**k` by repeated multiplication, closed exactly at `stop`
/// (`_continuum_grid._deterministic_geometric_nodes`).
#[pyfunction]
fn grids_deterministic_geometric_nodes<'py>(
    py: Python<'py>,
    floor: f64,
    stop: f64,
    ratio: f64,
) -> Bound<'py, PyArray1<f64>> {
    let nodes =
        py.detach(move || continuum_grid::deterministic_geometric_nodes(floor, stop, ratio));
    nodes.into_pyarray(py)
}

/// Geometric continuum nodes from the resolved `floor_ev` to `stop_ev`, `num`
/// of them (`_continuum_grid.geometric_continuum_grid` without the
/// `photon_continuum_floor_ev` lookup, which stays in Python).
#[pyfunction]
fn grids_geometric_continuum_grid<'py>(
    py: Python<'py>,
    floor_ev: f64,
    stop_ev: f64,
    num: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let nodes = py
        .detach(move || continuum_grid::geometric_continuum_grid(floor_ev, stop_ev, num))
        .map_err(grid_err)?;
    Ok(nodes.into_pyarray(py))
}

/// The baseline's own log step, `np.log(baseline[-1] / baseline[0]) /
/// (baseline.size - 1)` (the `log_step` line of `_continuum_grid.refined_continuum_grid`).
#[pyfunction]
fn grids_baseline_log_step(
    py: Python<'_>,
    baseline_ev: PyReadonlyArray1<'_, f64>,
) -> PyResult<f64> {
    let baseline = owned("baseline_ev", &baseline_ev)?;
    Ok(py.detach(move || continuum_grid::baseline_log_step(&baseline)))
}

/// Re-anchor centred pairs whose spans overlap
/// (`_continuum_grid._join_overlapping_pairs`). Returns the per-mark anchor
/// arrays and the re-anchored count.
#[pyfunction]
fn grids_join_overlapping_pairs<'py>(
    py: Python<'py>,
    marks: Vec<Bound<'_, PyAny>>,
    lo: f64,
    hi: f64,
) -> PyResult<(Vec<Bound<'py, PyArray1<f64>>>, usize)> {
    let marks = extract_marks(marks)?;
    let (anchors, joined) =
        py.detach(move || continuum_grid::join_overlapping_pairs(&marks, lo, hi));
    let arrays: Vec<Bound<'py, PyArray1<f64>>> =
        anchors.into_iter().map(|a| a.into_pyarray(py)).collect();
    Ok((arrays, joined))
}

/// The five arrays of `_split_mark_nodes`: `(anchors, anchor_guard, samples,
/// sample_guard, pairs)`.
type SplitArrays<'py> = (
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray2<f64>>,
);

/// Interior anchors, samples, their half-spacing guards, and anchor pairs
/// (`_continuum_grid._split_mark_nodes`): `(anchors, anchor_guard, samples,
/// sample_guard, pairs)` with `pairs` an `(n, 2)` array.
#[pyfunction]
fn grids_split_mark_nodes<'py>(
    py: Python<'py>,
    marks: Vec<Bound<'_, PyAny>>,
    lo: f64,
    hi: f64,
) -> PyResult<SplitArrays<'py>> {
    let marks = extract_marks(marks)?;
    let parts = py
        .detach(move || continuum_grid::split_mark_nodes(&marks, lo, hi))
        .map_err(grid_err)?;
    let pairs = matrix(
        py,
        parts.pairs.len(),
        2,
        parts.pairs.iter().flat_map(|p| [p.0, p.1]).collect(),
    )?;
    Ok((
        parts.anchors.into_pyarray(py),
        parts.anchor_guard.into_pyarray(py),
        parts.samples.into_pyarray(py),
        parts.sample_guard.into_pyarray(py),
        pairs,
    ))
}

/// Whether each value lies strictly between the two anchors of some pair
/// (`_continuum_grid._strictly_inside_pairs`); `pairs` is an `(n, 2)` array.
#[pyfunction]
fn grids_strictly_inside_pairs<'py>(
    py: Python<'py>,
    values: PyReadonlyArray1<'_, f64>,
    pairs: PyReadonlyArray2<'_, f64>,
) -> PyResult<Bound<'py, PyArray1<bool>>> {
    if pairs.shape()[1] != 2 {
        return Err(PyValueError::new_err("pairs must be an (n, 2) array"));
    }
    let values = owned("values", &values)?;
    let flat = owned("pairs", &pairs)?;
    let pairs: Vec<(f64, f64)> = flat
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| (chunk[0], chunk[1]))
        .collect();
    let out = py.detach(move || continuum_grid::strictly_inside_pairs(&values, &pairs));
    Ok(out.into_pyarray(py))
}

/// Merge refinement marks into a baseline grid (`_continuum_grid.refine_continuum_nodes`):
/// `(nodes, summary)`.
#[pyfunction]
fn grids_refine_continuum_nodes<'py>(
    py: Python<'py>,
    baseline_ev: PyReadonlyArray1<'_, f64>,
    marks: Vec<Bound<'_, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyDict>)> {
    let baseline = owned("baseline_ev", &baseline_ev)?;
    let marks = extract_marks(marks)?;
    let (nodes, summary) = py
        .detach(move || continuum_grid::refine_continuum_nodes(&baseline, &marks))
        .map_err(grid_err)?;
    let dict = summary_dict(py, &summary, None)?;
    Ok((nodes.into_pyarray(py), dict))
}

/// Refine a baseline grid at the given marks, reporting the mark count
/// (`_continuum_grid._refine_baseline` without the `continuum_refinement_marks`
/// lookup, which stays in Python): `(nodes, summary)` with the summary's
/// `marks` key.
#[pyfunction]
fn grids_refine_baseline<'py>(
    py: Python<'py>,
    baseline_ev: PyReadonlyArray1<'_, f64>,
    marks: Vec<Bound<'_, PyAny>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyDict>)> {
    let baseline = owned("baseline_ev", &baseline_ev)?;
    let marks = extract_marks(marks)?;
    let mark_count = marks.len();
    let (nodes, summary) = py
        .detach(move || continuum_grid::refine_continuum_nodes(&baseline, &marks))
        .map_err(grid_err)?;
    let dict = summary_dict(py, &summary, Some(mark_count))?;
    Ok((nodes.into_pyarray(py), dict))
}

/// The geometric baseline refined at edges and kinematic endpoints
/// (`_continuum_grid.refined_continuum_grid` without the material lookups):
/// `nodes`, or `(nodes, summary)` when `return_summary`.
#[pyfunction]
#[pyo3(signature = (floor_ev, stop_ev, num, marks, return_summary = false))]
fn grids_refined_continuum_grid<'py>(
    py: Python<'py>,
    floor_ev: f64,
    stop_ev: f64,
    num: f64,
    marks: Vec<Bound<'_, PyAny>>,
    return_summary: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let marks = extract_marks(marks)?;
    let mark_count = marks.len();
    let (nodes, summary) = py
        .detach(move || continuum_grid::refined_continuum_grid(floor_ev, stop_ev, num, &marks))
        .map_err(grid_err)?;
    let nodes = nodes.into_pyarray(py).into_any();
    if return_summary {
        let dict = summary_dict(py, &summary, Some(mark_count))?;
        Ok(PyTuple::new(py, [nodes, dict.into_any()])?.into_any())
    } else {
        Ok(nodes)
    }
}

/// Default continuum grid for one case (`_continuum_grid.automatic_continuum_grid`
/// without the `_stack_floor_ev` lookup and the mark construction, which stay
/// in Python): refined geometric nodes from `floor_ev` to one step past
/// `endpoint_ev`.
#[pyfunction]
fn grids_automatic_continuum_grid<'py>(
    py: Python<'py>,
    floor_ev: f64,
    endpoint_ev: f64,
    log_step: f64,
    marks: Vec<Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let marks = extract_marks(marks)?;
    let nodes = py
        .detach(move || {
            continuum_grid::automatic_continuum_grid(floor_ev, endpoint_ev, log_step, &marks)
        })
        .map_err(grid_err)?;
    Ok(nodes.into_pyarray(py))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("grids_CONTINUUM_LOG_STEP", CONTINUUM_LOG_STEP)?;
    m.add("grids_CONTINUUM_RATIO", CONTINUUM_RATIO)?;
    m.add("grids_MERGE_FRACTION", MERGE_FRACTION)?;
    m.add_function(wrap_pyfunction!(grids_exp_series, m)?)?;
    m.add_function(wrap_pyfunction!(grids_deterministic_geometric_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(grids_geometric_continuum_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_baseline_log_step, m)?)?;
    m.add_function(wrap_pyfunction!(grids_join_overlapping_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(grids_split_mark_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(grids_strictly_inside_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(grids_refine_continuum_nodes, m)?)?;
    m.add_function(wrap_pyfunction!(grids_refine_baseline, m)?)?;
    m.add_function(wrap_pyfunction!(grids_refined_continuum_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_automatic_continuum_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_coverage_energy, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_margined_stop, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_line_shift_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_spacing_num, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_cxr_start_e_v, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_floored_lattice_start_e_v, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_wide_brem_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_brem_grid_for_rows, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_representative_spacing, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_nested_uniform_ladder, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_ladder_grids, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_continuum_ladder_grids, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_reference_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_reference_axis, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_truncated_fraction, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_yield_and_centroid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_cells, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_bin_masses, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_histogram_deviation, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_intrinsic_bins, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_dominant_fwhm_e_v, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_float32_ulp, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_ulp_window_grid, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_cast_statistics, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_loglog_slope, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_observable_verdict, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_coarsest_consistent, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_richardson_acceptance, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_relative, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_relative_differences, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_spectrum_observables, m)?)?;
    m.add_function(wrap_pyfunction!(grids_energy_lineshape_deviation, m)?)?;
    Ok(())
}

fn energy_err(py: Python<'_>, error: EnergyGridError) -> PyErr {
    match error {
        EnergyGridError::Value(message) => PyValueError::new_err(message),
        EnergyGridError::Overflow(message) => PyOverflowError::new_err(message),
        EnergyGridError::ZeroDivision => PyZeroDivisionError::new_err("float division by zero"),
        EnergyGridError::Index => PyIndexError::new_err("grid index out of bounds"),
        EnergyGridError::Key(name) => PyKeyError::new_err(name),
        EnergyGridError::Memory => PyMemoryError::new_err("could not allocate grid"),
        EnergyGridError::CoverageShortfall => PyModule::import(py, "pyrite.energy_grid.bounds")
            .and_then(|module| module.getattr("CoverageGridTooNarrow")?.call0())
            .map_or_else(|error| error, PyErr::from_value),
        EnergyGridError::Continuum(error) => grid_err(error),
    }
}

type EnergyArray<'py> = PyReadonlyArray1<'py, f64>;
type EnergyNodes<'py> = Bound<'py, PyArray1<f64>>;

// Array inputs enter as float64, like the existing grid bindings. Copy even
// strided views so callers can pass e.g. every other node of a finer grid.
fn energy_values(array: &EnergyArray<'_>) -> Vec<f64> {
    array.as_array().iter().copied().collect()
}

fn energy_arrays(py: Python<'_>, arrays: Vec<Vec<f64>>) -> Vec<EnergyNodes<'_>> {
    arrays
        .into_iter()
        .map(|array| array.into_pyarray(py))
        .collect()
}

/// First coverage bin of a trapezoid integral (`bounds.coverage_energy`).
#[pyfunction]
#[pyo3(signature = (nodes, density, coverage = energy_grid::DEFAULT_COVERAGE, *, allow_shortfall = false))]
fn grids_energy_coverage_energy(
    py: Python<'_>,
    nodes: EnergyArray<'_>,
    density: EnergyArray<'_>,
    coverage: f64,
    allow_shortfall: bool,
) -> PyResult<f64> {
    let (nodes, density) = (energy_values(&nodes), energy_values(&density));
    py.detach(|| energy_grid::coverage_energy(&nodes, &density, coverage, allow_shortfall))
        .map_err(|e| energy_err(py, e))
}

/// Rounded safety-margin ceiling (`bounds.margined_stop`).
#[pyfunction]
#[pyo3(signature = (raw, margin = energy_grid::DEFAULT_MARGIN, round_to = energy_grid::DEFAULT_ROUND_EV))]
fn grids_energy_margined_stop(
    py: Python<'_>,
    raw: f64,
    margin: f64,
    round_to: f64,
) -> PyResult<f64> {
    energy_grid::margined_stop(raw, margin, round_to).map_err(|e| energy_err(py, e))
}

/// Fractional line-energy shift (`bounds.line_shift_fraction`).
/// Validation: beam-energy-spread-injection
#[pyfunction]
#[pyo3(signature = (energy_kev, spread, cos_theta = 0.0))]
fn grids_energy_line_shift_fraction(
    py: Python<'_>,
    energy_kev: f64,
    spread: f64,
    cos_theta: f64,
) -> PyResult<f64> {
    energy_grid::line_shift_fraction(energy_kev, spread, cos_theta).map_err(|e| energy_err(py, e))
}

/// Endpoint-inclusive point count (`bounds.spacing_num`).
#[pyfunction]
#[pyo3(signature = (start, stop, target = energy_grid::DEFAULT_SPACING_EV))]
fn grids_energy_spacing_num(
    py: Python<'_>,
    start: f64,
    stop: f64,
    target: f64,
) -> PyResult<Bound<'_, PyAny>> {
    let (intervals, endpoint) =
        energy_grid::spacing_num(start, stop, target).map_err(|e| energy_err(py, e))?;
    py.get_type::<PyInt>().call1((intervals,))?.add(endpoint)
}

/// Line grid start convention (`bounds.cxr_start_eV`).
#[pyfunction(name = "grids_energy_cxr_start_eV")]
fn grids_energy_cxr_start_e_v(energy_kev: f64) -> f64 {
    energy_grid::cxr_start_e_v(energy_kev)
}

/// First lattice point above a resolved floor (`floor.floored_lattice_start_eV`).
#[pyfunction(name = "grids_energy_floored_lattice_start_eV")]
fn grids_energy_floored_lattice_start_e_v(py: Python<'_>, floor: f64, step: f64) -> PyResult<f64> {
    energy_grid::floored_lattice_start_e_v(floor, step).map_err(|e| energy_err(py, e))
}

/// Diagnostic lattice from the resolved continuum floor (`derive.wide_brem_grid`).
#[pyfunction]
#[pyo3(signature = (floor, stop = None, step = energy_grid::WIDE_BREM_STEP_EV))]
fn grids_energy_wide_brem_grid(
    py: Python<'_>,
    floor: f64,
    stop: Option<f64>,
    step: f64,
) -> PyResult<EnergyNodes<'_>> {
    let stop = stop.unwrap_or(energy_grid::WIDE_BREM_STOP_EV);
    let grid = py
        .detach(|| energy_grid::wide_brem_grid(floor, stop, step))
        .map_err(|e| energy_err(py, e))?;
    Ok(grid.into_pyarray(py))
}

/// Worst-energy continuum limit (`derive._brem_grid_for_rows`).
#[pyfunction]
#[pyo3(signature = (rows, step = energy_grid::WIDE_BREM_STEP_EV))]
fn grids_energy_brem_grid_for_rows(
    py: Python<'_>,
    rows: Vec<(f64, f64)>,
    step: f64,
) -> PyResult<Bound<'_, PyDict>> {
    let (stop, raw, step) =
        energy_grid::brem_grid_for_rows(&rows, step).map_err(|e| energy_err(py, e))?;
    let result = PyDict::new(py);
    result.set_item("stop_eV", stop)?;
    result.set_item("raw_eV", raw)?;
    result.set_item("step_eV", step)?;
    Ok(result)
}

/// Largest gap of a finite, increasing axis (`convergence.representative_spacing`).
#[pyfunction]
fn grids_energy_representative_spacing(
    py: Python<'_>,
    nodes: numpy::PyReadonlyArrayDyn<'_, f64>,
) -> PyResult<f64> {
    if nodes.ndim() != 1 {
        return Err(PyValueError::new_err(
            "ladder grid must be 1-D with at least two nodes",
        ));
    }
    let nodes: Vec<_> = nodes.as_array().iter().copied().collect();
    py.detach(|| energy_grid::representative_spacing(&nodes))
        .map_err(|e| energy_err(py, e))
}

/// Exact-halving uniform rungs (`convergence.nested_uniform_ladder`).
#[pyfunction]
fn grids_energy_nested_uniform_ladder(
    py: Python<'_>,
    start: f64,
    stop: f64,
    spacing: f64,
    rungs: f64,
) -> PyResult<Vec<EnergyNodes<'_>>> {
    let grids = py
        .detach(|| energy_grid::nested_uniform_ladder(start, stop, spacing, rungs))
        .map_err(|e| energy_err(py, e))?;
    Ok(energy_arrays(py, grids))
}

/// Nested or independent rungs (`convergence_case.ladder_grids`).
#[pyfunction]
fn grids_energy_ladder_grids(
    py: Python<'_>,
    start: f64,
    stop: f64,
    spacings: Vec<f64>,
) -> PyResult<Vec<EnergyNodes<'_>>> {
    let grids = py
        .detach(|| energy_grid::ladder_grids(start, stop, &spacings))
        .map_err(|e| energy_err(py, e))?;
    Ok(energy_arrays(py, grids))
}

/// Continuum rungs after catalog lookup (`convergence_case.continuum_ladder_grids`).
#[pyfunction]
#[pyo3(signature = (floor, stop, counts, *, marks = None))]
fn grids_energy_continuum_ladder_grids<'py>(
    py: Python<'py>,
    floor: f64,
    stop: f64,
    counts: Vec<f64>,
    marks: Option<Vec<Vec<Bound<'py, PyAny>>>>,
) -> PyResult<Vec<EnergyNodes<'py>>> {
    let marks = marks
        .map(|rows| {
            rows.into_iter()
                .map(extract_marks)
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let grids = py
        .detach(|| energy_grid::continuum_ladder_grids(floor, stop, &counts, marks.as_deref()))
        .map_err(|e| energy_err(py, e))?;
    Ok(energy_arrays(py, grids))
}

/// Budgeted uniform reference (`convergence_case.reference_grid`).
#[pyfunction]
#[pyo3(signature = (start, stop, spacing, *, max_points))]
fn grids_energy_reference_grid(
    py: Python<'_>,
    start: f64,
    stop: f64,
    spacing: f64,
    max_points: f64,
) -> PyResult<(EnergyNodes<'_>, f64)> {
    let (grid, spacing) = py
        .detach(|| energy_grid::reference_grid(start, stop, spacing, max_points))
        .map_err(|e| energy_err(py, e))?;
    Ok((grid.into_pyarray(py), spacing))
}

/// Uniform reference through a ceiling (`bandwidth_check.reference_axis`).
#[pyfunction]
#[pyo3(signature = (measured, ceiling, *, spacing_ev = None))]
fn grids_energy_reference_axis<'py>(
    py: Python<'py>,
    measured: EnergyArray<'_>,
    ceiling: f64,
    spacing_ev: Option<f64>,
) -> PyResult<EnergyNodes<'py>> {
    let measured = energy_values(&measured);
    let nodes = py
        .detach(|| energy_grid::reference_axis(&measured, ceiling, spacing_ev))
        .map_err(|e| energy_err(py, e))?;
    Ok(nodes.into_pyarray(py))
}

/// Trapezoid mass above a cutoff (`bandwidth_check.truncated_fraction`).
#[pyfunction]
fn grids_energy_truncated_fraction(
    py: Python<'_>,
    nodes: EnergyArray<'_>,
    density: EnergyArray<'_>,
    stop: f64,
) -> PyResult<f64> {
    let (nodes, density) = (energy_values(&nodes), energy_values(&density));
    py.detach(|| energy_grid::truncated_fraction(&nodes, &density, stop))
        .map_err(|e| energy_err(py, e))
}

/// Yield and first moment (`bandwidth_check._yield_and_centroid`).
#[pyfunction]
fn grids_energy_yield_and_centroid(
    py: Python<'_>,
    nodes: EnergyArray<'_>,
    density: EnergyArray<'_>,
) -> PyResult<(f64, f64)> {
    let (nodes, density) = (energy_values(&nodes), energy_values(&density));
    py.detach(|| energy_grid::yield_and_centroid(&nodes, &density))
        .map_err(|e| energy_err(py, e))
}

/// Cell edges for the chosen quadrature (`bandwidth_check._cells`).
#[pyfunction]
fn grids_energy_cells<'py>(
    py: Python<'py>,
    nodes: EnergyArray<'_>,
    quadrature: &str,
) -> PyResult<EnergyNodes<'py>> {
    let nodes = energy_values(&nodes);
    let nodes = py
        .detach(|| energy_grid::cells(&nodes, quadrature == "bin-mean"))
        .map_err(|e| energy_err(py, e))?;
    Ok(nodes.into_pyarray(py))
}

/// Cumulative density interpolated onto histogram bins (`bandwidth_check._bin_masses`).
#[pyfunction]
#[pyo3(signature = (nodes, density, edges, *, quadrature = "node"))]
fn grids_energy_bin_masses<'py>(
    py: Python<'py>,
    nodes: EnergyArray<'_>,
    density: EnergyArray<'_>,
    edges: EnergyArray<'_>,
    quadrature: &str,
) -> PyResult<EnergyNodes<'py>> {
    let (nodes, density, edges) = (
        energy_values(&nodes),
        energy_values(&density),
        energy_values(&edges),
    );
    let masses = py
        .detach(|| energy_grid::bin_masses(&nodes, &density, &edges, quadrature == "bin-mean"))
        .map_err(|e| energy_err(py, e))?;
    Ok(masses.into_pyarray(py))
}

/// Normalized histogram differences (`bandwidth_check._histogram_deviation`).
#[pyfunction]
fn grids_energy_histogram_deviation<'py>(
    py: Python<'py>,
    reference: EnergyArray<'_>,
    candidate: EnergyArray<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let (reference, candidate) = (energy_values(&reference), energy_values(&candidate));
    let (l1, worst) = py
        .detach(|| energy_grid::histogram_deviation(&reference, &candidate))
        .map_err(|e| energy_err(py, e))?;
    let result = PyDict::new(py);
    result.set_item("l1_rel", l1)?;
    result.set_item("max_bin_rel", worst)?;
    Ok(result)
}

/// Candidate-aligned intrinsic bins (`bandwidth_check._intrinsic_bins`).
#[pyfunction]
#[pyo3(signature = (reference_nodes, reference, candidate_nodes, candidate, *, bin_ev = energy_grid::SHAPE_BIN_EV, quadrature = "node"))]
fn grids_energy_intrinsic_bins<'py>(
    py: Python<'py>,
    reference_nodes: EnergyArray<'_>,
    reference: EnergyArray<'_>,
    candidate_nodes: EnergyArray<'_>,
    candidate: EnergyArray<'_>,
    bin_ev: f64,
    quadrature: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let (reference_nodes, reference) = (energy_values(&reference_nodes), energy_values(&reference));
    let (candidate_nodes, candidate) = (energy_values(&candidate_nodes), energy_values(&candidate));
    let bins = py
        .detach(|| {
            energy_grid::intrinsic_bins(
                &reference_nodes,
                &reference,
                &candidate_nodes,
                &candidate,
                bin_ev,
                quadrature == "bin-mean",
            )
        })
        .map_err(|e| energy_err(py, e))?;
    let result = PyDict::new(py);
    result.set_item("bin_eV", bins.bin_ev)?;
    result.set_item("n_bins", bins.n_bins)?;
    result.set_item("l1_rel", bins.l1_rel)?;
    result.set_item("max_bin_rel", bins.max_bin_rel)?;
    result.set_item("reference_split_bound", bins.reference_split_bound)?;
    Ok(result)
}

/// Width at half the global maximum (`bandwidth_check._dominant_fwhm_eV`).
#[pyfunction(name = "grids_energy_dominant_fwhm_eV")]
fn grids_energy_dominant_fwhm_e_v(
    py: Python<'_>,
    nodes: EnergyArray<'_>,
    density: EnergyArray<'_>,
) -> PyResult<f64> {
    let (nodes, density) = (energy_values(&nodes), energy_values(&density));
    py.detach(|| energy_grid::dominant_fwhm_e_v(&nodes, &density))
        .map_err(|e| energy_err(py, e))
}

/// Float32 unit in the last place (`precision_ladder.float32_ulp`).
#[pyfunction]
fn grids_energy_float32_ulp(energy: f64) -> f64 {
    energy_grid::float32_ulp(energy)
}

/// Precision ladder window (`precision_ladder.ulp_window_grid`).
#[pyfunction]
#[pyo3(signature = (top, spacing_over_ulp, window, *, off_lattice = true))]
fn grids_energy_ulp_window_grid(
    py: Python<'_>,
    top: f64,
    spacing_over_ulp: f64,
    window: f64,
    off_lattice: bool,
) -> PyResult<EnergyNodes<'_>> {
    let grid = py
        .detach(|| energy_grid::ulp_window_grid(top, spacing_over_ulp, window, off_lattice))
        .map_err(|e| energy_err(py, e))?;
    Ok(grid.into_pyarray(py))
}

// Omission selects float32, while explicit None follows np.dtype(None).
struct EnergyDtype<'py>(Option<Bound<'py, PyAny>>);

impl<'py> FromPyObject<'_, 'py> for EnergyDtype<'py> {
    type Error = std::convert::Infallible;

    fn extract(value: Borrowed<'_, 'py, PyAny>) -> Result<Self, Self::Error> {
        Ok(Self(Some(value.to_owned())))
    }
}

/// Spacing distortion of a grid cast (`precision_ladder.cast_statistics`).
#[pyfunction]
#[pyo3(signature = (nodes, dtype = EnergyDtype(None)))]
fn grids_energy_cast_statistics<'py>(
    py: Python<'py>,
    nodes: EnergyArray<'_>,
    dtype: EnergyDtype<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let values = energy_values(&nodes);
    let stats = if let Some(dtype) = dtype.0 {
        // NumPy handles explicitly requested dtypes through its dtype protocol.
        let np = PyModule::import(py, "numpy")?;
        let dtype = np.getattr("dtype")?.call1((dtype,))?;
        let cast = nodes
            .as_any()
            .call_method1("astype", (&dtype,))?
            .call_method1("astype", ("float64",))?;
        if values.len() < 2 {
            return Err(PyValueError::new_err("zero-size array reduction"));
        }
        let cast = energy_values(&cast.extract::<EnergyArray<'_>>()?);
        let maximum = nodes.as_any().call_method0("max")?;
        let cast_max = dtype.getattr("type")?.call1((maximum,))?;
        let ulp = np.getattr("spacing")?.call1((cast_max,))?.extract()?;
        py.detach(|| energy_grid::cast_statistics(&values, &cast, ulp))
    } else {
        py.detach(|| energy_grid::float32_cast_statistics(&values))
    }
    .map_err(|e| energy_err(py, e))?;
    let result = PyDict::new(py);
    result.set_item("spacing_eV", stats.spacing_ev)?;
    result.set_item("spacing_over_ulp", stats.spacing_over_ulp)?;
    result.set_item("collapsed_intervals", stats.collapsed_intervals)?;
    result.set_item(
        "min_cast_step_over_spacing",
        stats.min_cast_step_over_spacing,
    )?;
    result.set_item(
        "max_cast_step_over_spacing",
        stats.max_cast_step_over_spacing,
    )?;
    result.set_item(
        "max_node_shift_over_spacing",
        stats.max_node_shift_over_spacing,
    )?;
    Ok(result)
}

/// Degree-one log-log fit (`precision_ladder._loglog_slope`). NumPy supplies
/// the LAPACK fit to preserve the reference's least-squares rounding.
#[pyfunction]
fn grids_energy_loglog_slope(py: Python<'_>, ratios: Vec<f64>, values: Vec<f64>) -> PyResult<f64> {
    let fit = energy_grid::loglog_slope(&ratios, &values).map_err(|e| energy_err(py, e))?;
    let Some(fit) = fit else {
        return Ok(f64::NAN);
    };
    let np = PyModule::import(py, "numpy")?;
    let lhs = matrix(py, fit.rhs.len(), 2, fit.lhs)?;
    let result = np.getattr("linalg")?.getattr("lstsq")?.call1((
        lhs,
        fit.rhs.into_pyarray(py),
        fit.rcond,
    ))?;
    if result.get_item(2)?.extract::<usize>()? != 2 {
        let warning = np.getattr("exceptions")?.getattr("RankWarning")?;
        PyModule::import(py, "warnings")?
            .getattr("warn")?
            .call1(("Polyfit may be poorly conditioned", warning))?;
    }
    let slope: f64 = result.get_item(0)?.get_item(0)?.extract()?;
    Ok(slope / fit.slope_scale)
}

fn energy_verdict_dict<'py>(
    py: Python<'py>,
    name: &str,
    verdict: &energy_grid::ObservableVerdict,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("name", name)?;
    result.set_item("coarse_change", verdict.coarse_change)?;
    result.set_item("fine_change", verdict.fine_change)?;
    result.set_item("tolerance", verdict.tolerance)?;
    result.set_item("accepted", verdict.accepted)?;
    result.set_item("reason", verdict.reason)?;
    Ok(result)
}

/// Observable's Richardson verdict (`convergence._observable_verdict`).
#[pyfunction]
#[pyo3(signature = (name, values, *, rtol, atol, near_zero))]
fn grids_energy_observable_verdict<'py>(
    py: Python<'py>,
    name: &str,
    values: Vec<f64>,
    rtol: f64,
    atol: f64,
    near_zero: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let values = values
        .try_into()
        .map_err(|_| PyValueError::new_err("expected exactly three observable values"))?;
    energy_verdict_dict(
        py,
        name,
        &energy_grid::observable_verdict(values, rtol, atol, near_zero),
    )
}

/// Passing suffix of the ladder (`convergence._coarsest_consistent`).
#[pyfunction]
fn grids_energy_coarsest_consistent(
    py: Python<'_>,
    spacings: Vec<f64>,
    passed: Vec<bool>,
) -> PyResult<Option<f64>> {
    energy_grid::coarsest_consistent(&spacings, &passed).map_err(|e| energy_err(py, e))
}

fn energy_dict<'py, V>(
    py: Python<'py>,
    items: impl IntoIterator<Item = (impl AsRef<str>, V)>,
) -> PyResult<Bound<'py, PyDict>>
where
    V: IntoPyObject<'py>,
{
    let result = PyDict::new(py);
    for (name, value) in items {
        result.set_item(name.as_ref(), value)?;
    }
    Ok(result)
}

/// Richardson ladder report on `(spacing_eV, observables)` pairs
/// (`convergence.richardson_acceptance`). The caller retains its rung metadata.
#[pyfunction]
#[pyo3(signature = (rungs, *, rtol = None, atol = None, gated = None, diagnostics = None, yield_floor = energy_grid::DEFAULT_YIELD_FLOOR))]
fn grids_energy_richardson_acceptance<'py>(
    py: Python<'py>,
    rungs: Vec<energy_grid::Rung>,
    rtol: Option<BTreeMap<String, f64>>,
    atol: Option<BTreeMap<String, f64>>,
    gated: Option<&Bound<'_, PyDict>>,
    diagnostics: Option<&Bound<'_, PyDict>>,
    yield_floor: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let custom_gated: Option<Vec<(String, String)>> = gated
        .map(|map| {
            map.iter()
                .map(|(name, category)| Ok((name.extract()?, category.extract()?)))
                .collect::<PyResult<_>>()
        })
        .transpose()?;
    let custom_gated: Option<Vec<_>> = custom_gated.as_ref().map(|items| {
        items
            .iter()
            .map(|(key, value)| (key.as_str(), value.as_str()))
            .collect()
    });
    let gated = custom_gated
        .as_deref()
        .unwrap_or(&energy_grid::GATED_OBSERVABLES);
    let custom_diagnostics: Option<Vec<(String, f64)>> = diagnostics
        .map(|map| {
            map.iter()
                .map(|(name, value)| Ok((name.extract()?, value.extract()?)))
                .collect::<PyResult<_>>()
        })
        .transpose()?;
    let custom_diagnostics: Option<Vec<_>> = custom_diagnostics.as_ref().map(|items| {
        items
            .iter()
            .map(|(key, value)| (key.as_str(), *value))
            .collect()
    });
    let diagnostics = custom_diagnostics
        .as_deref()
        .unwrap_or(&energy_grid::DIAGNOSTIC_OBSERVABLES);
    let report = py
        .detach(|| {
            energy_grid::richardson_acceptance(
                &rungs,
                &rtol.unwrap_or_default(),
                &atol.unwrap_or_default(),
                gated,
                diagnostics,
                yield_floor,
            )
        })
        .map_err(|e| energy_err(py, e))?;
    let mut triples = Vec::new();
    for triple in &report.triples {
        let dict = PyDict::new(py);
        let observables = triple
            .observables
            .iter()
            .zip(gated)
            .map(|(verdict, &(name, _))| energy_verdict_dict(py, name, verdict))
            .collect::<PyResult<Vec<_>>>()?;
        dict.set_item("spacing_eV", triple.spacing_ev)?;
        dict.set_item("accepted", triple.accepted)?;
        dict.set_item("observables", PyTuple::new(py, observables)?)?;
        triples.push(dict);
    }
    let result = PyDict::new(py);
    result.set_item("triples", PyTuple::new(py, triples)?)?;
    result.set_item("accepted_spacing_eV", report.accepted_spacing_ev)?;
    result.set_item("rtol", energy_dict(py, report.rtol)?)?;
    result.set_item(
        "observable_accepted_spacing_eV",
        energy_dict(py, report.observable_accepted_spacing_ev)?,
    )?;
    result.set_item(
        "diagnostic_accepted_spacing_eV",
        energy_dict(py, report.diagnostic_accepted_spacing_ev)?,
    )?;
    Ok(result)
}

/// Relative difference (`convergence._relative`, or `bandwidth_check._relative`
/// with `signed=True`).
#[pyfunction]
#[pyo3(signature = (candidate, reference, *, signed = false))]
fn grids_energy_relative(candidate: f64, reference: f64, signed: bool) -> f64 {
    if signed {
        energy_grid::bandwidth_relative(candidate, reference)
    } else {
        energy_grid::relative(candidate, reference)
    }
}

/// Per-observable relative errors (`convergence_case._relative_differences`).
#[pyfunction]
fn grids_energy_relative_differences<'py>(
    py: Python<'py>,
    candidate: BTreeMap<String, f64>,
    reference: &Bound<'_, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    let reference = reference
        .iter()
        .map(|(name, value)| Ok((name.extract()?, value.extract()?)))
        .collect::<PyResult<Vec<_>>>()?;
    energy_dict(
        py,
        energy_grid::relative_differences(&candidate, &reference),
    )
}

/// Line and continuum observables (`convergence.spectrum_observables`), with
/// optional pre-scored `(name, line, continuum)` arrays from detector responses.
#[pyfunction]
#[pyo3(signature = (nodes, cxr, background, *, rel_prominence = energy_grid::DEFAULT_PROMINENCE, scored = None))]
fn grids_energy_spectrum_observables<'py>(
    py: Python<'py>,
    nodes: EnergyArray<'_>,
    cxr: EnergyArray<'_>,
    background: EnergyArray<'_>,
    rel_prominence: f64,
    scored: Option<Vec<(String, EnergyArray<'_>, EnergyArray<'_>)>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (nodes, cxr, background) = (
        energy_values(&nodes),
        energy_values(&cxr),
        energy_values(&background),
    );
    let metrics = py
        .detach(|| energy_grid::spectrum_observables(&nodes, &cxr, &background, rel_prominence))
        .map_err(|e| energy_err(py, e))?;
    let result = energy_dict(
        py,
        [
            ("yield", metrics.yield_value),
            ("centroid_eV", metrics.centroid_ev),
            ("continuum_yield", metrics.continuum_yield),
            ("continuum_centroid_eV", metrics.continuum_centroid_ev),
            ("fwhm_eV", metrics.fwhm_ev),
            ("line_background_ratio", metrics.line_background_ratio),
        ],
    )?;
    for (name, line, continuum) in scored.into_iter().flatten() {
        let (line, continuum) = (energy_values(&line), energy_values(&continuum));
        let (line, continuum) = py
            .detach(|| {
                Ok((
                    energy_grid::detected_yield(&nodes, &line)?,
                    energy_grid::detected_yield(&nodes, &continuum)?,
                ))
            })
            .map_err(|e| energy_err(py, e))?;
        result.set_item(&name, line)?;
        let stem = name.strip_suffix("_counts").unwrap_or(&name);
        result.set_item(format!("{stem}_continuum_counts"), continuum)?;
    }
    Ok(result)
}

/// Line-shape errors (`convergence.lineshape_deviation`).
#[pyfunction]
#[pyo3(signature = (nodes, reference, candidate, *, candidate_nodes = None, rel_prominence = energy_grid::DEFAULT_PROMINENCE))]
fn grids_energy_lineshape_deviation<'py>(
    py: Python<'py>,
    nodes: EnergyArray<'_>,
    reference: EnergyArray<'_>,
    candidate: EnergyArray<'_>,
    candidate_nodes: Option<EnergyArray<'_>>,
    rel_prominence: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let (nodes, reference, candidate) = (
        energy_values(&nodes),
        energy_values(&reference),
        energy_values(&candidate),
    );
    let candidate_nodes = candidate_nodes.as_ref().map(energy_values);
    let values = py
        .detach(|| {
            energy_grid::lineshape_deviation(
                &nodes,
                &reference,
                &candidate,
                candidate_nodes.as_deref(),
                rel_prominence,
            )
        })
        .map_err(|e| energy_err(py, e))?;
    energy_dict(
        py,
        [
            "yield_rel",
            "centroid_shift_eV",
            "fwhm_rel",
            "max_pointwise_rel",
        ]
        .into_iter()
        .zip(values),
    )
}
