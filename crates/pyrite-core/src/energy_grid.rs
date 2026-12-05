//! Numerical kernels from `pyrite.energy_grid`, operating on resolved numbers
//! and one-dimensional arrays. Catalogs, transport, detector scoring, and
//! artifact construction stay with their Python callers.

use pyrite_reference::{Site, fma, maximum as np_max, minimum as np_min};

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;

use crate::GridError;
use crate::continuum_grid::{self, Mark};

// Defaults and physical constants of the Python twins. Also used by bindings.
/// Default coverage of `bounds.coverage_energy`.
pub const DEFAULT_COVERAGE: f64 = 0.9;
/// Default margin of `bounds.margined_stop`.
pub const DEFAULT_MARGIN: f64 = 0.15;
/// Default rounding quantum of `bounds.margined_stop`, in eV.
pub const DEFAULT_ROUND_EV: f64 = 100.0;
/// Default spacing of `bounds.spacing_num`, in eV.
pub const DEFAULT_SPACING_EV: f64 = 3.0;
/// Default ceiling of `derive.wide_brem_grid`, in eV.
pub const WIDE_BREM_STOP_EV: f64 = 40_000.0;
/// Default lattice spacing of `derive.wide_brem_grid`, in eV.
pub const WIDE_BREM_STEP_EV: f64 = 25.0;
/// Default relative line prominence in `convergence.lineshape_deviation`.
pub const DEFAULT_PROMINENCE: f64 = 0.03;
/// Default shape bin width of `bandwidth_check.shape_and_counts`, in eV.
pub const SHAPE_BIN_EV: f64 = 100.0;
/// Near-zero yield and default absolute yield tolerance in `convergence`.
pub const DEFAULT_YIELD_FLOOR: f64 = 1.0e-15;
const ELECTRON_REST_KEV: f64 = f64::from_bits(0x407f_effb_b3b7_fdde);
const LADDER_HALVING_RTOL: f64 = 1.0e-12;
const NOISE_FRACTION: f64 = 0.1;
const INTRINSIC_RTOL: f64 = 1.0e-3;
const DETECTED_RTOL: f64 = 1.0e-2;
const SHAPE_RTOL: f64 = 1.0e-2;
const SHAPE_DIAGNOSTIC_RTOL: f64 = 1.0e-3;
const LATTICE_TOP_OFFSET_ULPS: f64 = 0.3819660112501051;
const LATTICE_SPACING_STRETCH: f64 = 1.0 / (1000.0 * std::f64::consts::PI);

const HARNESS_RTOL: [(&str, f64); 3] = [
    ("intrinsic_source", INTRINSIC_RTOL),
    ("detected_counts", DETECTED_RTOL),
    ("shape", SHAPE_RTOL),
];
const DEFAULT_ATOL: [(&str, f64); 6] = [
    ("yield", DEFAULT_YIELD_FLOOR),
    ("continuum_yield", DEFAULT_YIELD_FLOOR),
    ("timepix3_counts", DEFAULT_YIELD_FLOOR),
    ("eaglexo_counts", DEFAULT_YIELD_FLOOR),
    ("timepix3_continuum_counts", DEFAULT_YIELD_FLOOR),
    ("eaglexo_continuum_counts", DEFAULT_YIELD_FLOOR),
];
/// Default observable order and tolerance classes in `convergence.GATED_OBSERVABLES`.
pub const GATED_OBSERVABLES: [(&str, &str); 10] = [
    ("yield", "intrinsic_source"),
    ("centroid_eV", "intrinsic_source"),
    ("continuum_yield", "intrinsic_source"),
    ("continuum_centroid_eV", "intrinsic_source"),
    ("fwhm_eV", "shape"),
    ("line_background_ratio", "shape"),
    ("timepix3_counts", "detected_counts"),
    ("eaglexo_counts", "detected_counts"),
    ("timepix3_continuum_counts", "detected_counts"),
    ("eaglexo_continuum_counts", "detected_counts"),
];
/// Default diagnostic tolerances in `convergence.DIAGNOSTIC_OBSERVABLES`.
pub const DIAGNOSTIC_OBSERVABLES: [(&str, f64); 2] = [
    ("fwhm_eV", SHAPE_DIAGNOSTIC_RTOL),
    ("line_background_ratio", SHAPE_DIAGNOSTIC_RTOL),
];

/// Exceptions of the Python `pyrite.energy_grid` numeric kernels.
#[derive(Debug)]
pub enum EnergyGridError {
    /// Python or NumPy argument validation.
    Value(&'static str),
    /// Python conversion or arithmetic overflow.
    Overflow(&'static str),
    /// Python scalar division by zero.
    ZeroDivision,
    /// An index into an empty or undersized axis.
    Index,
    /// Missing observable in `convergence.richardson_acceptance`.
    Key(String),
    /// Array allocation failed.
    Memory,
    /// `bounds.CoverageGridTooNarrow`.
    CoverageShortfall,
    /// Error from the existing continuum-grid kernel.
    Continuum(GridError),
}

impl From<GridError> for EnergyGridError {
    fn from(error: GridError) -> Self {
        Self::Continuum(error)
    }
}

type Result<T> = std::result::Result<T, EnergyGridError>;
const ZERO_SIZE: EnergyGridError = EnergyGridError::Value("zero-size array reduction");
const SHAPE: EnergyGridError = EnergyGridError::Value("operands do not share compatible shapes");
const TOO_LARGE: EnergyGridError = EnergyGridError::Value("array is too big");

fn py_div(a: f64, b: f64) -> Result<f64> {
    if b == 0.0 {
        return Err(EnergyGridError::ZeroDivision);
    }
    Ok(a / b)
}

fn py_integer(value: f64) -> Result<f64> {
    if value.is_nan() {
        return Err(EnergyGridError::Value(
            "cannot convert float NaN to integer",
        ));
    }
    if value.is_infinite() {
        return Err(EnergyGridError::Overflow(
            "cannot convert float infinity to integer",
        ));
    }
    Ok(value.trunc())
}

fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

fn diff(values: &[f64]) -> Vec<f64> {
    values.windows(2).map(|pair| pair[1] - pair[0]).collect()
}

// NumPy float64 add.reduce for the contiguous fast axis: eight accumulators
// for blocks of up to 128 values, splitting larger blocks on an eight-value
// boundary. The reduction's initial +0.0 is separate from the block sum.
fn pairwise_sum(values: &[f64]) -> f64 {
    match values.len() {
        0..=7 => values.iter().fold(-0.0, |acc, value| acc + value),
        8..=128 => {
            let (blocks, tail) = values.as_chunks::<8>();
            let mut sums = blocks[0];
            for block in &blocks[1..] {
                for (sum, value) in sums.iter_mut().zip(block) {
                    *sum += value;
                }
            }
            let [a, b, c, d, e, f, g, h] = sums;
            let sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
            tail.iter().fold(sum, |acc, value| acc + value)
        }
        len => {
            let split = (len / 2) & !7;
            pairwise_sum(&values[..split]) + pairwise_sum(&values[split..])
        }
    }
}

fn np_sum(values: &[f64]) -> f64 {
    0.0 + pairwise_sum(values)
}

fn broadcast_len(a: usize, b: usize) -> Result<usize> {
    match (a, b) {
        (1, n) | (n, 1) => Ok(n),
        (a, b) if a == b => Ok(a),
        _ => Err(SHAPE),
    }
}

fn broadcast(values: &[f64], index: usize) -> f64 {
    values[if values.len() == 1 { 0 } else { index }]
}

fn trapezoids(nodes: &[f64], density: &[f64]) -> Result<Vec<f64>> {
    let steps = diff(nodes);
    let count = broadcast_len(steps.len(), density.len().saturating_sub(1))?;
    Ok((0..count)
        .map(|index| {
            let i = if density.len() == 2 { 0 } else { index };
            // np.trapezoid evaluates the right density operand first.
            broadcast(&steps, index) * (density[i + 1] + density[i]) / 2.0
        })
        .collect())
}

fn trapezoid(nodes: &[f64], density: &[f64]) -> Result<f64> {
    Ok(np_sum(&trapezoids(nodes, density)?))
}

fn products(a: &[f64], b: &[f64]) -> Result<Vec<f64>> {
    Ok((0..broadcast_len(a.len(), b.len())?)
        .map(|i| broadcast(a, i) * broadcast(b, i))
        .collect())
}

// NumPy's left/right binary searches also define the probe order for a
// nonmonotone cumulative array. Don't substitute a linear first-match scan.
fn searchsorted(nodes: &[f64], query: f64, right: bool) -> usize {
    let (mut lo, mut hi) = (0, nodes.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let value = nodes[mid];
        if value < query
            || (!value.is_nan() && query.is_nan())
            || (right && (value == query || (value.is_nan() && query.is_nan())))
        {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// `bounds.coverage_energy`: first trapezoidal cumulative bin meeting coverage.
///
/// # Errors
/// Returns the Python shape or coverage-shortfall error.
pub fn coverage_energy(
    nodes: &[f64],
    density: &[f64],
    coverage: f64,
    allow_shortfall: bool,
) -> Result<f64> {
    if nodes.len() < 2 {
        return Err(EnergyGridError::Value(
            "E_grid must have at least two points",
        ));
    }
    let steps = diff(nodes);
    let count = broadcast_len(steps.len(), density.len().saturating_sub(1))?;
    // Unlike np.trapezoid, this twin adds the left density first.
    let mut increments: Vec<_> = (0..count)
        .map(|index| {
            let i = if density.len() == 2 { 0 } else { index };
            broadcast(&steps, index) * (density[i] + density[i + 1]) / 2.0
        })
        .collect();
    let total = np_sum(&increments);
    if total <= 0.0 {
        return Ok(nodes[0]);
    }
    // cumsum starts with the first value, preserving its signed zero.
    let mut running = increments[0];
    increments[0] = running / total;
    for value in &mut increments[1..] {
        running += *value;
        *value = running / total;
    }
    let last = increments.len() - 1;
    let index = searchsorted(&increments, coverage, false);
    if index >= last && !allow_shortfall {
        return Err(EnergyGridError::CoverageShortfall);
    }
    nodes
        .get(index.min(last) + 1)
        .copied()
        .ok_or(EnergyGridError::Index)
}

/// `bounds.margined_stop`: apply a safety margin and round up to the quantum.
///
/// # Errors
/// Returns a division error for a zero quantum.
pub fn margined_stop(raw: f64, margin: f64, round_to: f64) -> Result<f64> {
    let margined = raw * (1.0 + margin);
    Ok(py_div(margined, round_to)?.ceil() * round_to)
}

/// `bounds.line_shift_fraction`: first-order fractional shift of the line energy.
///
/// Validation: beam-energy-spread-injection
///
/// # Errors
/// Returns an arithmetic error from Python scalar power or division.
pub fn line_shift_fraction(energy_kev: f64, spread: f64, cos_theta: f64) -> Result<f64> {
    let gamma = 1.0 + energy_kev / ELECTRON_REST_KEV;
    // CPython scalar ** calls libm pow; hide the exponents so LLVM doesn't
    // lower them to multiplies (verified on macOS arm64).
    let power = |exponent| {
        let value = gamma.powf(black_box(exponent));
        if gamma.is_finite() && value.is_infinite() {
            Err(EnergyGridError::Overflow("float exponentiation overflow"))
        } else {
            Ok(value)
        }
    };
    let beta_sq = 1.0 - py_div(1.0, power(2.0)?)?;
    let doppler = 1.0 - beta_sq.sqrt() * cos_theta;
    // The NumPy scalar doppler coerces this division to NumPy arithmetic (so
    // a zero denominator here yields NaN or infinity, as in the twin).
    let sensitivity = (gamma - 1.0) / (power(3.0)? * beta_sq * doppler);
    Ok((sensitivity * spread).abs())
}

/// `bounds.spacing_num`: ties-to-even count, then add the inclusive endpoint.
/// The result is `(rounded_intervals, 1)` so the binding can add the endpoint
/// as a Python integer, including when the interval count exceeds 2^53.
///
/// # Errors
/// Returns Python's division or nonfinite rounding error.
pub fn spacing_num(start: f64, stop: f64, target: f64) -> Result<(f64, u8)> {
    Ok((
        py_integer(py_div(stop - start, target)?.round_ties_even())?,
        1,
    ))
}

/// `bounds.cxr_start_eV` (re-export of `_cxr_grid_policy.cxr_start_eV`).
#[must_use]
pub fn cxr_start_e_v(energy_kev: f64) -> f64 {
    if energy_kev <= 60.0 { 10.0 } else { 50.0 }
}

/// `floor.floored_lattice_start_eV` with the continuum floor resolved by the caller.
///
/// # Errors
/// Returns a validation error for a nonfinite or nonpositive step.
pub fn floored_lattice_start_e_v(floor: f64, step: f64) -> Result<f64> {
    if !step.is_finite() || step <= 0.0 {
        return Err(EnergyGridError::Value(
            "step_eV must be a finite positive number",
        ));
    }
    Ok(step * (floor / step).ceil())
}

fn allocate_nodes(count: usize) -> Result<Vec<f64>> {
    if count > (isize::MAX as usize) / size_of::<f64>() {
        return Err(TOO_LARGE);
    }
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(count)
        .map_err(|_| EnergyGridError::Memory)?;
    Ok(nodes)
}

fn node_count(value: f64) -> Result<usize> {
    let count = py_integer(value)?;
    if count > (isize::MAX as usize / size_of::<f64>()) as f64 {
        return Err(TOO_LARGE);
    }
    Ok(count as usize)
}

/// `derive.wide_brem_grid` after the catalog lookup supplies the continuum floor.
///
/// # Errors
/// Returns the Python step, empty-band, or array-size exception.
pub fn wide_brem_grid(floor: f64, stop: f64, step: f64) -> Result<Vec<f64>> {
    let start = floored_lattice_start_e_v(floor, step)?;
    let first = py_integer((start / step).round_ties_even())?;
    let end = py_integer((stop / step).ceil())?;
    if first >= end {
        return Err(EnergyGridError::Value("brem diagnostic band is empty"));
    }
    let count = node_count(end - first)?;
    let mut nodes = allocate_nodes(count)?;
    // np.arange(first, end, dtype=float) computes the actual fill step
    // from the first two entries after converting to float64.
    let actual_step = (first + 1.0) - first;
    nodes.extend((0..count).map(|i| match i {
        0 => step * first,
        1 => step * (first + 1.0),
        _ => step * (first + i as f64 * actual_step),
    }));
    Ok(nodes)
}

/// `derive._brem_grid_for_rows` on `(brem_stop_eV, brem_raw_eV)` pairs.
/// Returns `(stop_eV, raw_eV, step_eV)`, retaining the first row on a tie.
///
/// # Errors
/// Returns the Python empty-sequence error.
pub fn brem_grid_for_rows(rows: &[(f64, f64)], step: f64) -> Result<(f64, f64, f64)> {
    let (&first, rest) = rows
        .split_first()
        .ok_or(EnergyGridError::Value("max() arg is an empty sequence"))?;
    let best = rest
        .iter()
        .copied()
        .fold(first, |best, row| if row.0 > best.0 { row } else { best });
    Ok((best.0, best.1, step))
}

fn resolution_num(start: f64, stop: f64, spacing: f64) -> Result<usize> {
    if !start.is_finite() || !stop.is_finite() || !spacing.is_finite() || spacing <= 0.0 {
        return Err(EnergyGridError::Value(
            "grid bounds and maximum spacing must be finite; spacing must be positive",
        ));
    }
    if stop <= start {
        return Err(EnergyGridError::Value(
            "grid stop must be greater than start",
        ));
    }
    Ok(node_count(((stop - start) / spacing).ceil())? + 1)
}

fn linspace(start: f64, stop: f64, count: usize) -> Result<Vec<f64>> {
    let mut nodes = allocate_nodes(count)?;
    let delta = stop - start;
    let div = count.saturating_sub(1) as f64;
    let step = delta / div;
    nodes.extend((0..count).map(|i| {
        let i = i as f64;
        let scaled = if count <= 1 || step == 0.0 {
            (if count > 1 { i / div } else { i }) * delta
        } else {
            i * step
        };
        scaled + start
    }));
    if count > 1 {
        nodes[count - 1] = stop;
    }
    Ok(nodes)
}

/// `convergence.representative_spacing`: largest adjacent gap of a valid grid.
///
/// Validation: line-grid-sinc-convergence
///
/// # Errors
/// Returns a validation error for fewer than two points or an invalid axis.
pub fn representative_spacing(nodes: &[f64]) -> Result<f64> {
    if nodes.len() < 2 {
        return Err(EnergyGridError::Value(
            "ladder grid must be 1-D with at least two nodes",
        ));
    }
    if nodes.iter().any(|value| !value.is_finite()) || nodes.windows(2).any(|p| p[1] <= p[0]) {
        return Err(EnergyGridError::Value(
            "ladder grid must be finite and strictly increasing",
        ));
    }
    maximum_spacing(nodes)
}

fn maximum_spacing(nodes: &[f64]) -> Result<f64> {
    nodes
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .reduce(np_max)
        .ok_or(ZERO_SIZE)
}

/// `convergence.nested_uniform_ladder`: successive exact interval doublings.
///
/// Validation: line-grid-sinc-convergence
///
/// # Errors
/// Returns a bounds, rung count, or node allocation error.
pub fn nested_uniform_ladder(
    start: f64,
    stop: f64,
    spacing: f64,
    rungs: f64,
) -> Result<Vec<Vec<f64>>> {
    if py_integer(rungs)? != rungs || rungs < 1.0 {
        return Err(EnergyGridError::Value("n_rungs must be a positive integer"));
    }
    let intervals = resolution_num(start, stop, spacing)? - 1;
    let count = node_count(rungs)?;
    if intervals != 0
        && (count >= usize::BITS as usize
            || intervals > (isize::MAX as usize / size_of::<f64>()) >> (count - 1))
    {
        return Err(TOO_LARGE);
    }
    let mut grids = Vec::new();
    grids
        .try_reserve_exact(count)
        .map_err(|_| EnergyGridError::Memory)?;
    for rung in 0..count {
        let points = if intervals == 0 {
            1
        } else {
            (intervals << rung) + 1
        };
        grids.push(linspace(start, stop, points)?);
    }
    Ok(grids)
}

/// `convergence_case.ladder_grids`: choose nested halving or independent rungs.
///
/// Validation: line-grid-sinc-convergence
///
/// # Errors
/// Returns the Python error for empty, unordered, invalid, or oversized rungs.
pub fn ladder_grids(start: f64, stop: f64, spacings: &[f64]) -> Result<Vec<Vec<f64>>> {
    if spacings.windows(2).any(|pair| pair[1] >= pair[0]) {
        return Err(EnergyGridError::Value(
            "ladder spacings must be strictly decreasing",
        ));
    }
    let halves = spacings.windows(2).all(|pair| {
        let a = pair[0];
        let b = 2.0 * pair[1];
        let delta = (b - a).abs();
        a == b
            || (a.is_finite()
                && b.is_finite()
                && (delta <= (LADDER_HALVING_RTOL * b).abs()
                    || delta <= (LADDER_HALVING_RTOL * a).abs()))
    });
    if halves {
        let spacing = spacings.first().ok_or(EnergyGridError::Index)?;
        return nested_uniform_ladder(start, stop, *spacing, spacings.len() as f64);
    }
    spacings
        .iter()
        .map(|&step| linspace(start, stop, resolution_num(start, stop, step)?))
        .collect()
}

/// `convergence_case.continuum_ladder_grids` after resolving the floor and,
/// for the refined ladder, supplying one list of continuum marks per count.
///
/// Validation: photon-continuum-floor, continuum-node-refinement
///
/// # Errors
/// Returns an error from a continuum rung or mismatched count and mark lists.
pub fn continuum_ladder_grids(
    floor: f64,
    stop: f64,
    counts: &[f64],
    marks: Option<&[Vec<Mark>]>,
) -> Result<Vec<Vec<f64>>> {
    if marks.is_some_and(|marks| marks.len() != counts.len()) {
        return Err(SHAPE);
    }
    counts
        .iter()
        .enumerate()
        .map(|(i, &count)| {
            let count = py_integer(count)?;
            if let Some(marks) = marks {
                Ok(continuum_grid::refined_continuum_grid(floor, stop, count, &marks[i])?.0)
            } else {
                Ok(continuum_grid::geometric_continuum_grid(
                    floor, stop, count,
                )?)
            }
        })
        .collect()
}

/// `convergence_case.reference_grid`: dense reference coordinates and actual spacing.
///
/// # Errors
/// Returns a bounds, point budget, or node allocation error.
pub fn reference_grid(
    start: f64,
    stop: f64,
    spacing: f64,
    max_points: f64,
) -> Result<(Vec<f64>, f64)> {
    let span = stop - start;
    let step = py_max(spacing, py_div(span, max_points)?);
    let grid = linspace(start, stop, resolution_num(start, stop, step)?)?;
    let actual = maximum_spacing(&grid)?;
    Ok((grid, actual))
}

/// `bandwidth_check.reference_axis`: uniform coordinates through the ceiling.
///
/// # Errors
/// Returns an index, division, conversion, or node allocation error.
pub fn reference_axis(measured: &[f64], ceiling: f64, spacing: Option<f64>) -> Result<Vec<f64>> {
    let (&start, &stop) = measured
        .first()
        .zip(measured.last())
        .ok_or(EnergyGridError::Index)?;
    let step = match spacing {
        Some(step) => step,
        None => py_div(stop - start, (measured.len() - 1) as f64)?,
    };
    let count = (node_count(py_div(ceiling - start, step)?.floor())? + 1).max(measured.len());
    let mut nodes = allocate_nodes(count)?;
    nodes.extend((0..count).map(|i| start + step * i as f64));
    Ok(nodes)
}

/// `bandwidth_check.truncated_fraction`: fraction above the last retained node.
///
/// # Errors
/// Returns the Python shape error if the density cannot be indexed by the grid.
pub fn truncated_fraction(nodes: &[f64], density: &[f64], stop: f64) -> Result<f64> {
    let total = trapezoid(nodes, density)?;
    if total <= 0.0 {
        return Ok(0.0);
    }
    if nodes.len() != density.len() {
        return Err(EnergyGridError::Index);
    }
    let (kept, samples): (Vec<_>, Vec<_>) = nodes
        .iter()
        .copied()
        .zip(density.iter().copied())
        .filter(|&(node, _)| node <= stop)
        .unzip();
    Ok(1.0 - trapezoid(&kept, &samples)? / total)
}

/// `bandwidth_check._yield_and_centroid`: trapezoidal yield and first moment.
///
/// # Errors
/// Returns a shape error for incompatible arrays.
pub fn yield_and_centroid(nodes: &[f64], density: &[f64]) -> Result<(f64, f64)> {
    let total = trapezoid(nodes, density)?;
    let centroid = if total != 0.0 {
        trapezoid(nodes, &products(density, nodes)?)? / total
    } else {
        f64::NAN
    };
    Ok((total, centroid))
}

// Characteristic-bin coordinates shared with Python's bin_axis.
// Validation: characteristic-radiation
fn bin_mean_cells(nodes: &[f64]) -> Result<Vec<f64>> {
    if nodes.len() < 2
        || nodes.iter().any(|x| !x.is_finite())
        || nodes.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(EnergyGridError::Value(
            "characteristic energy-bin centres must be finite and strictly increasing, with at least two nodes",
        ));
    }
    let n = nodes.len();
    let mut edges = Vec::with_capacity(n + 1);
    edges.push(py_max(0.0, nodes[0] - 0.5 * (nodes[1] - nodes[0])));
    edges.extend(nodes.windows(2).map(|pair| 0.5 * (pair[0] + pair[1])));
    edges.push(nodes[n - 1] + 0.5 * (nodes[n - 1] - nodes[n - 2]));
    Ok(edges)
}

/// `bandwidth_check._cells`: node or characteristic midpoint coordinates.
///
/// # Errors
/// Returns a validation error for invalid bin-mean coordinates.
pub fn cells(nodes: &[f64], bin_mean: bool) -> Result<Vec<f64>> {
    if bin_mean {
        bin_mean_cells(nodes)
    } else {
        Ok(nodes.to_vec())
    }
}

fn cell_masses(nodes: &[f64], density: &[f64], bin_mean: bool) -> Result<Vec<f64>> {
    let steps = diff(nodes);
    if bin_mean {
        return products(density, &steps);
    }
    let count = broadcast_len(steps.len(), density.len().saturating_sub(1))?;
    Ok((0..count)
        .map(|index| {
            let i = if density.len() == 2 { 0 } else { index };
            0.5 * (density[i + 1] + density[i]) * broadcast(&steps, index)
        })
        .collect())
}

fn interp(query: f64, nodes: &[f64], values: &[f64]) -> f64 {
    if nodes.len() == 1 {
        return values[0];
    }
    if query.is_nan() {
        return query;
    }
    if query > nodes[nodes.len() - 1] {
        return values[values.len() - 1];
    }
    if query < nodes[0] {
        return values[0];
    }
    let upper = searchsorted(nodes, query, true);
    let lo = upper.saturating_sub(1);
    if upper == nodes.len() || nodes[lo] == query {
        return values[lo];
    }
    let slope = (values[upper] - values[lo]) / (nodes[upper] - nodes[lo]);
    let at = |index| {
        fma(
            Site::NumpyInterp,
            slope,
            query - nodes[index],
            values[index],
        )
    };
    let mut value = at(lo);
    if value.is_nan() {
        value = at(upper);
        if value.is_nan() && values[lo] == values[upper] {
            value = values[lo];
        }
    }
    value
}

fn bin_masses_on_cells(coordinates: &[f64], masses: &[f64], edges: &[f64]) -> Result<Vec<f64>> {
    if coordinates.is_empty() || coordinates.len() != masses.len() + 1 {
        return Err(SHAPE);
    }
    let mut cumulative = Vec::with_capacity(coordinates.len());
    cumulative.push(0.0);
    if let Some((&first, rest)) = masses.split_first() {
        let mut total = first;
        cumulative.push(total);
        for &mass in rest {
            total += mass;
            cumulative.push(total);
        }
    }
    let values: Vec<_> = edges
        .iter()
        .map(|&edge| interp(edge, coordinates, &cumulative))
        .collect();
    Ok(diff(&values))
}

/// `bandwidth_check._bin_masses`: accumulate and interpolate integrated masses.
///
/// # Errors
/// Returns a shape or bin-mean coordinate error.
pub fn bin_masses(
    nodes: &[f64],
    density: &[f64],
    edges: &[f64],
    bin_mean: bool,
) -> Result<Vec<f64>> {
    let coordinates = cells(nodes, bin_mean)?;
    let masses = cell_masses(&coordinates, density, bin_mean)?;
    bin_masses_on_cells(&coordinates, &masses, edges)
}

/// `bandwidth_check._histogram_deviation`: L1 and peak-normalized bin differences.
///
/// # Errors
/// Returns a shape error for incompatible arrays.
pub fn histogram_deviation(reference: &[f64], candidate: &[f64]) -> Result<(f64, f64)> {
    let absolute: Vec<_> = reference.iter().map(|x| x.abs()).collect();
    let total = np_sum(&absolute);
    let peak = absolute.into_iter().reduce(np_max).unwrap_or(0.0);
    let difference: Vec<_> = (0..broadcast_len(candidate.len(), reference.len())?)
        .map(|i| (broadcast(candidate, i) - broadcast(reference, i)).abs())
        .collect();
    let l1 = if total > 0.0 {
        np_sum(&difference) / total
    } else {
        f64::NAN
    };
    let worst = if peak > 0.0 {
        difference.into_iter().reduce(np_max).ok_or(ZERO_SIZE)? / peak
    } else {
        f64::NAN
    };
    Ok((l1, worst))
}

/// `bandwidth_check._relative`: signed fractional change from a nonzero reference.
#[must_use]
pub fn bandwidth_relative(candidate: f64, reference: f64) -> f64 {
    if reference != 0.0 {
        (candidate - reference) / reference
    } else {
        f64::NAN
    }
}

/// Scalar fields returned by `bandwidth_check._intrinsic_bins`.
pub struct IntrinsicBins {
    /// Quantity `bin_eV`.
    pub bin_ev: f64,
    /// Quantity `n_bins`.
    pub n_bins: usize,
    /// Quantity `l1_rel`.
    pub l1_rel: f64,
    /// Quantity `max_bin_rel`.
    pub max_bin_rel: f64,
    /// Quantity `reference_split_bound`.
    pub reference_split_bound: f64,
}

/// `bandwidth_check._intrinsic_bins`: compare masses on candidate-aligned cells.
///
/// # Errors
/// Returns the Python shape, index, division, or coordinate validation error.
pub fn intrinsic_bins(
    reference_nodes: &[f64],
    reference: &[f64],
    candidate_nodes: &[f64],
    candidate: &[f64],
    bin_ev: f64,
    bin_mean: bool,
) -> Result<IntrinsicBins> {
    let candidate_cells = cells(candidate_nodes, bin_mean)?;
    let (&lo, &hi) = candidate_nodes
        .first()
        .zip(candidate_nodes.last())
        .ok_or(EnergyGridError::Index)?;
    let end = node_count(py_div(hi - lo, bin_ev)?.ceil())?;
    let inner: Vec<_> = candidate_cells
        .iter()
        .copied()
        .filter(|&edge| edge > lo && edge < hi)
        .collect();
    if end > 1 && inner.is_empty() {
        return Err(EnergyGridError::Index);
    }
    let mut snapped = allocate_nodes(end.saturating_sub(1))?;
    for i in 1..end {
        let nominal = lo + bin_ev * i as f64;
        snapped.push(inner[searchsorted(&inner, nominal, false).min(inner.len() - 1)]);
    }
    snapped.sort_by(f64::total_cmp);
    snapped.dedup_by(|a, b| *a == *b);
    let mut edges = Vec::with_capacity(snapped.len() + 2);
    edges.push(lo);
    edges.extend_from_slice(&snapped);
    edges.push(hi);
    let ref_cells = cells(reference_nodes, bin_mean)?;
    let ref_cell_masses = cell_masses(&ref_cells, reference, bin_mean)?;
    let ref_masses = bin_masses_on_cells(&ref_cells, &ref_cell_masses, &edges)?;
    let cand_cell_masses = cell_masses(&candidate_cells, candidate, bin_mean)?;
    let cand_masses = bin_masses_on_cells(&candidate_cells, &cand_cell_masses, &edges)?;
    let (l1_rel, max_bin_rel) = histogram_deviation(&ref_masses, &cand_masses)?;
    if ref_cell_masses.is_empty() && !snapped.is_empty() {
        return Err(EnergyGridError::Index);
    }
    let total = np_sum(&ref_masses);
    let reference_split_bound = if total > 0.0 {
        let holding: Vec<_> = snapped
            .iter()
            .map(|&edge| {
                let index = searchsorted(&ref_cells, edge, true).saturating_sub(1);
                ref_cell_masses[index.min(ref_cell_masses.len() - 1)]
            })
            .collect();
        2.0 * np_sum(&holding) / total
    } else {
        f64::NAN
    };
    Ok(IntrinsicBins {
        bin_ev,
        n_bins: edges.len() - 1,
        l1_rel,
        max_bin_rel,
        reference_split_bound,
    })
}

fn argmax(values: &[f64]) -> Option<usize> {
    let (&first, rest) = values.split_first()?;
    if first.is_nan() {
        return Some(0);
    }
    let (mut peak, mut maximum) = (0, first);
    for (i, &value) in rest.iter().enumerate() {
        if value.is_nan() {
            return Some(i + 1);
        }
        if value > maximum {
            peak = i + 1;
            maximum = value;
        }
    }
    Some(peak)
}

/// `bandwidth_check._dominant_fwhm_eV`: linear crossings around the highest peak.
///
/// # Errors
/// Returns the Python argmax or index error.
pub fn dominant_fwhm_e_v(nodes: &[f64], density: &[f64]) -> Result<f64> {
    let peak = argmax(density).ok_or(EnergyGridError::Value(
        "attempt to get argmax of an empty sequence",
    ))?;
    let half = 0.5 * density[peak];
    if half <= 0.0 || half.is_nan() {
        return Ok(f64::NAN);
    }
    let left = density[..peak].iter().rposition(|&y| y < half);
    let right = density[peak..].iter().position(|&y| y < half);
    let Some((left, right)) = left.zip(right) else {
        return Ok(f64::NAN);
    };
    let right = peak + right;
    let crossing = |low: usize, high: usize| -> Result<f64> {
        let (&a, &b) = nodes
            .get(low)
            .zip(nodes.get(high))
            .ok_or(EnergyGridError::Index)?;
        let rise = density[high] - density[low];
        Ok(a + (half - density[low]) * (b - a) / rise)
    };
    // Python evaluates the right-hand crossing first.
    Ok(crossing(right, right - 1)? - crossing(left, left + 1)?)
}

/// `precision_ladder.float32_ulp`: NumPy float32 spacing at the rounded energy.
///
/// Validation: line-grid-sinc-convergence
#[must_use]
pub fn float32_ulp(energy: f64) -> f64 {
    let x = energy as f32;
    if x.is_infinite() {
        return f64::NAN;
    }
    if x.is_nan() {
        return f64::from(x);
    }
    if x == 0.0 {
        return f64::from(f32::from_bits(1));
    }
    f64::from(f32::from_bits(x.to_bits() + 1) - x)
}

/// `precision_ladder.ulp_window_grid`: precision ladder window on or off lattice.
///
/// Validation: line-grid-sinc-convergence
/// # Errors
/// Returns a scalar arithmetic or node-count error.
pub fn ulp_window_grid(
    top_ev: f64,
    spacing_over_ulp: f64,
    window_ev: f64,
    off_lattice: bool,
) -> Result<Vec<f64>> {
    let ulp = float32_ulp(top_ev);
    let mut step = spacing_over_ulp * ulp;
    let mut top = top_ev;
    if off_lattice {
        step *= 1.0 + LATTICE_SPACING_STRETCH;
        top += LATTICE_TOP_OFFSET_ULPS * ulp;
    }
    let intervals = node_count(py_div(window_ev, step)?.round_ties_even())?.max(2);
    linspace(top - intervals as f64 * step, top, intervals + 1)
}

/// Scalar fields returned by `precision_ladder.cast_statistics`.
pub struct CastStatistics {
    /// Maximum spacing of the original axis, `spacing_eV`.
    pub spacing_ev: f64,
    /// Original spacing in ULPs of the selected dtype.
    pub spacing_over_ulp: f64,
    /// Number of steps that became zero or negative.
    pub collapsed_intervals: usize,
    /// Smallest cast step relative to the original spacing.
    pub min_cast_step_over_spacing: f64,
    /// Largest cast step relative to the original spacing.
    pub max_cast_step_over_spacing: f64,
    /// Largest node displacement relative to the original spacing.
    pub max_node_shift_over_spacing: f64,
}

/// `precision_ladder.cast_statistics` with the target-dtype cast and ULP supplied.
///
/// # Errors
/// Returns a shape, reduction, or division error.
pub fn cast_statistics(nodes: &[f64], cast: &[f64], ulp: f64) -> Result<CastStatistics> {
    if nodes.len() != cast.len() {
        return Err(SHAPE);
    }
    let spacing = maximum_spacing(nodes)?;
    let steps = diff(cast);
    let spacing_over_ulp = py_div(spacing, ulp)?;
    let shift = cast
        .iter()
        .zip(nodes)
        .map(|(&cast, &node)| (cast - node).abs())
        .reduce(np_max)
        .ok_or(ZERO_SIZE)?;
    Ok(CastStatistics {
        spacing_ev: spacing,
        spacing_over_ulp,
        collapsed_intervals: steps.iter().filter(|&&step| step <= 0.0).count(),
        min_cast_step_over_spacing: steps.iter().copied().reduce(np_min).ok_or(ZERO_SIZE)?
            / spacing,
        max_cast_step_over_spacing: steps.iter().copied().reduce(np_max).ok_or(ZERO_SIZE)?
            / spacing,
        max_node_shift_over_spacing: shift / spacing,
    })
}

/// Float32 path of `precision_ladder.cast_statistics`, its default target dtype.
///
/// # Errors
/// Returns a reduction error for fewer than two nodes.
pub fn float32_cast_statistics(nodes: &[f64]) -> Result<CastStatistics> {
    let cast: Vec<_> = nodes.iter().map(|&value| f64::from(value as f32)).collect();
    let max = nodes.iter().copied().reduce(np_max).ok_or(ZERO_SIZE)?;
    cast_statistics(nodes, &cast, float32_ulp(max))
}

/// Scaled degree-one least-squares system for `precision_ladder._loglog_slope`.
pub struct LogFit {
    /// Row-major scaled Vandermonde matrix with two columns.
    pub lhs: Vec<f64>,
    /// Logarithmic values on the right-hand side.
    pub rhs: Vec<f64>,
    /// First column's norm, used to convert the solution back to a slope.
    pub slope_scale: f64,
    /// NumPy `polyfit`'s rank cutoff.
    pub rcond: f64,
}

/// `precision_ladder._loglog_slope`: filter and log samples, build and scale
/// the degree-one Vandermonde system. The binding uses NumPy's LAPACK solver.
///
/// # Errors
/// Returns the Python math domain or length mismatch error.
pub fn loglog_slope(ratios: &[f64], values: &[f64]) -> Result<Option<LogFit>> {
    let mut x = Vec::new();
    let mut y = Vec::new();
    for (&ratio, &value) in ratios.iter().zip(values) {
        if value.is_finite() && value != 0.0 {
            if ratio <= 0.0 {
                return Err(EnergyGridError::Value("math domain error"));
            }
            x.push(ratio.ln());
            y.push(value.abs().ln());
        }
    }
    if ratios.len() != values.len() {
        return Err(EnergyGridError::Value(
            "zip() arguments have different lengths",
        ));
    }
    if x.len() < 2 {
        return Ok(None);
    }
    // polyfit converts both arrays with asarray(...) + 0.0, then computes
    // sqrt((lhs * lhs).sum(axis=0)). This axis is strided in the C-order
    // Vandermonde matrix, so NumPy adds the squared columns sequentially.
    let slope_scale = x.iter().fold(0.0, |sum, &value| sum + value * value).sqrt();
    let ones_scale = (x.len() as f64).sqrt();
    let rcond = x.len() as f64 * f64::EPSILON;
    let lhs = x
        .into_iter()
        .flat_map(|x| [x / slope_scale, 1.0 / ones_scale])
        .collect();
    Ok(Some(LogFit {
        lhs,
        rhs: y,
        slope_scale,
        rcond,
    }))
}

/// Numeric fields of `convergence.ObservableVerdict`.
pub struct ObservableVerdict {
    /// `coarse_change`, the absolute change from the first halving.
    pub coarse_change: f64,
    /// `fine_change`, the absolute change from the second halving.
    pub fine_change: f64,
    /// `tolerance` computed at the finest rung.
    pub tolerance: f64,
    /// `accepted` by the Richardson gate.
    pub accepted: bool,
    /// Python's diagnostic `reason` string.
    pub reason: &'static str,
}

/// `convergence._observable_verdict`: accept or reject one observable triple.
///
/// Validation: line-grid-sinc-convergence
#[must_use]
pub fn observable_verdict(
    values: [f64; 3],
    rtol: f64,
    atol: f64,
    near_zero: bool,
) -> ObservableVerdict {
    if near_zero {
        return ObservableVerdict {
            coarse_change: 0.0,
            fine_change: 0.0,
            tolerance: 0.0,
            accepted: true,
            reason: "near-zero",
        };
    }
    if values.iter().any(|x| !x.is_finite()) {
        return ObservableVerdict {
            coarse_change: f64::NAN,
            fine_change: f64::NAN,
            tolerance: f64::NAN,
            accepted: false,
            reason: "undefined",
        };
    }
    let [coarse, middle, fine] = values;
    let coarse_change = (coarse - middle).abs();
    let fine_change = (middle - fine).abs();
    let tolerance = rtol * fine.abs() + atol;
    let (accepted, reason) = if !(coarse_change < tolerance || coarse_change == 0.0) {
        (false, "h->h/2 above tolerance")
    } else if fine_change <= coarse_change {
        (true, "converged")
    } else if py_max(coarse_change, fine_change) <= NOISE_FRACTION * tolerance {
        (true, "converged below noise fraction")
    } else {
        (false, "h/2->h/4 larger")
    };
    ObservableVerdict {
        coarse_change,
        fine_change,
        tolerance,
        accepted,
        reason,
    }
}

/// `convergence._coarsest_consistent`: coarsest spacing in the passing suffix.
/// # Errors
/// Returns the strict-zip error if reached before a rejected triple.
pub fn coarsest_consistent(spacings: &[f64], passed: &[bool]) -> Result<Option<f64>> {
    let mut accepted = None;
    for (&spacing, &ok) in spacings.iter().rev().zip(passed.iter().rev()) {
        if !ok {
            return Ok(accepted);
        }
        accepted = Some(spacing);
    }
    if spacings.len() != passed.len() {
        return Err(EnergyGridError::Value(
            "zip() arguments have different lengths",
        ));
    }
    Ok(accepted)
}

/// The numerical fields of `convergence.Rung`: spacing and observable values.
pub type Rung = (f64, BTreeMap<String, f64>);

/// Numerical fields of `convergence.TripleVerdict`.
pub struct TripleVerdict {
    /// Coarsest rung's spacing.
    pub spacing_ev: f64,
    /// Whether every gated observable passed.
    pub accepted: bool,
    /// Verdicts in gated observable order.
    pub observables: Vec<ObservableVerdict>,
}

/// Numerical fields of `convergence.LadderReport`.
pub struct LadderReport<'a> {
    /// Consecutive rung triple verdicts.
    pub triples: Vec<TripleVerdict>,
    /// Coarsest consistent accepted spacing across all gated observables.
    pub accepted_spacing_ev: Option<f64>,
    /// Tolerances of the gated classes, keyed by class.
    pub rtol: BTreeMap<&'a str, f64>,
    /// Coarsest consistent spacing for each gated observable in input order.
    pub observable_accepted_spacing_ev: Vec<(&'a str, Option<f64>)>,
    /// Coarsest consistent spacing for each measured diagnostic in input order.
    pub diagnostic_accepted_spacing_ev: Vec<(&'a str, Option<f64>)>,
}

fn window_verdict(
    window: &[Rung],
    name: &str,
    rtol: f64,
    atol: f64,
    yield_floor: f64,
) -> Result<ObservableVerdict> {
    let mut values = [0.0; 3];
    for (value, (_, observables)) in values.iter_mut().zip(window) {
        *value = observables
            .get(name)
            .copied()
            .ok_or_else(|| EnergyGridError::Key(name.to_string()))?;
    }
    let yield_key = match name {
        "continuum_yield"
        | "continuum_centroid_eV"
        | "timepix3_continuum_counts"
        | "eaglexo_continuum_counts" => "continuum_yield",
        _ => "yield",
    };
    let finest_yield = window[2].1.get(yield_key).copied().unwrap_or(f64::INFINITY);
    Ok(observable_verdict(
        values,
        rtol,
        atol,
        finest_yield <= yield_floor,
    ))
}

/// `convergence.richardson_acceptance` on the spacings and measured observables.
/// The caller supplies the gated and diagnostic maps in their insertion order.
///
/// Validation: line-grid-sinc-convergence
/// # Errors
/// Returns the Python exception for an unknown tolerance or a missing observable.
pub fn richardson_acceptance<'a>(
    rungs: &[Rung],
    rtol: &BTreeMap<String, f64>,
    atol: &BTreeMap<String, f64>,
    gated: &'a [(&'a str, &'a str)],
    diagnostics: &'a [(&'a str, f64)],
    yield_floor: f64,
) -> Result<LadderReport<'a>> {
    let mut tolerances = BTreeMap::from(HARNESS_RTOL);
    tolerances.extend(rtol.iter().map(|(key, &value)| (key.as_str(), value)));
    let mut floors = BTreeMap::from(DEFAULT_ATOL);
    floors.extend(atol.iter().map(|(key, &value)| (key.as_str(), value)));
    let categories: BTreeSet<_> = gated.iter().map(|&(_, category)| category).collect();
    let report_rtol: BTreeMap<_, _> = categories
        .into_iter()
        .map(|category| {
            tolerances
                .get(category)
                .map(|&value| (category, value))
                .ok_or(EnergyGridError::Value(
                    "no relative tolerance for observable class",
                ))
        })
        .collect::<Result<_>>()?;
    let observe = |window: &[Rung], name, relative| {
        window_verdict(
            window,
            name,
            relative,
            floors.get(name).copied().unwrap_or(0.0),
            yield_floor,
        )
    };
    let mut triples = Vec::new();
    for window in rungs.windows(3) {
        let observables = gated
            .iter()
            .map(|&(name, category)| observe(window, name, report_rtol[category]))
            .collect::<Result<Vec<_>>>()?;
        triples.push(TripleVerdict {
            spacing_ev: window[0].0,
            accepted: observables.iter().all(|obs| obs.accepted),
            observables,
        });
    }
    let spacings: Vec<_> = triples.iter().map(|triple| triple.spacing_ev).collect();
    let mut observable = Vec::new();
    for (index, &(name, _)) in gated.iter().enumerate() {
        let passed: Vec<_> = triples
            .iter()
            .map(|triple| triple.observables[index].accepted)
            .collect();
        observable.push((name, coarsest_consistent(&spacings, &passed)?));
    }
    let mut diagnostic = Vec::new();
    for &(name, diagnostic_rtol) in diagnostics {
        if rungs.iter().all(|(_, values)| values.contains_key(name)) {
            let passed = rungs
                .windows(3)
                .map(|window| Ok(observe(window, name, diagnostic_rtol)?.accepted))
                .collect::<Result<Vec<_>>>()?;
            diagnostic.push((name, coarsest_consistent(&spacings, &passed)?));
        }
    }
    let passed: Vec<_> = triples.iter().map(|triple| triple.accepted).collect();
    Ok(LadderReport {
        triples,
        accepted_spacing_ev: coarsest_consistent(&spacings, &passed)?,
        rtol: report_rtol,
        observable_accepted_spacing_ev: observable,
        diagnostic_accepted_spacing_ev: diagnostic,
    })
}

/// `convergence._relative`: absolute fractional error for a defined reference.
#[must_use]
pub fn relative(candidate: f64, reference: f64) -> f64 {
    if !candidate.is_finite() || !reference.is_finite() || reference == 0.0 {
        return f64::NAN;
    }
    (candidate - reference).abs() / reference.abs()
}

/// `convergence_case._relative_differences` on candidate and reference observables.
#[must_use]
pub fn relative_differences(
    candidate: &BTreeMap<String, f64>,
    reference: &[(String, f64)],
) -> Vec<(String, f64)> {
    reference
        .iter()
        .map(|(name, value)| {
            let other = candidate.get(name).copied().unwrap_or(f64::NAN);
            let error = if *value == 0.0 && other == 0.0 {
                0.0
            } else {
                relative(other, *value)
            };
            (name.clone(), error)
        })
        .collect()
}

// scipy.signal peak_prominences, with the full search window and first lowest
// sample on each side. The width is later measured at half prominence.
fn prominence(density: &[f64], peak: usize) -> (f64, usize, usize) {
    let height = density[peak];
    let base = |indices: &mut dyn Iterator<Item = usize>| {
        let mut low = peak;
        for i in indices {
            if density[i] > height || density[i].is_nan() || height.is_nan() {
                break;
            }
            if density[i] < density[low] {
                low = i;
            }
        }
        low
    };
    let left = base(&mut (0..peak).rev());
    let right = base(&mut (peak + 1..density.len()));
    (height - py_max(density[left], density[right]), left, right)
}

fn prominent_peak(density: &[f64], rel_prominence: f64) -> Option<(usize, (f64, usize, usize))> {
    let fallback = argmax(density)?;
    let highest = density[fallback];
    let minimum = density.iter().copied().reduce(np_min)?;
    let threshold = rel_prominence * highest;
    let mut selected = None;
    if highest > 0.0 {
        let mut index = 1;
        while index + 1 < density.len() {
            if density[index - 1] < density[index] {
                let mut next = index + 1;
                while next + 1 < density.len() && density[next] == density[index] {
                    next += 1;
                }
                if density[next] < density[index] && (minimum < 0.0 || density[index] >= threshold)
                {
                    let peak = index + (next - index - 1) / 2;
                    let props = prominence(density, peak);
                    if props.0 >= threshold
                        && selected.is_none_or(|(_, (best, _, _))| props.0 > best)
                    {
                        selected = Some((peak, props));
                    }
                }
                index = next;
            } else {
                index += 1;
            }
        }
    }
    selected.or_else(|| Some((fallback, prominence(density, fallback))))
}

fn prominence_width(
    nodes: &[f64],
    density: &[f64],
    peak: usize,
    props: (f64, usize, usize),
) -> f64 {
    let (prominence, left_base, right_base) = props;
    let height = density[peak] - 0.5 * prominence;
    let mut i = peak;
    while i > left_base && height < density[i] {
        i -= 1;
    }
    let mut left = i as f64;
    if density[i] < height {
        left += (height - density[i]) / (density[i + 1] - density[i]);
    }
    i = peak;
    while i < right_base && height < density[i] {
        i += 1;
    }
    let mut right = i as f64;
    if density[i] < height {
        right -= (height - density[i]) / (density[i - 1] - density[i]);
    }
    let indices: Vec<_> = (0..nodes.len()).map(|i| i as f64).collect();
    interp(right, &indices, nodes) - interp(left, &indices, nodes)
}

fn integrate_window(nodes: &[f64], density: &[f64], lo: f64, hi: f64) -> Result<f64> {
    let lower = py_max(lo, nodes[0]);
    let upper = py_min(hi, nodes[nodes.len() - 1]);
    if lower >= upper {
        return Ok(0.0);
    }
    let mut x = vec![lower];
    let mut y = vec![interp(lower, nodes, density)];
    for (&node, &value) in nodes.iter().zip(density) {
        if node > lower && node < upper {
            x.push(node);
            y.push(value);
        }
    }
    x.push(upper);
    y.push(interp(upper, nodes, density));
    trapezoid(&x, &y)
}

fn yield_and_positive_centroid(nodes: &[f64], density: &[f64]) -> Result<(f64, f64)> {
    let total = trapezoid(nodes, density)?;
    let centroid = if total > 0.0 {
        trapezoid(nodes, &products(nodes, density)?)? / total
    } else {
        f64::NAN
    };
    Ok((total, centroid))
}

/// Source scalars from `convergence.spectrum_observables`.
pub struct SourceObservables {
    /// Integrated line yield.
    pub yield_value: f64,
    /// Line centroid in eV.
    pub centroid_ev: f64,
    /// Integrated continuum yield.
    pub continuum_yield: f64,
    /// Continuum centroid in eV.
    pub continuum_centroid_ev: f64,
    /// Prominence-selected physical line width in eV.
    pub fwhm_ev: f64,
    /// Local line-to-background integral ratio.
    pub line_background_ratio: f64,
}

/// `convergence.spectrum_observables` with detector scoring left to Python.
///
/// Validation: line-grid-sinc-convergence
/// # Errors
/// Returns the Python shape or empty-grid exception.
pub fn spectrum_observables(
    nodes: &[f64],
    cxr: &[f64],
    background: &[f64],
    rel_prominence: f64,
) -> Result<SourceObservables> {
    if nodes.len() != cxr.len() || nodes.len() != background.len() {
        return Err(SHAPE);
    }
    let (total, centroid) = yield_and_positive_centroid(nodes, cxr)?;
    let (continuum_yield, continuum_centroid_ev) = yield_and_positive_centroid(nodes, background)?;
    let (peak, props) = prominent_peak(cxr, rel_prominence).ok_or(EnergyGridError::Index)?;
    let mut fwhm = f64::NAN;
    let mut ratio = f64::NAN;
    if total > 0.0 {
        let width = prominence_width(nodes, cxr, peak, props);
        if width > 0.0 {
            fwhm = width;
            let half_window = 3.0 * width / 2.0;
            let lo = nodes[peak] - half_window;
            let hi = nodes[peak] + half_window;
            let line = integrate_window(nodes, cxr, lo, hi)?;
            let continuum = integrate_window(nodes, background, lo, hi)?;
            if continuum > 0.0 {
                ratio = line / continuum;
            }
        }
    }
    Ok(SourceObservables {
        yield_value: total,
        centroid_ev: centroid,
        continuum_yield,
        continuum_centroid_ev,
        fwhm_ev: fwhm,
        line_background_ratio: ratio,
    })
}

/// Trapezoidal detector integral in `convergence.spectrum_observables` on a
/// density already scored by the Python detector response.
/// # Errors
/// Returns the Python shape error on incompatible grid and density lengths.
pub fn detected_yield(nodes: &[f64], density: &[f64]) -> Result<f64> {
    trapezoid(nodes, density)
}

/// `convergence.lineshape_deviation`: relative errors and centroid displacement.
///
/// Validation: line-grid-sinc-convergence
/// # Errors
/// Returns a shape or empty-grid error.
pub fn lineshape_deviation(
    nodes: &[f64],
    reference: &[f64],
    candidate: &[f64],
    candidate_nodes: Option<&[f64]>,
    rel_prominence: f64,
) -> Result<[f64; 4]> {
    let candidate_nodes = candidate_nodes.unwrap_or(nodes);
    if candidate_nodes.len() != nodes.len()
        || reference.len() != nodes.len()
        || candidate.len() != nodes.len()
    {
        return Err(SHAPE);
    }
    let zeros = vec![0.0; nodes.len()];
    let a = spectrum_observables(nodes, reference, &zeros, rel_prominence)?;
    let b = spectrum_observables(candidate_nodes, candidate, &zeros, rel_prominence)?;
    let peak = reference
        .iter()
        .map(|x| x.abs())
        .reduce(np_max)
        .unwrap_or(0.0);
    let worst = if peak > 0.0 {
        candidate
            .iter()
            .zip(reference)
            .map(|(&b, &a)| (b - a).abs())
            .reduce(np_max)
            .ok_or(ZERO_SIZE)?
            / peak
    } else {
        f64::NAN
    };
    Ok([
        relative(b.yield_value, a.yield_value),
        b.centroid_ev - a.centroid_ev,
        relative(b.fwhm_ev, a.fwhm_ev),
        worst,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_hold_the_python_bits() {
        let cases = [
            (DEFAULT_COVERAGE, 0x3fec_cccc_cccc_cccd),
            (DEFAULT_MARGIN, 0x3fc3_3333_3333_3333),
            (DEFAULT_ROUND_EV, 0x4059_0000_0000_0000),
            (DEFAULT_SPACING_EV, 0x4008_0000_0000_0000),
            (WIDE_BREM_STOP_EV, 0x40e3_8800_0000_0000),
            (WIDE_BREM_STEP_EV, 0x4039_0000_0000_0000),
            (DEFAULT_PROMINENCE, 0x3f9e_b851_eb85_1eb8),
            (SHAPE_BIN_EV, 0x4059_0000_0000_0000),
            (DEFAULT_YIELD_FLOOR, 0x3cd2_03af_9ee7_5616),
            (ELECTRON_REST_KEV, 0x407f_effb_b3b7_fdde),
            (LADDER_HALVING_RTOL, 0x3d71_9799_812d_ea11),
            (NOISE_FRACTION, 0x3fb9_9999_9999_999a),
            (INTRINSIC_RTOL, 0x3f50_624d_d2f1_a9fc),
            (DETECTED_RTOL, 0x3f84_7ae1_47ae_147b),
            (SHAPE_RTOL, 0x3f84_7ae1_47ae_147b),
            (SHAPE_DIAGNOSTIC_RTOL, 0x3f50_624d_d2f1_a9fc),
            (LATTICE_TOP_OFFSET_ULPS, 0x3fd8_7221_91a0_2d60),
            (LATTICE_SPACING_STRETCH, 0x3f34_dc5a_8d18_5aa3),
        ];
        for (value, bits) in cases {
            assert_eq!(value.to_bits(), bits, "{value}");
        }
    }
}
