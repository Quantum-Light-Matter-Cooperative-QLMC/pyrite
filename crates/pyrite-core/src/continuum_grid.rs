//! Continuum energy-grid node placement, ported bit for bit from
//! `pyrite._continuum_grid`.
//!
//! Everything here mirrors one Python function; the doc comments name the
//! twin. The material lookups that feed these functions (absorption edges,
//! `case_endpoint_eV`, `_medium_elements`, `_stack_floor_eV`,
//! `continuum_refinement_marks`, and the `RefinementMark` construction) stay
//! in Python: the functions of this module take the plain numbers and arrays
//! those lookups produced, as [`Mark`] values.

use core::cmp::Ordering;

use crate::GridError;

/// Baseline spacing in `u = ln E` of the default continuum grid (#278).
///
/// Python twin: `pyrite._continuum_grid.CONTINUUM_LOG_STEP`.
pub const CONTINUUM_LOG_STEP: f64 = 0.0025;

/// Two refinement coordinates closer than this fraction of the local target
/// spacing are the same coordinate as far as the model is concerned.
///
/// Python twin: `pyrite._continuum_grid.MERGE_FRACTION`.
pub const MERGE_FRACTION: f64 = 0.25;

/// `exp(x)` by a fixed-length Taylor sum in correctly rounded IEEE basic ops.
///
/// Python twin: `pyrite._continuum_grid._exp_series(x, terms = 14)`. Libm and
/// NumPy's CPU-dispatched SIMD transcendentals differ by an ulp or two between
/// machines; `+`, `*`, `/` on float64 do not, so the identity-relevant grid may
/// use nothing else. `term = term * x / k` keeps the Python grouping
/// `(term * x) / k`; `k` converts to float64 exactly for every `k < 2^53`.
#[must_use]
pub const fn exp_series(x: f64, terms: usize) -> f64 {
    let mut term = 1.0;
    let mut total = 1.0;
    let mut k = 1;
    while k <= terms {
        term = term * x / k as f64;
        total = total + term;
        k += 1;
    }
    total
}

/// Per-node ratio of the default continuum grid, `exp(CONTINUUM_LOG_STEP)`
/// evaluated once by [`exp_series`], so every machine builds the same bits.
///
/// Python twin: `pyrite._continuum_grid.CONTINUUM_RATIO`.
pub const CONTINUUM_RATIO: f64 = exp_series(CONTINUUM_LOG_STEP, 14);

/// Upper bound on a neighbourhood sample count of [`Mark::nodes`]; beyond it
/// the Python twin's `np.arange` allocation fails instead of looping.
const MAX_SAMPLES: i64 = 100_000_000;

/// One feature the geometric baseline cannot resolve.
///
/// Python twin: `pyrite._continuum_grid.RefinementMark`, passed in as plain
/// fields: `kind`, `label`, `anchors_eV`, `first_eV`, `last_eV`, `spacing_eV`,
/// `centred`. `kind` and `label` are carried for the reports only; the numerics
/// use `anchors`, `first`, `last`, `spacing` and `centred`.
#[derive(Clone, Debug)]
pub struct Mark {
    /// Feature kind: `"absorption-edge"` or `"kinematic-endpoint"`.
    pub kind: String,
    /// Feature label, reported in `split_anchor_pairs`.
    pub label: String,
    /// Coordinates that must appear in the refined grid exactly.
    pub anchors: Vec<f64>,
    /// Lower bound of the neighbourhood sampled at `spacing`.
    pub first: f64,
    /// Upper bound of the neighbourhood sampled at `spacing`.
    pub last: f64,
    /// Neighbourhood sample spacing.
    pub spacing: f64,
    /// Whether the feature sits exactly at the pair's midpoint.
    pub centred: bool,
}

impl Mark {
    /// Anchors plus the neighbourhood samples, sorted and merged.
    ///
    /// Python twin: `RefinementMark.nodes()`. Anchors always survive; a sample
    /// within `MERGE_FRACTION * spacing` of a kept value is dropped rather than
    /// kept beside it.
    ///
    /// # Errors
    ///
    /// Returns an error when `int(np.floor((last - first) / spacing))` would
    /// raise (NaN/infinity/oversized), or when `min()` runs over an empty
    /// sequence, exactly where the Python twin raises.
    pub fn nodes(&self) -> Result<Vec<f64>, GridError> {
        let anchors = unique(&self.anchors);
        if !(self.last > self.first && self.spacing > 0.0) {
            return Ok(anchors);
        }
        let quotient = (self.last - self.first) / self.spacing;
        let count = py_int(quotient.floor())? + 1;
        let count = if count < 1 { 1 } else { count };
        if count > MAX_SAMPLES {
            return Err(GridError::CountTooLarge);
        }
        let tolerance = MERGE_FRACTION * self.spacing;
        let mut kept: Vec<f64> = anchors.clone();
        let mut i: i64 = 0;
        while i < count {
            let sample = self.first + self.spacing * i as f64;
            if kept.is_empty() {
                return Err(GridError::MinEmptySequence);
            }
            let mut nearest = (sample - kept[0]).abs();
            for value in &kept[1..] {
                let distance = (sample - value).abs();
                if distance < nearest {
                    nearest = distance;
                }
            }
            if nearest > tolerance {
                kept.push(sample);
            }
            i += 1;
        }
        Ok(unique(&kept))
    }
}

/// `floor * ratio**k` by repeated multiplication, closed exactly at `stop`.
///
/// Python twin: `pyrite._continuum_grid._deterministic_geometric_nodes`.
/// `E[0]` is exactly `floor` and the last node exactly `stop`; a final
/// interval narrower than half a step is absorbed by dropping the last lattice
/// node.
#[must_use]
pub fn deterministic_geometric_nodes(floor: f64, stop: f64, ratio: f64) -> Vec<f64> {
    let mut nodes = vec![floor];
    let mut value = floor;
    loop {
        value *= ratio;
        if value >= stop {
            break;
        }
        nodes.push(value);
    }
    if nodes.len() > 1 && stop <= nodes[nodes.len() - 1] * (1.0 + 0.5 * (ratio - 1.0)) {
        nodes.pop();
    }
    nodes.push(stop);
    nodes
}

/// Geometric continuum nodes from `floor` to `stop`, `num` of them.
///
/// Python twin: `pyrite._continuum_grid.geometric_continuum_grid` once the
/// `photon_continuum_floor_eV` lookup has produced `floor` (the
/// `floor_eV < derived` refusal needs the looked-up floor and stays in
/// Python). The node computation is `np.geomspace(floor, stop, int(num))`,
/// ported in [`geomspace`].
///
/// Validation: photon-continuum-floor
///
/// # Errors
///
/// Returns the `ValueError`/`OverflowError` the Python twin raises for a
/// non-finite `floor`, a `stop` not finite and above `floor`, or a `num` that
/// is not an integer of at least 2.
pub fn geometric_continuum_grid(floor: f64, stop: f64, num: f64) -> Result<Vec<f64>, GridError> {
    if !floor.is_finite() {
        return Err(GridError::FloorNotFinite);
    }
    if !stop.is_finite() || stop <= floor {
        return Err(GridError::StopNotAboveFloor { floor });
    }
    if num.is_nan() {
        return Err(GridError::NumNaN);
    }
    if num.is_infinite() {
        return Err(GridError::NumInfinite);
    }
    let truncated = num.trunc();
    if truncated != num || truncated < 2.0 {
        return Err(GridError::NumNotInteger);
    }
    if truncated > usize::MAX as f64 {
        return Err(GridError::NumTooLarge);
    }
    geomspace(floor, stop, truncated as usize)
}

/// `np.geomspace(start, stop, num)` for float64 scalars, endpoint included.
///
/// Mirrors NumPy 2.5's `geomspace` -> `logspace` -> `linspace` chain exactly:
/// `log_start`/`log_stop` are `log10` of the sign-corrected endpoints, `y` is
/// `arange(num) * step + log_start` (or `(arange / div) * delta + log_start`
/// when `step == 0`), `y[num-1]` is forced to `log_stop`, each `y` is raised
/// with `power(10.0, y)`, and the endpoints are forced back to the (sign
/// corrected) `start`/`stop` before the sign is restored. `f64::log10` and the
/// `pow` libcall behind `f64::powf` (see the `black_box` note in the body) are
/// the same platform libm calls as NumPy's float64 `log10`/`power` ufuncs on
/// the same machine.
fn geomspace(start: f64, stop: f64, num: usize) -> Result<Vec<f64>, GridError> {
    if start == 0.0 || stop == 0.0 {
        return Err(GridError::GeomspaceZero);
    }
    if num == 0 {
        return Ok(Vec::new());
    }
    let out_sign = np_sign(start);
    let start = start / out_sign;
    let stop = stop / out_sign;
    let log_start = start.log10();
    let log_stop = stop.log10();
    let div = (num - 1) as f64;
    let delta = log_stop - log_start;
    let step = delta / div;
    let mut y: Vec<f64> = Vec::new();
    y.try_reserve_exact(num)
        .map_err(|_| GridError::NumTooLarge)?;
    let mut i = 0;
    while i < num {
        let yi = i as f64;
        let scaled = if step == 0.0 {
            (yi / div) * delta
        } else {
            yi * step
        };
        y.push(scaled + log_start);
        i += 1;
    }
    if num > 1 {
        y[num - 1] = log_stop;
    }
    let mut result: Vec<f64> = Vec::new();
    result
        .try_reserve_exact(num)
        .map_err(|_| GridError::NumTooLarge)?;
    // A literal `10.0f64.powf(y)` is lowered by LLVM to libSystem's `exp10(y)`,
    // which differs from `pow(10, y)` by an ulp on some inputs; NumPy's
    // `np.power(10.0, y)` calls `pow`, so the base goes through `black_box` to
    // keep the real `pow` libcall.
    let base = core::hint::black_box(10.0f64);
    for value in &y {
        result.push(base.powf(*value));
    }
    if num > 0 {
        result[0] = start;
    }
    if num > 1 {
        result[num - 1] = stop;
    }
    for value in &mut result {
        *value *= out_sign;
    }
    Ok(result)
}

/// The baseline's own log step, as `refined_continuum_grid` computes it:
/// `np.log(baseline[-1] / baseline[0]) / (baseline.size - 1)`.
///
/// Python twin: the `log_step` line of
/// `pyrite._continuum_grid.refined_continuum_grid`. It feeds the endpoint
/// mark's `local_spacing_eV` (`endpoint * log_step`), which the Python caller
/// builds; `f64::ln` lowers to the same platform libm call as NumPy's float64
/// `log` ufunc on the same machine.
#[must_use]
pub fn baseline_log_step(baseline: &[f64]) -> f64 {
    if baseline.is_empty() {
        return f64::NAN;
    }
    (baseline[baseline.len() - 1] / baseline[0]).ln() / (baseline.len() - 1) as f64
}

/// Re-anchor centred pairs whose spans overlap so every feature keeps its
/// boundary.
///
/// Python twin: `pyrite._continuum_grid._join_overlapping_pairs`. Returns the
/// per-mark anchor lists (re-anchored where joined, in input order) and how
/// many marks were re-anchored; only the anchors change, so the labels and the
/// other fields are not returned.
#[must_use]
pub fn join_overlapping_pairs(marks: &[Mark], lo: f64, hi: f64) -> (Vec<Vec<f64>>, usize) {
    let mut result: Vec<Vec<f64>> = marks.iter().map(|mark| mark.anchors.clone()).collect();
    let mut centred: Vec<(f64, usize)> = Vec::new();
    for (index, mark) in marks.iter().enumerate() {
        if mark.centred
            && mark.anchors.len() == 2
            && lo < py_min(&mark.anchors)
            && py_max(&mark.anchors) < hi
        {
            // sum(anchors) starts at int 0, and 0 + a is exactly a.
            let feature = (mark.anchors[0] + mark.anchors[1]) / 2.0;
            centred.push((feature, index));
        }
    }
    centred.sort_by(|a, b| py_cmp(a.0, b.0).then(a.1.cmp(&b.1)));

    fn flush(
        result: &mut [Vec<f64>],
        nodes: &[f64],
        members: &[usize],
        shared_with: &[(usize, usize)],
    ) -> usize {
        for &(index, k) in shared_with {
            result[index] = vec![nodes[k], nodes[k + 1]];
        }
        if members.len() < 2 {
            return shared_with.len();
        }
        for (k, &member) in members.iter().enumerate() {
            result[member] = vec![nodes[k], nodes[k + 1]];
        }
        members.len() + shared_with.len()
    }

    let mut joined = 0usize;
    let mut nodes: Vec<f64> = Vec::new();
    let mut members: Vec<usize> = Vec::new();
    let mut shared_with: Vec<(usize, usize)> = Vec::new();
    for &(feature, index) in &centred {
        let (below, above) = sorted2(&marks[index].anchors);
        if !members.is_empty() {
            let last = members[members.len() - 1];
            let prior = 0.5 * (nodes[nodes.len() - 2] + nodes[nodes.len() - 1]);
            let tolerance = MERGE_FRACTION * py_min2(marks[index].spacing, marks[last].spacing);
            if below - nodes[nodes.len() - 1] <= tolerance {
                if feature - prior <= tolerance {
                    shared_with.push((index, members.len() - 1));
                    continue;
                }
                let candidate: Vec<f64> = if members.len() == 1 {
                    let shared = 0.5 * (prior + feature);
                    vec![2.0 * prior - shared, shared]
                } else {
                    nodes.clone()
                };
                let following = 2.0 * feature - candidate[candidate.len() - 1];
                let half = 0.5 * tolerance;
                if candidate[candidate.len() - 1] < feature - half && following > feature + half {
                    nodes = candidate;
                    nodes.push(following);
                    members.push(index);
                    continue;
                }
            }
        }
        joined += flush(&mut result, &nodes, &members, &shared_with);
        nodes = vec![below, above];
        members = vec![index];
        shared_with.clear();
    }
    joined += flush(&mut result, &nodes, &members, &shared_with);
    (result, joined)
}

/// Interior anchors, samples, their half-spacing guards, and anchor pairs.
///
/// Python twin: `pyrite._continuum_grid._split_mark_nodes`.
#[derive(Debug)]
pub struct SplitParts {
    /// Sorted interior anchors.
    pub anchors: Vec<f64>,
    /// Half spacing of the mark that produced each anchor; an anchor several
    /// marks share keeps the finest guard.
    pub anchor_guard: Vec<f64>,
    /// Sorted interior samples (mark nodes that are not interior anchors).
    pub samples: Vec<f64>,
    /// Half spacing of the mark that produced each sample.
    pub sample_guard: Vec<f64>,
    /// `(lo, hi)` span of every mark with two or more interior anchors.
    pub pairs: Vec<(f64, f64)>,
}

/// Split the marks into the parts [`refine_continuum_nodes`] merges.
///
/// Python twin: `pyrite._continuum_grid._split_mark_nodes(marks, lo, hi)`.
///
/// # Errors
///
/// Returns an error where `RefinementMark.nodes()` raises.
pub fn split_mark_nodes(marks: &[Mark], lo: f64, hi: f64) -> Result<SplitParts, GridError> {
    let mut anchor_parts: Vec<(f64, f64)> = Vec::new();
    let mut sample_parts: Vec<(f64, f64)> = Vec::new();
    let mut pairs: Vec<(f64, f64)> = Vec::new();
    for mark in marks {
        let half = 0.5 * mark.spacing;
        let mut own = unique(&mark.anchors);
        own.retain(|&value| value > lo && value < hi);
        anchor_parts.extend(own.iter().map(|&value| (value, half)));
        if own.len() >= 2 {
            pairs.push((own[0], own[own.len() - 1]));
        }
        let nodes = mark.nodes()?;
        for &value in &nodes {
            // (nodes > lo) & (nodes < hi) & ~np.isin(nodes, own)
            if value > lo && value < hi && !own.contains(&value) {
                sample_parts.push((value, half));
            }
        }
    }

    let (mut anchors, mut anchor_guard) = sorted_parts(&anchor_parts);
    if !anchors.is_empty() {
        // Sorted by (value, guard): the first of each run of equal values
        // carries the finest guard. Kept where np.diff(anchors) > 0.0.
        let mut keep: Vec<usize> = Vec::with_capacity(anchors.len());
        for i in 0..anchors.len() {
            if i == 0 || (anchors[i] - anchors[i - 1]) > 0.0 {
                keep.push(i);
            }
        }
        let kept_anchors: Vec<f64> = keep.iter().map(|&i| anchors[i]).collect();
        let kept_guard: Vec<f64> = keep.iter().map(|&i| anchor_guard[i]).collect();
        anchors = kept_anchors;
        anchor_guard = kept_guard;
    }
    let (samples, sample_guard) = sorted_parts(&sample_parts);
    Ok(SplitParts {
        anchors,
        anchor_guard,
        samples,
        sample_guard,
        pairs,
    })
}

/// Whether each value lies strictly between the two anchors of some pair.
///
/// Python twin: `pyrite._continuum_grid._strictly_inside_pairs`.
#[must_use]
pub fn strictly_inside_pairs(values: &[f64], pairs: &[(f64, f64)]) -> Vec<bool> {
    if values.is_empty() || pairs.is_empty() {
        return vec![false; values.len()];
    }
    values
        .iter()
        .map(|&value| pairs.iter().any(|&(lo, hi)| value > lo && value < hi))
        .collect()
}

/// The node-count cost of a refinement, as `refine_continuum_nodes` reports it.
#[derive(Debug)]
pub struct RefineSummary {
    /// Nodes of the baseline grid.
    pub baseline_nodes: usize,
    /// `merged.size - baseline.size` (may be negative when displaced baseline
    /// nodes outnumber added mark nodes).
    pub added_nodes: i64,
    /// Baseline nodes replaced by a mark node or strictly inside a pair.
    pub displaced_baseline_nodes: usize,
    /// Kept mark nodes (anchors plus kept samples).
    pub mark_nodes: usize,
    /// Centred pairs re-anchored as one chain.
    pub joined_anchor_pairs: usize,
    /// Labels of any pair left split.
    pub split_anchor_pairs: Vec<String>,
    /// Whether the Python twin took one of its early returns, whose summary
    /// carries only `baseline_nodes` and `added_nodes`.
    pub early: bool,
}

/// Merge refinement marks into a baseline grid, keeping the band fixed.
///
/// Python twin: `pyrite._continuum_grid.refine_continuum_nodes`. Every anchor
/// survives (#1171): no sample or baseline node is kept strictly inside any
/// mark's anchor pair, and centred pairs whose spans overlap are re-anchored as
/// one chain ([`join_overlapping_pairs`]). The band endpoints are never
/// dropped.
///
/// Validation: continuum-node-refinement
///
/// # Errors
///
/// Returns the `ValueError` the Python twin raises for a baseline that is not
/// 1-D with at least two finite, strictly increasing nodes, or where
/// `RefinementMark.nodes()` raises.
pub fn refine_continuum_nodes(
    baseline: &[f64],
    marks: &[Mark],
) -> Result<(Vec<f64>, RefineSummary), GridError> {
    if baseline.len() < 2 {
        return Err(GridError::BaselineTooShort);
    }
    if baseline.iter().any(|value| !value.is_finite())
        || baseline.windows(2).any(|pair| pair[1] - pair[0] <= 0.0)
    {
        return Err(GridError::BaselineNotStrictlyIncreasing);
    }
    let early_summary = || RefineSummary {
        baseline_nodes: baseline.len(),
        added_nodes: 0,
        displaced_baseline_nodes: 0,
        mark_nodes: 0,
        joined_anchor_pairs: 0,
        split_anchor_pairs: Vec::new(),
        early: true,
    };
    if marks.is_empty() {
        return Ok((baseline.to_vec(), early_summary()));
    }
    let lo = baseline[0];
    let hi = baseline[baseline.len() - 1];
    let (joined_anchors, joined) = join_overlapping_pairs(marks, lo, hi);
    let joined_marks: Vec<Mark> = marks
        .iter()
        .zip(joined_anchors)
        .map(|(mark, anchors)| Mark {
            kind: mark.kind.clone(),
            label: mark.label.clone(),
            anchors,
            first: mark.first,
            last: mark.last,
            spacing: mark.spacing,
            centred: mark.centred,
        })
        .collect();
    let parts = split_mark_nodes(&joined_marks, lo, hi)?;
    let anchors = parts.anchors;
    let anchor_guard = parts.anchor_guard;
    let samples = parts.samples;
    let sample_guard = parts.sample_guard;
    let pairs = parts.pairs;
    if anchors.is_empty() && samples.is_empty() {
        return Ok((baseline.to_vec(), early_summary()));
    }

    let inside = strictly_inside_pairs(&samples, &pairs);
    let mut kept_samples: Vec<f64> = Vec::new();
    let mut kept_sample_guard: Vec<f64> = Vec::new();
    for (i, &sample) in samples.iter().enumerate() {
        if !inside[i] {
            kept_samples.push(sample);
            kept_sample_guard.push(sample_guard[i]);
        }
    }
    let count = kept_samples.len();
    let mut keep = vec![true; count];
    let mut last_kept: i64 = -1;
    for index in 0..count {
        let sample = kept_samples[index];
        let right = searchsorted_left(&anchors, sample);
        let mut near: Vec<(f64, f64)> = Vec::with_capacity(3);
        for i in [right as i64 - 1, right as i64] {
            if i >= 0 && (i as usize) < anchors.len() {
                let u = i as usize;
                near.push((anchors[u], anchor_guard[u]));
            }
        }
        if last_kept >= 0 {
            let last = last_kept as usize;
            near.push((kept_samples[last], kept_sample_guard[last]));
        }
        let guard_here = kept_sample_guard[index];
        let mut displaced = false;
        for &(value, other) in &near {
            if (sample - value).abs() <= MERGE_FRACTION * 2.0 * py_min2(guard_here, other) {
                displaced = true;
                break;
            }
        }
        if displaced {
            keep[index] = false;
        } else {
            last_kept = index as i64;
        }
    }

    let mut new_nodes: Vec<f64> = anchors.clone();
    let mut guard: Vec<f64> = anchor_guard.clone();
    for i in 0..count {
        if keep[i] {
            new_nodes.push(kept_samples[i]);
            guard.push(kept_sample_guard[i]);
        }
    }
    // np.argsort(new_nodes, kind="stable"): Rust's sort_by is stable too.
    let mut order: Vec<usize> = (0..new_nodes.len()).collect();
    order.sort_by(|&a, &b| py_cmp(new_nodes[a], new_nodes[b]));
    let new_nodes: Vec<f64> = order.iter().map(|&i| new_nodes[i]).collect();
    let guard: Vec<f64> = order.iter().map(|&i| guard[i]).collect();
    let mark_nodes = new_nodes.len();

    let mut displaced = vec![false; baseline.len()];
    let last_index = mark_nodes as i64 - 1;
    for (i, &node) in baseline.iter().enumerate() {
        let nearest = searchsorted_left(&new_nodes, node);
        let left = (nearest as i64 - 1).clamp(0, last_index) as usize;
        let right = (nearest as i64).clamp(0, last_index) as usize;
        let inside_pair = pairs.iter().any(|&(p0, p1)| node > p0 && node < p1);
        displaced[i] = (node - new_nodes[left]).abs() < guard[left]
            || (node - new_nodes[right]).abs() < guard[right]
            || inside_pair;
    }
    displaced[0] = false;
    let last = displaced.len() - 1;
    displaced[last] = false;

    let mut merged_input: Vec<f64> = Vec::with_capacity(baseline.len() + mark_nodes);
    for (i, &node) in baseline.iter().enumerate() {
        if !displaced[i] {
            merged_input.push(node);
        }
    }
    merged_input.extend_from_slice(&new_nodes);
    let merged = unique(&merged_input);

    let split_anchor_pairs: Vec<String> = joined_marks
        .iter()
        .filter(|mark| {
            mark.anchors.len() >= 2
                && lo < py_min(&mark.anchors)
                && py_max(&mark.anchors) < hi
                && merged
                    .iter()
                    .any(|&value| value > py_min(&mark.anchors) && value < py_max(&mark.anchors))
        })
        .map(|mark| mark.label.clone())
        .collect();
    let summary = RefineSummary {
        baseline_nodes: baseline.len(),
        added_nodes: merged.len() as i64 - baseline.len() as i64,
        displaced_baseline_nodes: displaced.iter().filter(|&&d| d).count(),
        mark_nodes,
        joined_anchor_pairs: joined,
        split_anchor_pairs,
        early: false,
    };
    Ok((merged, summary))
}

/// The geometric baseline refined at the given marks: the numeric core of
/// `refined_continuum_grid` once the material lookups have produced `floor`
/// and the marks.
///
/// Python twin: `pyrite._continuum_grid.refined_continuum_grid` with the
/// `log_step` line evaluated by [`baseline_log_step`] and the marks built by
/// the caller (the Python twin passes `endpoint * log_step` as the endpoint
/// mark's `local_spacing_eV`).
///
/// Validation: continuum-node-refinement
///
/// # Errors
///
/// Returns the errors of [`geometric_continuum_grid`] and
/// [`refine_continuum_nodes`].
pub fn refined_continuum_grid(
    floor: f64,
    stop: f64,
    num: f64,
    marks: &[Mark],
) -> Result<(Vec<f64>, RefineSummary), GridError> {
    let baseline = geometric_continuum_grid(floor, stop, num)?;
    refine_continuum_nodes(&baseline, marks)
}

/// Default continuum grid for one case: refined geometric, floor to past the
/// endpoint. The numeric core once `_stack_floor_eV` has produced `floor` and
/// `continuum_refinement_marks` the marks.
///
/// Python twin: `pyrite._continuum_grid.automatic_continuum_grid`. The baseline
/// is [`deterministic_geometric_nodes`] from `floor` to `endpoint * ratio`
/// with `ratio = CONTINUUM_RATIO` when `step == CONTINUUM_LOG_STEP`, else
/// `exp_series(step)`.
///
/// Validation: continuum-node-refinement
///
/// # Errors
///
/// Returns the `ValueError` the Python twin raises for a non-positive finite
/// `endpoint` or `step`, or an `endpoint * ratio` not above the floor, and the
/// errors of [`refine_continuum_nodes`].
pub fn automatic_continuum_grid(
    floor: f64,
    endpoint: f64,
    step: f64,
    marks: &[Mark],
) -> Result<Vec<f64>, GridError> {
    if !endpoint.is_finite() || endpoint <= 0.0 {
        return Err(GridError::EndpointNotPositive);
    }
    if !step.is_finite() || step <= 0.0 {
        return Err(GridError::StepNotPositive);
    }
    let ratio = if step == CONTINUUM_LOG_STEP {
        CONTINUUM_RATIO
    } else {
        exp_series(step, 14)
    };
    let stop = endpoint * ratio;
    if stop <= floor {
        return Err(GridError::EndpointBelowFloor { endpoint, floor });
    }
    let baseline = deterministic_geometric_nodes(floor, stop, ratio);
    let (nodes, _summary) = refine_continuum_nodes(&baseline, marks)?;
    Ok(nodes)
}

/// `np.unique`: sort (NaN last, `-0.0` before `0.0`) and deduplicate
/// equal-or-NaN neighbours, keeping the first of each run.
fn unique(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.dedup_by(|a, b| *a == *b || (a.is_nan() && b.is_nan()));
    sorted
}

/// Python's `<`-based comparison: `a < b`, else `b < a`, else equal. Unlike
/// [`f64::total_cmp`] this treats NaN as equal to everything and `-0.0` as
/// equal to `0.0`, which is what `sorted()` on Python tuples does.
fn py_cmp(a: f64, b: f64) -> Ordering {
    if a < b {
        Ordering::Less
    } else if b < a {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Python's `min(a, b)`: `b` only when strictly smaller, so NaN does not
/// propagate and `-0.0`/`0.0` resolve to the first argument. Never
/// `f64::min`.
fn py_min2(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Python's `min(values)` fold over a non-empty slice (NaN on an empty one,
/// where the Python twin raises instead).
fn py_min(values: &[f64]) -> f64 {
    let mut best = match values.first() {
        Some(&value) => value,
        None => return f64::NAN,
    };
    for &value in &values[1..] {
        if value < best {
            best = value;
        }
    }
    best
}

/// Python's `max(values)` fold over a non-empty slice (NaN on an empty one).
fn py_max(values: &[f64]) -> f64 {
    let mut best = match values.first() {
        Some(&value) => value,
        None => return f64::NAN,
    };
    for &value in &values[1..] {
        if best < value {
            best = value;
        }
    }
    best
}

/// Python's `sorted` of two values.
fn sorted2(values: &[f64]) -> (f64, f64) {
    let a = values.first().copied().unwrap_or(f64::NAN);
    let b = values.get(1).copied().unwrap_or(f64::NAN);
    if b < a { (b, a) } else { (a, b) }
}

/// Python's `sorted(parts)` of `(value, guard)` tuples: lexicographic by the
/// `<`-based comparison, so equal values order by guard.
fn sorted_parts(parts: &[(f64, f64)]) -> (Vec<f64>, Vec<f64>) {
    if parts.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mut sorted = parts.to_vec();
    sorted.sort_by(|a, b| py_cmp(a.0, b.0).then_with(|| py_cmp(a.1, b.1)));
    let values: Vec<f64> = sorted.iter().map(|part| part.0).collect();
    let guards: Vec<f64> = sorted.iter().map(|part| part.1).collect();
    (values, guards)
}

/// `np.searchsorted(a, v)` with the default `side="left"`: the first index
/// whose element is not `< v`; a NaN query returns the array length, as NumPy
/// does.
fn searchsorted_left(sorted: &[f64], v: f64) -> usize {
    if v.is_nan() {
        return sorted.len();
    }
    let mut lo = 0usize;
    let mut hi = sorted.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        if sorted[mid] < v {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Python's `int(v)` on a float: truncation toward zero, with the exceptions
/// `int()` raises for NaN and infinities.
fn py_int(v: f64) -> Result<i64, GridError> {
    if v.is_nan() {
        return Err(GridError::CountNaN);
    }
    if v.is_infinite() {
        return Err(GridError::CountInfinite);
    }
    let truncated = v.trunc();
    if truncated.abs() >= 9.223_372_036_854_776e18 {
        return Err(GridError::CountTooLarge);
    }
    Ok(truncated as i64)
}

/// NumPy's `np.sign` (not `f64::signum`, which maps `±0.0` to `±1.0`).
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(anchors: &[f64], first: f64, last: f64, spacing: f64, centred: bool) -> Mark {
        Mark {
            kind: "absorption-edge".to_string(),
            label: "test".to_string(),
            anchors: anchors.to_vec(),
            first,
            last,
            spacing,
            centred,
        }
    }

    #[test]
    fn deterministic_nodes_close_exactly_at_stop() {
        // Python: _deterministic_geometric_nodes(1.0, 29000.0, CONTINUUM_RATIO)
        // has 4111 nodes, first 1.0, second CONTINUUM_RATIO, last 29000.0.
        let nodes = deterministic_geometric_nodes(1.0, 29000.0, CONTINUUM_RATIO);
        assert_eq!(nodes.len(), 4111);
        assert_eq!(nodes[0].to_bits(), 1.0f64.to_bits());
        assert_eq!(nodes[1].to_bits(), CONTINUUM_RATIO.to_bits());
        assert_eq!(nodes[4110].to_bits(), 29000.0f64.to_bits());
    }

    #[test]
    fn unique_sorts_nan_last_and_dedups() {
        let values = [3.0, f64::NAN, 1.0, f64::NAN, -0.0, 0.0];
        let out = unique(&values);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].to_bits(), (-0.0f64).to_bits());
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 3.0);
        assert!(out[3].is_nan());
        let with_nan = unique(&[f64::NAN, 1.0, f64::NAN]);
        assert_eq!(with_nan.len(), 2);
        assert_eq!(with_nan[0], 1.0);
        assert!(with_nan[1].is_nan());
    }

    #[test]
    fn searchsorted_matches_numpy_left_side() {
        let a = [1.0, 2.0, 2.0, 5.0];
        for (v, expected) in [
            (0.5, 0usize),
            (1.0, 0),
            (2.0, 1),
            (3.0, 3),
            (5.0, 3),
            (6.0, 4),
            (f64::NAN, 4),
            (f64::NEG_INFINITY, 0),
            (f64::INFINITY, 4),
        ] {
            assert_eq!(searchsorted_left(&a, v), expected, "v={v}");
        }
    }

    #[test]
    fn py_min_max_follow_python_not_ieee() {
        assert!(py_min2(f64::NAN, 5.0).is_nan());
        assert_eq!(py_min2(5.0, f64::NAN), 5.0);
        assert_eq!(py_min2(-0.0, 0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(py_max(&[-0.0, 0.0]).to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn refine_without_marks_returns_the_baseline() {
        let baseline = vec![1.0, 2.0, 4.0, 8.0];
        let (nodes, summary) = refine_continuum_nodes(&baseline, &[]).unwrap();
        assert_eq!(nodes, baseline);
        assert_eq!(summary.added_nodes, 0);
        assert_eq!(summary.baseline_nodes, 4);
    }

    #[test]
    fn refine_rejects_bad_baselines() {
        assert!(matches!(
            refine_continuum_nodes(&[1.0], &[]),
            Err(GridError::BaselineTooShort)
        ));
        assert!(matches!(
            refine_continuum_nodes(&[1.0, 1.0], &[]),
            Err(GridError::BaselineNotStrictlyIncreasing)
        ));
        assert!(matches!(
            refine_continuum_nodes(&[1.0, f64::NAN], &[]),
            Err(GridError::BaselineNotStrictlyIncreasing)
        ));
    }

    #[test]
    fn geometric_grid_validates_like_python() {
        assert!(matches!(
            geometric_continuum_grid(f64::NAN, 10.0, 4.0),
            Err(GridError::FloorNotFinite)
        ));
        assert!(matches!(
            geometric_continuum_grid(1.0, 1.0, 4.0),
            Err(GridError::StopNotAboveFloor { .. })
        ));
        assert!(matches!(
            geometric_continuum_grid(1.0, 10.0, 1.0),
            Err(GridError::NumNotInteger)
        ));
        assert!(matches!(
            geometric_continuum_grid(1.0, 10.0, 2.5),
            Err(GridError::NumNotInteger)
        ));
        assert!(matches!(
            geometric_continuum_grid(1.0, 10.0, f64::NAN),
            Err(GridError::NumNaN)
        ));
        assert!(matches!(
            geometric_continuum_grid(1.0, 10.0, f64::INFINITY),
            Err(GridError::NumInfinite)
        ));
        // np.geomspace(30.0, 29000.0, 5) bits, from Python.
        let nodes = geometric_continuum_grid(30.0, 29000.0, 5.0).unwrap();
        let expected = [
            0x403e_0000_0000_0000u64,
            0x4064_e8ea_774f_e2c2,
            0x408d_25e7_3ae6_0984,
            0x40b4_50e7_589d_33aa,
            0x40dc_5200_0000_0000,
        ];
        assert_eq!(
            nodes.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            expected
        );
    }

    #[test]
    fn mark_nodes_drop_samples_near_anchors() {
        // Anchors only when last <= first or spacing <= 0.
        let m = mark(&[10.0, 12.0], 12.0, 10.0, 1.0, true);
        assert_eq!(m.nodes().unwrap(), vec![10.0, 12.0]);
        // Samples at spacing 1.0 from 9.0 to 13.0; the 10.0/12.0 samples are
        // within MERGE_FRACTION * spacing of the anchors and get dropped.
        let m = mark(&[10.0, 12.0], 9.0, 13.0, 1.0, true);
        assert_eq!(m.nodes().unwrap(), vec![9.0, 10.0, 11.0, 12.0, 13.0]);
    }

    #[test]
    fn join_overlapping_pairs_reanchors_a_chain() {
        // Two centred pairs 4 eV apart with 10 eV spacing overlap and chain.
        let marks = [
            mark(&[95.0, 105.0], 90.0, 110.0, 10.0, true),
            mark(&[99.0, 109.0], 94.0, 114.0, 10.0, true),
        ];
        let (anchors, joined) = join_overlapping_pairs(&marks, 1.0, 1000.0);
        assert!(joined >= 2);
        assert_eq!(anchors.len(), 2);
        // Every feature sits on a bin boundary: (a[k] + a[k+1]) / 2 == feature.
        for anchors in &anchors {
            assert_eq!(anchors.len(), 2);
        }
    }

    #[test]
    fn automatic_grid_validates_endpoint_and_step() {
        assert!(matches!(
            automatic_continuum_grid(1.0, -1.0, 0.0025, &[]),
            Err(GridError::EndpointNotPositive)
        ));
        assert!(matches!(
            automatic_continuum_grid(1.0, 10.0, 0.0, &[]),
            Err(GridError::StepNotPositive)
        ));
        assert!(matches!(
            automatic_continuum_grid(1e9, 10.0, 0.0025, &[]),
            Err(GridError::EndpointBelowFloor { .. })
        ));
    }
}
