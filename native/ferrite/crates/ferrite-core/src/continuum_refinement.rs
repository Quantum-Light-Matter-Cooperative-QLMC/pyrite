//! Continuum mark merging from Ferrite 061da137324ce077e2d108e1075ac501777c3e58.
//! Sources: crates/pyrite-core/src/continuum_grid.rs and crates/pyrite-py/src/grids.rs.
//! Validation: continuum-node-refinement

const MERGE_FRACTION: f64 = 0.25;

#[derive(Debug)]
pub enum RefinementError<E> {
    BaselineTooShort,
    InvalidBaseline,
    InvalidMarks,
    TooManySamples,
    MissingAnchors,
    MixedZeroSort(E),
}

pub struct Mark {
    pub label: String,
    pub anchors: Vec<f64>,
    pub first: f64,
    pub last: f64,
    pub spacing: f64,
    pub centred: bool,
}

impl Mark {
    fn resolved(&self) -> bool {
        self.first.is_finite()
            && self.last.is_finite()
            && self.spacing.is_finite()
            && self.anchors.iter().all(|value| value.is_finite())
    }

    fn interior_span(&self, lo: f64, hi: f64) -> Option<(f64, f64)> {
        if self.anchors.len() < 2 {
            return None;
        }
        let below = self.anchors.iter().copied().reduce(f64::min)?;
        let above = self.anchors.iter().copied().reduce(f64::max)?;
        (lo < below && above < hi).then_some((below, above))
    }

    fn samples<E>(&self, anchors: &[f64]) -> Result<Vec<f64>, RefinementError<E>> {
        if self.last <= self.first || self.spacing <= 0.0 {
            return Ok(Vec::new());
        }
        let steps = ((self.last - self.first) / self.spacing).floor();
        if steps >= (isize::MAX as usize / size_of::<f64>()) as f64 {
            return Err(RefinementError::TooManySamples);
        }
        if anchors.is_empty() {
            return Err(RefinementError::MissingAnchors);
        }
        let tolerance = MERGE_FRACTION * self.spacing;
        let mut kept: Vec<f64> = Vec::new();
        for index in 0..=steps as usize {
            let value = self.first + self.spacing * index as f64;
            // Samples advance by one step, so the latest sample is the only
            // previous sample that can be within the quarter-step tolerance.
            if kept.last().is_some_and(|last| value - last <= tolerance) {
                continue;
            }
            if anchors
                .iter()
                .all(|anchor| (value - anchor).abs() > tolerance)
            {
                kept.push(value);
            }
        }
        Ok(kept)
    }
}

fn join_overlapping_pairs(marks: &mut [Mark], lo: f64, hi: f64) -> usize {
    let mut centred: Vec<_> = marks
        .iter()
        .enumerate()
        .filter(|(_, mark)| {
            mark.centred && mark.anchors.len() == 2 && mark.interior_span(lo, hi).is_some()
        })
        .map(|(index, mark)| ((mark.anchors[0] + mark.anchors[1]) / 2.0, index))
        .collect();
    centred.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));

    let mut joined = 0;
    let mut nodes: Vec<f64> = Vec::new();
    let mut members: Vec<usize> = Vec::new();
    let mut shared_with: Vec<(usize, usize)> = Vec::new();
    let flush =
        |marks: &mut [Mark], nodes: &[f64], members: &[usize], shared: &[(usize, usize)]| {
            for &(index, k) in shared {
                marks[index].anchors.copy_from_slice(&nodes[k..=k + 1]);
            }
            if members.len() < 2 {
                return shared.len();
            }
            for (k, &index) in members.iter().enumerate() {
                marks[index].anchors.copy_from_slice(&nodes[k..=k + 1]);
            }
            members.len() + shared.len()
        };
    for (feature, index) in centred {
        let (below, above) = marks[index].interior_span(lo, hi).unwrap();
        if let Some(&last) = members.last() {
            let left = nodes[nodes.len() - 2];
            let right = nodes[nodes.len() - 1];
            let prior = 0.5 * (left + right);
            let tolerance = MERGE_FRACTION * marks[index].spacing.min(marks[last].spacing);
            if below - right <= tolerance {
                if feature - prior <= tolerance {
                    shared_with.push((index, members.len() - 1));
                    continue;
                }
                let shared = if members.len() == 1 {
                    0.5 * (prior + feature)
                } else {
                    right
                };
                let following = 2.0 * feature - shared;
                let half = 0.5 * tolerance;
                if shared < feature - half && following > feature + half {
                    if members.len() == 1 {
                        nodes[0] = 2.0 * prior - shared;
                        nodes[1] = shared;
                    }
                    nodes.push(following);
                    members.push(index);
                    continue;
                }
            }
        }
        joined += flush(marks, &nodes, &members, &shared_with);
        nodes.clear();
        nodes.extend([below, above]);
        members.clear();
        members.push(index);
        shared_with.clear();
    }
    joined + flush(marks, &nodes, &members, &shared_with)
}

type GuardedNode = (f64, f64);

#[derive(Default)]
struct MarkNodes {
    anchors: Vec<GuardedNode>,
    samples: Vec<GuardedNode>,
    pairs: Vec<(f64, f64)>,
}

impl MarkNodes {
    fn split<E>(
        marks: &[Mark],
        lo: f64,
        hi: f64,
        sort_mixed_zeros: &impl Fn(Vec<f64>) -> Result<Vec<f64>, E>,
    ) -> Result<Self, RefinementError<E>> {
        let mut parts = Self::default();
        for mark in marks {
            let guard = 0.5 * mark.spacing;
            let mut own = sort_unique(mark.anchors.clone(), sort_mixed_zeros)?;
            let samples = mark.samples(&own)?;
            own.retain(|value| lo < *value && *value < hi);
            if own.len() >= 2 {
                parts.pairs.push((own[0], own[own.len() - 1]));
            }
            parts
                .anchors
                .extend(own.into_iter().map(|value| (value, guard)));
            parts.samples.extend(
                samples
                    .into_iter()
                    .filter(|value| lo < *value && *value < hi)
                    .map(|value| (value, guard)),
            );
        }
        // Deduplication keeps the finest guard for each anchor.
        let by_value_and_guard = |a: &GuardedNode, b: &GuardedNode| a.partial_cmp(b).unwrap();
        parts.anchors.sort_by(by_value_and_guard);
        parts.anchors.dedup_by(|a, b| a.0 == b.0);
        parts.samples.sort_by(by_value_and_guard);
        Ok(parts)
    }

    fn merge_samples(&mut self) {
        let mut kept = Vec::new();
        for &(sample, guard) in &self.samples {
            if strictly_inside(sample, &self.pairs) {
                continue;
            }
            let near = |&(value, other): &GuardedNode| {
                (sample - value).abs() <= MERGE_FRACTION * 2.0 * guard.min(other)
            };
            let right = self.anchors.partition_point(|node| node.0 < sample);
            if self.anchors.get(right).is_some_and(near)
                || right
                    .checked_sub(1)
                    .and_then(|i| self.anchors.get(i))
                    .is_some_and(near)
                || kept.last().is_some_and(near)
            {
                continue;
            }
            kept.push((sample, guard));
        }
        self.anchors.extend(kept);
        self.anchors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    }
}

fn sort_unique<E>(
    mut values: Vec<f64>,
    sort_mixed_zeros: &impl Fn(Vec<f64>) -> Result<Vec<f64>, E>,
) -> Result<Vec<f64>, RefinementError<E>> {
    // NumPy's default sort can keep either sign when it deduplicates -0 and +0.
    // Ask NumPy to resolve this bit-level tie on the original input order.
    if let Some(first) = values.iter().position(|&value| value == 0.0)
        && values[first + 1..].iter().any(|&value| {
            value == 0.0 && value.is_sign_negative() != values[first].is_sign_negative()
        })
    {
        return sort_mixed_zeros(values).map_err(RefinementError::MixedZeroSort);
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values.dedup();
    Ok(values)
}

fn strictly_inside(value: f64, pairs: &[(f64, f64)]) -> bool {
    pairs.iter().any(|&(lo, hi)| lo < value && value < hi)
}

fn stands_in_for(value: f64, nodes: &[GuardedNode]) -> bool {
    let nearest = nodes.partition_point(|node| node.0 < value);
    let last = nodes.len() - 1;
    [nearest.saturating_sub(1).min(last), nearest.min(last)]
        .into_iter()
        .any(|index| (value - nodes[index].0).abs() < nodes[index].1)
}

pub struct Refinement {
    pub displaced: usize,
    pub mark_nodes: usize,
    pub joined: usize,
    pub split: Vec<String>,
}

/// Merge pre-resolved marks into an owned baseline.
///
/// `sort_mixed_zeros` receives values in their original order only when both
/// signs of zero occur. It returns sorted, deduplicated values with the zero
/// sign selected by the caller's array implementation.
pub fn refine<E>(
    mut baseline: Vec<f64>,
    mut marks: Vec<Mark>,
    sort_mixed_zeros: impl Fn(Vec<f64>) -> Result<Vec<f64>, E>,
) -> Result<(Vec<f64>, Option<Refinement>), RefinementError<E>> {
    if baseline.len() < 2 {
        return Err(RefinementError::BaselineTooShort);
    }
    if baseline.iter().any(|value| !value.is_finite())
        || baseline.windows(2).any(|pair| pair[1] <= pair[0])
    {
        return Err(RefinementError::InvalidBaseline);
    }
    if marks.is_empty() {
        return Ok((baseline, None));
    }
    if marks.iter().any(|mark| !mark.resolved()) {
        return Err(RefinementError::InvalidMarks);
    }
    let lo = baseline[0];
    let hi = baseline[baseline.len() - 1];
    let joined = join_overlapping_pairs(&mut marks, lo, hi);
    let mut parts = MarkNodes::split(&marks, lo, hi, &sort_mixed_zeros)?;
    if parts.anchors.is_empty() && parts.samples.is_empty() {
        return Ok((baseline, None));
    }
    parts.merge_samples();

    let original_size = baseline.len();
    baseline.retain(|&node| {
        node == lo
            || node == hi
            || !(stands_in_for(node, &parts.anchors) || strictly_inside(node, &parts.pairs))
    });
    let displaced = original_size - baseline.len();
    baseline.extend(parts.anchors.iter().map(|node| node.0));
    let baseline = sort_unique(baseline, &sort_mixed_zeros)?;

    let split = marks
        .into_iter()
        .filter(|mark| {
            mark.interior_span(lo, hi).is_some_and(|(below, above)| {
                let next = baseline.partition_point(|&value| value <= below);
                baseline.get(next).is_some_and(|&value| value < above)
            })
        })
        .map(|mark| mark.label)
        .collect();
    let summary = Refinement {
        displaced,
        mark_nodes: parts.anchors.len(),
        joined,
        split,
    };
    Ok((baseline, Some(summary)))
}
