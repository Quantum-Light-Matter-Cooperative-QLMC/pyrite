//! Fused continuum reduction from Ferrite 061da137324ce077e2d108e1075ac501777c3e58
//! (`crates/pyrite-spectrum/src/brem_cpu_fused.rs`, `crates/pyrite-py/src/spectrum_brem.rs`).
//! The current PyRITE caller stages both the eV cutoff and dielectric scale.
//! Experimental job ownership follows the archived band-row decomposition
//! (56dc57a7607bb6fc78db136081ed79a12fab8113).
//! Validation: bremslib-angular-model, segment-escape-average, dielectric-suppression

use std::thread;

use numpy::{
    PyArrayDescrMethods, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray1, PyUntypedArrayMethods, ndarray::Dimension,
};
use pyo3::{exceptions::PyValueError, prelude::*};

use crate::arrays::contiguous;

const MB_CM2: f64 = 1e-27;
const FOUR_PI: f64 = 4.0 * std::f64::consts::PI;
const PHOTON_TILE: usize = 64;
const NARROW_PHOTON_TILE: usize = 6;

type StagedRows<'py> = (
    PyReadonlyArray1<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray3<'py, f64>,
    PyReadonlyArray3<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray2<'py, f64>,
    PyReadonlyArray1<'py, f64>,
);
type StagedTable<'py> = (PyReadonlyArray2<'py, f64>, PyReadonlyArray1<'py, f64>, f64);

fn borrow<'a, D: Dimension>(
    name: &str,
    array: &'a PyReadonlyArray<'_, f64, D>,
) -> PyResult<&'a [f64]> {
    if !array.is_aligned() || array.dtype().is_native_byteorder() == Some(false) {
        return Err(PyValueError::new_err(format!(
            "{name} must be aligned and native-endian"
        )));
    }
    contiguous(name, array)
}

struct Inputs<'a> {
    cutoff: &'a [f64],
    fraction: &'a [f64],
    top_lo: &'a [f64],
    top_hi: &'a [f64],
    lower: &'a [f64],
    upper: &'a [f64],
    start: &'a [f64],
    end: &'a [f64],
    scale: &'a [f64],
    nominal: &'a [f64],
    z: &'a [f64],
    weight: &'a [f64],
    energy: &'a [f64],
    mu: &'a [f64],
    layers: usize,
    nodes: usize,
    dielectric: bool,
}

impl Inputs<'_> {
    fn estimated_supported_cells(&self, ordered: bool, positive: usize) -> usize {
        if !ordered {
            return self.cutoff.len().saturating_mul(self.energy.len());
        }
        let photons = &self.energy[positive..];
        let step = self.cutoff.len().div_ceil(16).max(1);
        let sampled: usize = self
            .cutoff
            .iter()
            .step_by(step)
            .map(|&cutoff| photons.partition_point(|&k| k <= cutoff))
            .sum();
        sampled.saturating_mul(step)
    }

    fn nominal(&self, element: usize) -> &[f64] {
        &self.nominal[element * self.nodes..(element + 1) * self.nodes]
    }

    fn cell_row(&self, element: usize, row: usize) -> CellRow<'_> {
        let index = element * self.cutoff.len() + row;
        let base = index * self.nodes;
        CellRow {
            nominal: self.nominal(element),
            lo: &self.lower[base..base + self.nodes],
            hi: &self.upper[base..base + self.nodes],
            top_lo: self.top_lo[index],
            top_hi: self.top_hi[index],
            blend: self.fraction[index],
            z: self.z[element],
            weight: self.weight[index],
            cutoff: self.cutoff[row],
        }
    }

    fn factor(&self, row: usize, bin: usize) -> (f64, f64) {
        let offset = row * self.layers;
        let mut tau0 = self.start[offset] * self.mu[bin];
        let mut tau1 = self.end[offset] * self.mu[bin];
        for layer in 1..self.layers {
            let mu = self.mu[layer * self.energy.len() + bin];
            tau0 += self.start[offset + layer] * mu;
            tau1 += self.end[offset + layer] * mu;
        }
        let k = self.energy[bin];
        let suppression = if self.dielectric {
            let ratio = k / k.hypot(self.scale[row]);
            ratio * ratio
        } else {
            1.0
        };
        (suppression, transmission(tau0, tau1))
    }

    fn add_spectrum<const GRAIN: usize>(
        &self,
        out: &mut [f64],
        ordered: bool,
        positive: usize,
        schedule: Schedule,
    ) {
        for_output_chunks(&mut out[positive..], GRAIN, schedule, |offset, bins| {
            for (tile, bins) in bins.chunks_mut(GRAIN).enumerate() {
                self.add_spectrum_tile(bins, positive + offset + tile * GRAIN, ordered);
            }
        });
    }

    fn add_spectrum_tile(&self, bins: &mut [f64], first: usize, ordered: bool) {
        let photons = &self.energy[first..first + bins.len()];
        let mut factors = [(0.0, 0.0); PHOTON_TILE];
        for (row, &cutoff) in self.cutoff.iter().enumerate() {
            let end = if ordered {
                photons.partition_point(|&k| k <= cutoff)
            } else {
                photons.len()
            };
            let active = &photons[..end];
            for (i, &k) in active.iter().enumerate() {
                if ordered || (0.0 < k && k <= cutoff) {
                    factors[i] = self.factor(row, first + i);
                }
            }
            for element in 0..self.z.len() {
                let cells = self.cell_row(element, row);
                let partial = &mut bins[..end];
                let factors = &factors[..end];
                if ordered {
                    cells.add_ordered(active, factors, partial);
                } else {
                    cells.add_unordered(active, factors, partial);
                }
            }
        }
    }

    fn add_band(
        &self,
        out: &mut [f64],
        q: &[f64],
        ordered: bool,
        positive: usize,
        schedule: Schedule,
    ) {
        for_output_chunks(out, 1, schedule, |first, rows| {
            self.add_band_rows(rows, first, q, ordered, positive);
        });
    }

    fn add_band_rows(
        &self,
        out: &mut [f64],
        first: usize,
        q: &[f64],
        ordered: bool,
        positive: usize,
    ) {
        let mut acc = vec![0.0; self.z.len()];
        let mut hints = vec![0; self.z.len()];
        let mut cells = Vec::with_capacity(self.z.len());
        for (local, total) in out.iter_mut().enumerate() {
            let row = first + local;
            let cutoff = self.cutoff[row];
            acc.fill(0.0);
            hints.fill(0);
            cells.clear();
            cells.extend((0..self.z.len()).map(|element| self.cell_row(element, row)));
            let stop = if ordered {
                self.energy.partition_point(|&k| k <= cutoff)
            } else {
                self.energy.len()
            };
            for (bin, &band_weight) in q.iter().enumerate().take(stop).skip(positive) {
                let k = self.energy[bin];
                if !(0.0 < k && k <= cutoff) {
                    continue;
                }
                let reduced = k / cutoff;
                let (suppression, transmission) = self.factor(row, bin);
                for (cell, (a, lower)) in cells.iter().zip(acc.iter_mut().zip(&mut hints)) {
                    *lower = bracket(cell.nominal, reduced, ordered.then_some(*lower));
                    let dsig = cell.cross_section(k, reduced, *lower);
                    *a += (dsig * suppression) * transmission * band_weight;
                }
            }
            for (cell, &a) in cells.iter().zip(&acc) {
                *total += cell.weight * a;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Schedule {
    threads: usize,
    pooled: bool,
}

// Each job owns complete serial tiles (or complete band rows). Both
// schedulers use the same output chunks. The caller waits for the pool
// or takes one of the scoped jobs, so the width caps active scoring lanes.
fn for_output_chunks(
    out: &mut [f64],
    grain: usize,
    schedule: Schedule,
    add: impl Fn(usize, &mut [f64]) + Sync + Send,
) {
    let units = out.len().div_ceil(grain);
    if schedule.threads <= 1 || units <= 1 {
        add(0, out);
        return;
    }
    let width = schedule
        .threads
        .min(thread::available_parallelism().map_or(1, usize::from));
    if width == 1 {
        add(0, out);
        return;
    }
    let chunk_size = units.div_ceil(width) * grain;
    if schedule.pooled {
        ferrite_parallel::for_each_chunks_mut(width, out, chunk_size, |i, chunk| {
            add(i * chunk_size, chunk);
        });
        return;
    }
    let mut chunks = out.chunks_mut(chunk_size);
    let first = chunks.next().expect("nonempty output");
    thread::scope(|scope| {
        for (i, chunk) in chunks.enumerate() {
            let add = &add;
            scope.spawn(move || add((i + 1) * chunk_size, chunk));
        }
        add(0, first);
    });
}

struct CellRow<'a> {
    nominal: &'a [f64],
    lo: &'a [f64],
    hi: &'a [f64],
    top_lo: f64,
    top_hi: f64,
    blend: f64,
    z: f64,
    weight: f64,
    cutoff: f64,
}

impl CellRow<'_> {
    fn cross_section(&self, k: f64, reduced: f64, lower: usize) -> f64 {
        let lo = scaled_along(reduced, lower, self.top_lo, self.lo, self.nominal);
        let hi = scaled_along(reduced, lower, self.top_hi, self.hi, self.nominal);
        let scaled = lo + self.blend * (hi - lo);
        cell_cross_section(scaled, self.z, k)
    }

    fn add_unordered(&self, photons: &[f64], factors: &[(f64, f64)], out: &mut [f64]) {
        for ((&k, &(suppression, transmission)), slot) in photons.iter().zip(factors).zip(out) {
            if 0.0 < k && k <= self.cutoff {
                let reduced = k / self.cutoff;
                let lower = bracket(self.nominal, reduced, None);
                let dsig = self.cross_section(k, reduced, lower);
                *slot += self.weight * ((dsig * suppression) * transmission);
            }
        }
    }

    fn add_ordered(&self, photons: &[f64], factors: &[(f64, f64)], out: &mut [f64]) {
        let mut start = 0;
        while start < photons.len() {
            let lower = bracket(self.nominal, photons[start] / self.cutoff, None);
            let (stop, x_lo, x_hi) = if lower + 2 == self.nominal.len() {
                (photons.len(), self.top_lo, self.top_hi)
            } else {
                let next_node = self.nominal[lower + 1];
                let n = photons[start + 1..].partition_point(|&k| k / self.cutoff < next_node);
                (start + 1 + n, next_node, next_node)
            };
            let x0 = self.nominal[lower];
            let width_lo = x_lo - x0;
            let width_hi = x_hi - x0;
            let lo = self.lo[lower];
            let hi = self.hi[lower];
            let lo_delta = self.lo[lower + 1] - lo;
            let hi_delta = self.hi[lower + 1] - hi;
            for ((&k, &(suppression, transmission)), slot) in photons[start..stop]
                .iter()
                .zip(&factors[start..stop])
                .zip(&mut out[start..stop])
            {
                let dx = k / self.cutoff - x0;
                let a = lo + (dx / width_lo).clamp(0.0, 1.0) * lo_delta;
                let b = hi + (dx / width_hi).clamp(0.0, 1.0) * hi_delta;
                let scaled = a + self.blend * (b - a);
                let dsig = cell_cross_section(scaled, self.z, k);
                *slot += self.weight * ((dsig * suppression) * transmission);
            }
            start = stop;
        }
    }
}

fn cell_cross_section(scaled: f64, z: f64, k: f64) -> f64 {
    FOUR_PI * (scaled * MB_CM2 * z * z / k.max(1e-30))
}

fn bracket(nominal: &[f64], reduced: f64, hint: Option<usize>) -> usize {
    if let Some(mut lower) = hint {
        while lower < nominal.len() - 2 && nominal[lower + 1] <= reduced {
            lower += 1;
        }
        return lower;
    }
    nominal[1..nominal.len() - 1].partition_point(|&k| k <= reduced)
}

fn scaled_along(reduced: f64, lower: usize, top: f64, values: &[f64], nominal: &[f64]) -> f64 {
    let x0 = nominal[lower];
    let x1 = if lower == nominal.len() - 2 {
        top
    } else {
        nominal[lower + 1]
    };
    let fraction = ((reduced - x0) / (x1 - x0)).clamp(0.0, 1.0);
    let v0 = values[lower];
    v0 + fraction * (values[lower + 1] - v0)
}

fn transmission(start: f64, end: f64) -> f64 {
    let lo_tau = if end < start { end } else { start };
    let d = (end - start).abs();
    let ratio = if d > 1e-4 {
        -(-d).exp_m1() / d
    } else {
        1.0 - 0.5 * d + d * d / 6.0
    };
    (-lo_tau).exp() * ratio
}

#[pyfunction]
#[pyo3(signature = (rows, weight, energy, layer_mu, table, out, band_weights=None, *, threads=1, _narrow_grain=None, _pooled=false, _inline_cells_per_lane=0))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn brem_accumulate(
    rows: StagedRows<'_>,
    weight: PyReadonlyArray2<'_, f64>,
    energy: PyReadonlyArray1<'_, f64>,
    layer_mu: PyReadonlyArray2<'_, f64>,
    table: StagedTable<'_>,
    mut out: PyReadwriteArray1<'_, f64>,
    band_weights: Option<PyReadonlyArray1<'_, f64>>,
    threads: usize,
    _narrow_grain: Option<usize>,
    _pooled: bool,
    _inline_cells_per_lane: usize,
) -> PyResult<()> {
    if threads == 0 {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    let (cutoff, fraction, top_lo, top_hi, lower, upper, start, end, scale) = rows;
    let (nominal, z, plasma) = table;
    let n_rows = cutoff.len();
    let n_el = z.len();
    let n_bins = energy.len();
    if !matches!(_narrow_grain, None | Some(1 | NARROW_PHOTON_TILE)) {
        return Err(PyValueError::new_err("_narrow_grain must be 1 or 6"));
    }
    let grain = if n_bins <= PHOTON_TILE {
        _narrow_grain.unwrap_or(PHOTON_TILE)
    } else {
        PHOTON_TILE
    };
    let layers = layer_mu.shape()[0];
    let nodes = nominal.shape()[1];
    let expected_out = if band_weights.is_some() {
        n_rows
    } else {
        n_bins
    };
    let row_shape = [n_el, n_rows];
    if nodes < 2
        || layers == 0
        || nominal.shape() != [n_el, nodes]
        || lower.shape() != [n_el, n_rows, nodes]
        || upper.shape() != lower.shape()
        || [&fraction, &top_lo, &top_hi, &weight]
            .iter()
            .any(|a| a.shape() != row_shape)
        || start.shape() != [n_rows, layers]
        || end.shape() != start.shape()
        || layer_mu.shape() != [layers, n_bins]
        || scale.len() != n_rows
        || out.len() != expected_out
        || band_weights.as_ref().is_some_and(|q| q.len() != n_bins)
    {
        return Err(PyValueError::new_err(
            "incompatible fused BremsLib array shapes",
        ));
    }
    let inputs = Inputs {
        cutoff: borrow("cutoff", &cutoff)?,
        fraction: borrow("fraction", &fraction)?,
        top_lo: borrow("top_lo", &top_lo)?,
        top_hi: borrow("top_hi", &top_hi)?,
        lower: borrow("lower", &lower)?,
        upper: borrow("upper", &upper)?,
        start: borrow("start", &start)?,
        end: borrow("end", &end)?,
        scale: borrow("scale", &scale)?,
        nominal: borrow("nominal", &nominal)?,
        z: borrow("z", &z)?,
        weight: borrow("weight", &weight)?,
        energy: borrow("energy", &energy)?,
        mu: borrow("layer_mu", &layer_mu)?,
        layers,
        nodes,
        dielectric: plasma > 0.0,
    };
    if !out.is_aligned()
        || !out.is_c_contiguous()
        || out.dtype().is_native_byteorder() == Some(false)
    {
        return Err(PyValueError::new_err(
            "out must be aligned, native-endian and C-contiguous",
        ));
    }
    let out = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
    let ordered = inputs.energy.is_sorted();
    let positive = if ordered {
        inputs.energy.partition_point(|&k| k <= 0.0)
    } else {
        0
    };
    let mut schedule = Schedule {
        threads,
        pooled: _pooled,
    };
    if _pooled && _inline_cells_per_lane > 0 && threads > 1 {
        let units = if band_weights.is_some() {
            n_rows
        } else {
            (n_bins - positive).div_ceil(grain)
        };
        let lanes = threads.min(units);
        if lanes > 1
            && inputs.estimated_supported_cells(ordered, positive)
                < _inline_cells_per_lane.saturating_mul(lanes)
        {
            schedule.threads = 1;
        }
    }
    if let Some(q) = band_weights {
        inputs.add_band(
            out,
            borrow("band_weights", &q)?,
            ordered,
            positive,
            schedule,
        );
    } else {
        match grain {
            1 => inputs.add_spectrum::<1>(out, ordered, positive, schedule),
            NARROW_PHOTON_TILE => {
                inputs.add_spectrum::<NARROW_PHOTON_TILE>(out, ordered, positive, schedule);
            }
            _ => inputs.add_spectrum::<PHOTON_TILE>(out, ordered, positive, schedule),
        }
    }
    Ok(())
}

/// Measure the same output partition and dispatch without running the scorer.
#[pyfunction]
pub(crate) fn _brem_dispatch_probe(units: usize, threads: usize, pooled: bool) {
    let mut output = vec![0.0; units];
    for_output_chunks(
        &mut output,
        1,
        Schedule { threads, pooled },
        |offset, chunk| {
            std::hint::black_box((offset, chunk));
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_uses_right_bracket_and_held_top() {
        let nominal = [0.1, 0.5, 0.8, 1.0];
        assert_eq!(bracket(&nominal, 0.5, None), 1);
        assert_eq!(bracket(&nominal, 0.8, Some(1)), 2);
        assert_eq!(
            scaled_along(0.95, 2, 0.9, &[1.0, 2.0, 3.0, 4.0], &nominal),
            4.0
        );
    }

    #[test]
    fn transmission_stays_exact_in_vacuum_and_symmetric() {
        assert_eq!(transmission(0.0, 0.0), 1.0);
        assert_eq!(transmission(4.0, 0.2), transmission(0.2, 4.0));
    }
}
