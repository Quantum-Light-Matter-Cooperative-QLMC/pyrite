//! Source: Ferrite 56dc57a7607bb6fc78db136081ed79a12fab8113.
//! Radiative moments and hard-photon sampling (`montecarlo/transport/_jit_radiative.py`).
//!
//! The BremsLib soft/hard partition of the scaled SDCS: exact linear-cell
//! quadrature over the union of both incident-row breakpoints and the cutoff,
//! optionally with dielectric suppression, plus the inverse-CDF hard-photon
//! sampler. Every expression keeps the Python operation order; `np.log1p`,
//! `np.arctan` and `np.log` lower to the same platform libm calls as
//! `f64::ln_1p`, `f64::atan` and `f64::ln`.

use std::cmp::Ordering;

use crate::dielectric_radiative::{dielectric_cell_moments, dielectric_scale_ev};

/// `_MB_CM2`: millibarn to cm^2.
pub const MB_CM2: f64 = 1.0e-27;

/// The `ValueError`s the Numba radiative kernels raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RadiativeError {
    /// `sample_hard_photon_energy_scalar` / `_sample_hard_photon`: the
    /// partition has no hard photons.
    NoHardPhotons,
    /// `table_moments`: fewer than two nodes in the layer's moment table.
    ShortMomentTable,
    /// `table_moments`: the query is outside the prepared energy coverage.
    MomentQueryOutsideCoverage,
    /// `interpolate_moments`: the query is outside the prepared coverage.
    MomentEnergyOutsideCoverage,
    /// The packed layer tables do not match their shapes, or the layer's
    /// element count exceeds the table width (Python indexes out of range).
    MalformedPackedTables,
    /// `table_moments`: the packed moment buffer is too short for its header,
    /// bracket or values (Python indexes out of range).
    MalformedMomentBuffer,
    /// A sliced incident-energy grid has fewer than two rows (Python indexes
    /// out of range in `_incident_row`).
    ShortIncidentGrid,
    /// `element_rates` is shorter than the layer's element count (Python
    /// indexes out of range).
    ShortElementRates,
}

impl RadiativeError {
    /// The exact `ValueError` message of the Numba twin.
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::NoHardPhotons => "partition has no hard photons",
            Self::ShortMomentTable => "radiative moment table has fewer than two nodes",
            Self::MomentQueryOutsideCoverage => {
                "radiative moment query outside prepared energy coverage"
            }
            Self::MomentEnergyOutsideCoverage => {
                "radiative moment energy outside prepared coverage"
            }
            Self::MalformedPackedTables => "malformed packed radiative layer tables",
            Self::MalformedMomentBuffer => "malformed packed radiative moment buffer",
            Self::ShortIncidentGrid => "radiative incident grid has fewer than two rows",
            Self::ShortElementRates => "element_rates is shorter than the layer element count",
        }
    }
}

impl core::fmt::Display for RadiativeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for RadiativeError {}

/// Python's `max(a, b)`: `b` only when strictly greater (NaN stays in `a`).
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// Python's `min(a, b)`: `b` only when strictly smaller (NaN stays in `a`).
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a { b } else { a }
}

/// Row counts of the packed radiative layer tables (`pack_radiative_layer_tables`).
#[derive(Clone, Copy, Debug)]
pub struct PackedShapes {
    /// Elements per layer: the second axis of the 2-D tables.
    pub max_elements: usize,
    /// Padded incident-energy rows per element: the third axis of `incident_kev` and `top`.
    pub max_incident: usize,
    /// Reduced-photon-energy nodes per element: the last axis of `scaled_sdcs`.
    pub n_reduced: usize,
}

/// The length of Python's `row[:count]` on a row of `width` entries: a
/// negative count slices from the end (`[:-1]` drops the last row), and an
/// oversized count clamps to the whole row.
#[must_use]
pub fn slice_len(count: i32, width: usize) -> usize {
    if count >= 0 {
        (count as usize).min(width)
    } else {
        width.saturating_sub(count.unsigned_abs() as usize)
    }
}

/// Validate the whole packed layout before any indexing: the flat buffers
/// must match `shapes`, the layer must exist, its element count must fit the
/// table width (a negative count is an empty `range()` in Python), the
/// reduced-grid width must leave a usable nominal row, and `element_rates`
/// must hold the layer's slots. Python raises `IndexError` where these
/// disagree; the kernels return [`RadiativeError`] instead of panicking.
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_packed(
    n_elements: &[i32],
    n_incident: &[i32],
    atomic_number: &[i32],
    density_cm3: Option<&[f64]>,
    incident_kev: &[f64],
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
    shapes: PackedShapes,
    layer: usize,
    element_rates_len: usize,
) -> Result<usize, RadiativeError> {
    let n_layers = n_elements.len();
    let per_element = n_layers * shapes.max_elements;
    let per_row = per_element * shapes.max_incident;
    let per_sdcs = per_row * shapes.n_reduced;
    if layer >= n_layers
        || n_incident.len() != per_element
        || atomic_number.len() != per_element
        || density_cm3.is_some_and(|density| density.len() != per_element)
        || incident_kev.len() != per_row
        || top.len() != per_row
        || nominal.len() != per_element * shapes.n_reduced
        || scaled_sdcs.len() != per_sdcs
        || shapes.n_reduced < 2
    {
        return Err(RadiativeError::MalformedPackedTables);
    }
    let count = n_elements[layer];
    if count > shapes.max_elements as i32 {
        return Err(RadiativeError::MalformedPackedTables);
    }
    let count = count.max(0) as usize;
    if element_rates_len < count {
        return Err(RadiativeError::ShortElementRates);
    }
    Ok(count)
}

/// The per-element slices of the packed tables at `base`, using Python's
/// `[:count]` slice semantics for the incident counts, validated so the
/// scalar kernels never index out of range.
pub(crate) struct ElementSlices<'a> {
    /// The element's incident-energy grid.
    pub incident: &'a [f64],
    /// The element's nominal reduced-energy row.
    pub nominal: &'a [f64],
    /// The element's per-row upper reduced energies.
    pub top: &'a [f64],
    /// The element's flattened scaled SDCS rows.
    pub sdcs: &'a [f64],
}

/// Slice element `base` of the packed tables, or `ShortIncidentGrid` when the
/// sliced incident grid has fewer than two rows (Python indexes out of range
/// in `_incident_row`).
pub(crate) fn element_slices<'a>(
    incident_kev: &'a [f64],
    nominal: &'a [f64],
    top: &'a [f64],
    scaled_sdcs: &'a [f64],
    shapes: PackedShapes,
    base: usize,
    n_incident: i32,
) -> Result<ElementSlices<'a>, RadiativeError> {
    let eff = slice_len(n_incident, shapes.max_incident);
    if eff < 2 {
        return Err(RadiativeError::ShortIncidentGrid);
    }
    let row = base * shapes.max_incident;
    let sdcs_row = base * shapes.max_incident * shapes.n_reduced;
    let nominal_row = base * shapes.n_reduced;
    Ok(ElementSlices {
        incident: &incident_kev[row..row + eff],
        nominal: &nominal[nominal_row..nominal_row + shapes.n_reduced],
        top: &top[row..row + eff],
        sdcs: &scaled_sdcs[sdcs_row..sdcs_row + eff * shapes.n_reduced],
    })
}

/// Lower incident row and log-energy fraction of `energy_ev` (`_incident_row`).
///
/// `incident_kev` is the ascending incident-energy grid in keV; the search is
/// over `ln(energy_ev * 1e-3)`. Returns `(row, fraction)` with `row` in
/// `[0, incident_kev.len() - 2]`.
#[must_use]
pub fn incident_row(incident_kev: &[f64], energy_ev: f64) -> (i64, f64) {
    let log_energy = (energy_ev * 1e-3).ln();
    if log_energy <= incident_kev[0].ln() {
        return (0, 0.0);
    }
    let last = incident_kev.len() - 1;
    if log_energy >= incident_kev[last].ln() {
        return (last as i64 - 1, 1.0);
    }
    let mut lower_idx = 0_i64;
    let mut upper_idx = last as i64;
    while upper_idx - lower_idx > 1 {
        let mid_idx = (lower_idx + upper_idx).div_euclid(2);
        if incident_kev[mid_idx as usize].ln() <= log_energy {
            lower_idx = mid_idx;
        } else {
            upper_idx = mid_idx;
        }
    }
    let lower = lower_idx as usize;
    let fraction = (log_energy - incident_kev[lower].ln())
        / (incident_kev[lower + 1].ln() - incident_kev[lower].ln());
    (lower_idx, fraction)
}

/// Bilinear scaled SDCS at reduced photon energy `reduced` (`_scaled_sdcs_at`).
///
/// `scaled_sdcs` is the row-major `(n_rows, nominal.len())` table, `top` the
/// per-row upper reduced energy; rows `row` and `row + 1` are interpolated in
/// reduced energy, then the two rows are blended with `fraction`.
#[must_use]
pub fn scaled_sdcs_at(
    reduced: f64,
    row: i64,
    fraction: f64,
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
) -> f64 {
    let n = nominal.len();
    let row = row as usize;
    let mut values = [0.0_f64; 2];
    for (side, value) in values.iter_mut().enumerate() {
        let r = row + side;
        let row_sdcs = &scaled_sdcs[r * n..(r + 1) * n];
        if reduced >= top[r] {
            *value = row_sdcs[n - 1];
            continue;
        }
        let mut lower = 0_usize;
        while lower + 1 < n - 1 && reduced >= nominal[lower + 1] {
            lower += 1;
        }
        let x0 = nominal[lower];
        let x1 = if lower == n - 2 {
            top[r]
        } else {
            nominal[lower + 1]
        };
        let weight = (reduced - x0) / (x1 - x0);
        *value = row_sdcs[lower] + weight * (row_sdcs[lower + 1] - row_sdcs[lower]);
    }
    values[0] + fraction * (values[1] - values[0])
}

/// Numba's float64 sort comparator (`numba/np/numpy_support.py`): NaN sorts
/// last whatever its sign bit, and `-0.0`/`0.0` compare equal. Rust's
/// `total_cmp` would put a negative-sign NaN first, so every sort of a
/// caller-supplied float array uses this instead.
pub(crate) fn numba_float_cmp(a: &f64, b: &f64) -> Ordering {
    let a_nan = a.is_nan();
    let b_nan = b.is_nan();
    if a_nan {
        return if b_nan {
            Ordering::Equal
        } else {
            Ordering::Greater
        };
    }
    if b_nan {
        return Ordering::Less;
    }
    if a < b {
        Ordering::Less
    } else if b < a {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Sorted unique photon-energy nodes in eV (`_photon_nodes`).
///
/// The union of `nominal`, both `top[row]` and `top[row + 1]`, `cutoff_ev /
/// energy_ev` and `1.0`, scaled by `energy_ev`; a node equal to the reduced
/// cutoff is restored to exactly `cutoff_ev`.
#[must_use]
pub fn photon_nodes(
    energy_ev: f64,
    cutoff_ev: f64,
    row: i64,
    nominal: &[f64],
    top: &[f64],
) -> Vec<f64> {
    let n = nominal.len();
    let row = row as usize;
    let mut nodes = Vec::with_capacity(n + 3);
    nodes.extend_from_slice(&nominal[..n - 1]);
    nodes.push(top[row]);
    nodes.push(top[row + 1]);
    let cutoff_reduced = cutoff_ev / energy_ev;
    nodes.push(cutoff_reduced);
    nodes.push(1.0);
    nodes.sort_by(numba_float_cmp);
    let mut unique = 1_usize;
    for node_index in 1..nodes.len() {
        if nodes[node_index] > nodes[unique - 1] {
            nodes[unique] = nodes[node_index];
            unique += 1;
        }
    }
    nodes.truncate(unique);
    let mut photon: Vec<f64> = nodes.iter().map(|&node| node * energy_ev).collect();
    for node_index in 0..unique {
        if nodes[node_index] == cutoff_reduced {
            photon[node_index] = cutoff_ev;
        }
    }
    photon
}

/// Exact `(zeroth, first)` moments of a linear chi cell, vacuum limit (`_linear_cell`).
#[must_use]
pub fn linear_cell(left: f64, right: f64, chi_left: f64, chi_right: f64) -> (f64, f64) {
    if right <= left {
        return (0.0, 0.0);
    }
    let slope = (chi_right - chi_left) / (right - left);
    let intercept = chi_left - slope * left;
    let rate = intercept * (right / left).ln() + slope * (right - left);
    let first = 0.5 * (chi_left + chi_right) * (right - left);
    (rate, first)
}

/// `(soft first, hard zeroth, hard first)` cross sections per atom
/// (`radiative_moments_scalar`).
///
/// `scaled_sdcs` is the row-major `(incident_kev.len(), nominal.len())` table.
/// All first moments have units eV cm^2; the zeroth has units cm^2.
/// `plasma_energy_ev == 0.0` keeps the unsuppressed partition.
///
/// Validation: bremslib-radiative-partition, dielectric-suppression
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn radiative_moments_scalar(
    incident_kev: &[f64],
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
    atomic_number: f64,
    energy_ev: f64,
    cutoff_ev: f64,
    plasma_energy_ev: f64,
) -> (f64, f64, f64) {
    let (row, fraction) = incident_row(incident_kev, energy_ev);
    let nodes = photon_nodes(energy_ev, cutoff_ev, row, nominal, top);
    let scale = MB_CM2 * atomic_number * atomic_number;
    let suppression_scale = dielectric_scale_ev(energy_ev, plasma_energy_ev);
    let mut soft = 0.0;
    let mut hard_rate = 0.0;
    let mut hard_first = 0.0;
    let mut chi_left = scaled_sdcs_at(
        nodes[0] / energy_ev,
        row,
        fraction,
        nominal,
        top,
        scaled_sdcs,
    );
    for interval_index in 0..nodes.len() - 1 {
        let left = nodes[interval_index];
        let right = nodes[interval_index + 1];
        let chi_right = scaled_sdcs_at(right / energy_ev, row, fraction, nominal, top, scaled_sdcs);
        if suppression_scale == 0.0 && left == 0.0 {
            soft += scale * 0.5 * (chi_left + chi_right) * right;
        } else {
            let (rate, first) = if suppression_scale == 0.0 {
                linear_cell(left, right, chi_left, chi_right)
            } else {
                dielectric_cell_moments(left, right, chi_left, chi_right, suppression_scale)
            };
            if right <= cutoff_ev {
                soft += scale * first;
            } else {
                hard_rate += scale * rate;
                hard_first += scale * first;
            }
        }
        chi_left = chi_right;
    }
    (soft, hard_rate, hard_first)
}

/// Inverse CDF of the (optionally suppressed) hard zeroth moment
/// (`sample_hard_photon_energy_scalar`).
///
/// Returns the sampled photon energy in eV, or
/// [`RadiativeError::NoHardPhotons`] when the partition has no hard photons.
///
/// Validation: bremslib-radiative-partition, dielectric-suppression
#[allow(clippy::too_many_arguments)]
pub fn sample_hard_photon_energy_scalar(
    incident_kev: &[f64],
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
    atomic_number: f64,
    energy_ev: f64,
    cutoff_ev: f64,
    uniform: f64,
    plasma_energy_ev: f64,
) -> Result<f64, RadiativeError> {
    let (_, hard_rate, _) = radiative_moments_scalar(
        incident_kev,
        nominal,
        top,
        scaled_sdcs,
        atomic_number,
        energy_ev,
        cutoff_ev,
        plasma_energy_ev,
    );
    if hard_rate <= 0.0 {
        return Err(RadiativeError::NoHardPhotons);
    }
    let (row, fraction) = incident_row(incident_kev, energy_ev);
    let nodes = photon_nodes(energy_ev, cutoff_ev, row, nominal, top);
    let scale = MB_CM2 * atomic_number * atomic_number;
    let suppression_scale = dielectric_scale_ev(energy_ev, plasma_energy_ev);
    let target = uniform * hard_rate;
    let mut cumulative = 0.0;
    let mut chi_left = scaled_sdcs_at(
        nodes[0] / energy_ev,
        row,
        fraction,
        nominal,
        top,
        scaled_sdcs,
    );
    for interval_index in 0..nodes.len() - 1 {
        let left = nodes[interval_index];
        let right = nodes[interval_index + 1];
        let chi_right = scaled_sdcs_at(right / energy_ev, row, fraction, nominal, top, scaled_sdcs);
        if right > cutoff_ev {
            let mass = if suppression_scale == 0.0 {
                linear_cell(left, right, chi_left, chi_right).0
            } else {
                dielectric_cell_moments(left, right, chi_left, chi_right, suppression_scale).0
            };
            let cell_mass = scale * mass;
            if cumulative + cell_mass >= target || interval_index == nodes.len() - 2 {
                let local = target - cumulative;
                let (mut low, mut high) = (left, right);
                for _ in 0..52 {
                    let midpoint_ev = 0.5 * (low + high);
                    let chi_mid =
                        chi_left + (chi_right - chi_left) * (midpoint_ev - left) / (right - left);
                    let partial = if suppression_scale == 0.0 {
                        linear_cell(left, midpoint_ev, chi_left, chi_mid).0
                    } else {
                        dielectric_cell_moments(
                            left,
                            midpoint_ev,
                            chi_left,
                            chi_mid,
                            suppression_scale,
                        )
                        .0
                    };
                    if scale * partial < local {
                        low = midpoint_ev;
                    } else {
                        high = midpoint_ev;
                    }
                }
                return Ok(0.5 * (low + high));
            }
            cumulative += cell_mass;
        }
        chi_left = chi_right;
    }
    Ok(energy_ev)
}

/// `(soft eV/Angstrom, hard 1/Angstrom)` of one layer and the per-element hard
/// rates (`radiative_layer_moments_scalar`).
///
/// The packed tables are the full `(n_layers, ...)` arrays of
/// `pack_radiative_layer_tables`; only `layer` is read. `element_rates` must
/// hold at least `n_elements[layer]` slots and is overwritten. `plasma_ev` is
/// `plasma_energy_ev_by_layer[layer]`, or `0.0` when Numba's argument is None.
///
/// Validation: bremslib-radiative-partition
#[allow(clippy::too_many_arguments)]
pub fn layer_moments_scalar(
    n_elements: &[i32],
    n_incident: &[i32],
    atomic_number: &[i32],
    density_cm3: &[f64],
    incident_kev: &[f64],
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
    shapes: PackedShapes,
    layer: usize,
    energy_ev: f64,
    cutoff_ev: f64,
    element_rates: &mut [f64],
    plasma_ev: f64,
) -> Result<(f64, f64), RadiativeError> {
    let count = check_packed(
        n_elements,
        n_incident,
        atomic_number,
        Some(density_cm3),
        incident_kev,
        nominal,
        top,
        scaled_sdcs,
        shapes,
        layer,
        element_rates.len(),
    )?;
    let layer_base = layer * shapes.max_elements;
    let mut soft = 0.0;
    let mut hard = 0.0;
    for (element_index, rate_slot) in element_rates.iter_mut().enumerate().take(count) {
        let base = layer_base + element_index;
        let slices = element_slices(
            incident_kev,
            nominal,
            top,
            scaled_sdcs,
            shapes,
            base,
            n_incident[base],
        )?;
        let (soft_moment, rate, _) = radiative_moments_scalar(
            slices.incident,
            slices.nominal,
            slices.top,
            slices.sdcs,
            f64::from(atomic_number[base]),
            energy_ev,
            cutoff_ev,
            plasma_ev,
        );
        let number_per_ang = density_cm3[base] * 1e-8;
        soft += number_per_ang * soft_moment;
        *rate_slot = number_per_ang * rate;
        hard += *rate_slot;
    }
    Ok((soft, hard))
}

/// Photon energy [eV] and emitting `Z` of a hard radiative event
/// (`_sample_hard_photon`).
///
/// `target` lies in the sum of `element_rates`, the layer's rates at
/// `energy_ev`; `u_k` is the uniform for the inverse CDF. `plasma` is the
/// packed buffer whose first `n_layers` entries are the per-layer plasma
/// energies.
///
/// Validation: bremslib-radiative-partition
#[allow(clippy::too_many_arguments)]
pub fn sample_hard_photon(
    target: f64,
    u_k: f64,
    n_elements: &[i32],
    n_incident: &[i32],
    atomic_number: &[i32],
    incident_kev: &[f64],
    nominal: &[f64],
    top: &[f64],
    scaled_sdcs: &[f64],
    shapes: PackedShapes,
    layer: usize,
    energy_ev: f64,
    cutoff_ev: f64,
    element_rates: &[f64],
    plasma: &[f64],
) -> Result<(f64, i32), RadiativeError> {
    let count = check_packed(
        n_elements,
        n_incident,
        atomic_number,
        None,
        incident_kev,
        nominal,
        top,
        scaled_sdcs,
        shapes,
        layer,
        element_rates.len(),
    )?;
    if count == 0 {
        return Err(RadiativeError::MalformedPackedTables);
    }
    if layer >= plasma.len() {
        return Err(RadiativeError::MalformedPackedTables);
    }
    let layer_base = layer * shapes.max_elements;
    let mut element_index = count - 1;
    let mut cumulative = 0.0;
    for (k_el, &rate) in element_rates.iter().enumerate().take(count) {
        cumulative += rate;
        if cumulative > target {
            element_index = k_el;
            break;
        }
    }
    let base = layer_base + element_index;
    let slices = element_slices(
        incident_kev,
        nominal,
        top,
        scaled_sdcs,
        shapes,
        base,
        n_incident[base],
    )?;
    let z = atomic_number[base];
    let photon_ev = sample_hard_photon_energy_scalar(
        slices.incident,
        slices.nominal,
        slices.top,
        slices.sdcs,
        f64::from(z),
        energy_ev,
        cutoff_ev,
        u_k,
        plasma[layer],
    )?;
    Ok((photon_ev, z))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incident_row_hits_every_branch() {
        let grid = [0.01, 0.02, 0.05, 0.1, 0.2];
        assert_eq!(incident_row(&grid, 5.0), (0, 0.0));
        assert_eq!(incident_row(&grid, 200.0), (3, 1.0));
        let (row, fraction) = incident_row(&grid, 35.0);
        assert_eq!(row, 1);
        assert!(fraction > 0.0 && fraction < 1.0);
    }

    #[test]
    fn photon_nodes_are_sorted_unique_and_restore_the_cutoff() {
        let nominal = [0.0, 0.5, 1.0];
        let top = [0.9, 0.95];
        let nodes = photon_nodes(1000.0, 500.0, 0, &nominal, &top);
        assert_eq!(nodes, vec![0.0, 500.0, 900.0, 950.0, 1000.0]);
        // cutoff/energy == a node value: the exact cutoff is restored.
        let nodes = photon_nodes(1000.0, 900.0, 0, &nominal, &top);
        assert!(nodes.contains(&900.0));
    }

    #[test]
    fn numba_float_cmp_sorts_nan_last_whatever_the_sign() {
        // A negative-sign NaN: `total_cmp` would sort it first.
        let neg_nan = f64::from_bits(0xFFF8_0000_0000_0000);
        assert!(neg_nan.is_nan() && neg_nan.is_sign_negative());
        assert_eq!(numba_float_cmp(&neg_nan, &1.0), Ordering::Greater);
        assert_eq!(numba_float_cmp(&1.0, &neg_nan), Ordering::Less);
        assert_eq!(numba_float_cmp(&neg_nan, &f64::NAN), Ordering::Equal);
        let mut nodes = [1.0, neg_nan, 0.5, f64::NAN];
        nodes.sort_by(numba_float_cmp);
        assert_eq!(&nodes[..2], &[0.5, 1.0]);
        assert!(nodes[2].is_nan() && nodes[3].is_nan());
    }

    #[test]
    fn photon_nodes_drops_a_negative_sign_nan_cutoff_like_numba() {
        let nominal = [0.0, 0.5, 1.0];
        let top = [0.9, 0.95];
        let neg_nan = f64::from_bits(0xFFF8_0000_0000_0000);
        let nodes = photon_nodes(10.0, neg_nan, 0, &nominal, &top);
        assert_eq!(nodes, vec![0.0, 5.0, 9.0, 9.5, 10.0]);
    }

    #[test]
    fn slice_len_follows_python_slice_semantics() {
        assert_eq!(slice_len(3, 5), 3);
        assert_eq!(slice_len(9, 5), 5);
        assert_eq!(slice_len(-1, 5), 4); // [:-1] drops the last row
        assert_eq!(slice_len(-5, 5), 0);
        assert_eq!(slice_len(-9, 5), 0);
        assert_eq!(slice_len(0, 5), 0);
    }

    #[test]
    fn python_min_max_keep_nan_in_the_first_argument() {
        assert_eq!(py_max(f64::NAN, 0.0).to_bits(), f64::NAN.to_bits());
        assert_eq!(py_min(f64::NAN, 1.0).to_bits(), f64::NAN.to_bits());
        assert_eq!(py_max(-1.0, 0.0), 0.0);
        assert_eq!(py_min(2.0, 1.0), 1.0);
    }
}
