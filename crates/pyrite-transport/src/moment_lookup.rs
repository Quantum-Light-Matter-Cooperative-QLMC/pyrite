//! Per-layer moment lookup (`montecarlo/transport/_jit_moment_lookup.py`).
//!
//! `transport_layer_moments` routes to the exact quadrature when `plasma` is
//! the per-layer plasma vector and to the prepared moment table otherwise;
//! `table_moments` is the inline log-energy bisection over that packed buffer.

use crate::radiative::{
    PackedShapes, RadiativeError, check_packed, layer_moments_scalar, py_max, py_min,
};

/// Soft stopping [eV/Angstrom] and hard rate [Angstrom^-1] of one layer
/// (`transport_layer_moments`).
///
/// `plasma.len() == n_elements.len()` selects the exact quadrature path with
/// `plasma` as the per-layer plasma energies; any longer buffer is the packed
/// moment table of `pack_transport_moments`, and the lookup becomes
/// [`table_moments`]. `element_rates` must hold at least `n_elements[layer]`
/// slots and is overwritten on the quadrature path.
///
/// Validation: bremslib-radiative-partition
#[allow(clippy::too_many_arguments)]
pub fn transport_layer_moments(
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
    plasma: &[f64],
) -> Result<(f64, f64), RadiativeError> {
    if plasma.len() == n_elements.len() {
        layer_moments_scalar(
            n_elements,
            n_incident,
            atomic_number,
            density_cm3,
            incident_kev,
            nominal,
            top,
            scaled_sdcs,
            shapes,
            layer,
            energy_ev,
            cutoff_ev,
            element_rates,
            plasma[layer],
        )
    } else {
        check_packed(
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
        table_moments(plasma, n_elements.len(), layer, energy_ev)
    }
}

/// `np.int64(value)`: truncation toward zero. `None` for a NaN or a magnitude
/// beyond the int64 range, where the reference conversion is undefined and the
/// resulting index is out of range anyway.
fn np_int64(value: f64) -> Option<i64> {
    if value.is_nan()
        || value >= 9_223_372_036_854_775_808.0
        || value < -9_223_372_036_854_775_808.0
    {
        return None;
    }
    Some(value as i64)
}

/// NumPy scalar indexing of `buf` at `index`: a negative index wraps from the
/// end, and anything else out of range is `None` (Python raises `IndexError`).
fn at(buf: &[f64], index: i64) -> Option<f64> {
    let len = buf.len() as i64;
    let resolved = if index < 0 {
        index.checked_add(len)?
    } else {
        index
    };
    (resolved >= 0 && resolved < len).then(|| buf[resolved as usize])
}

/// NumPy scalar indexing of `buf` at `base + index`.
fn at_offset(buf: &[f64], base: i64, index: i64) -> Option<f64> {
    at(buf, base.checked_add(index)?)
}

/// Table-mode body of `transport_layer_moments`: `(soft, hard)` from the packed
/// moment buffer (`table_moments`).
///
/// The buffer layout is `[per-layer plasma (n_layers), starts (n_layers),
/// counts (n_layers), energies (total), log-energies (total), values
/// (3 * total)]`; the layer's bracket is `[start, start + count - 1]` and the
/// moments are interpolated in log energy. `np.int64(...)` truncates toward
/// zero, as the `as i64` casts here do. The whole layout is validated before
/// any indexing: Python raises `IndexError` where the header, bracket or
/// values leave the buffer, and this returns
/// [`RadiativeError::MalformedMomentBuffer`] instead of panicking.
///
/// Validation: radiative-moment-interpolation
pub fn table_moments(
    plasma: &[f64],
    n_layers: usize,
    layer: usize,
    energy_ev: f64,
) -> Result<(f64, f64), RadiativeError> {
    if n_layers == 0 || layer >= n_layers || plasma.len() < 3 * n_layers {
        return Err(RadiativeError::MalformedMomentBuffer);
    }
    let offset = n_layers;
    let start = np_int64(plasma[offset + layer]).ok_or(RadiativeError::MalformedMomentBuffer)?;
    let count =
        np_int64(plasma[offset + n_layers + layer]).ok_or(RadiativeError::MalformedMomentBuffer)?;
    if count < 2 {
        return Err(RadiativeError::ShortMomentTable);
    }
    let total = ((plasma.len() - 3 * n_layers) / 5) as i64;
    let energy_base = (3 * n_layers) as i64;
    let log_base = energy_base + total;
    let value_base = log_base + total;
    let lo = start;
    let hi = start
        .checked_add(count)
        .and_then(|hi| hi.checked_sub(1))
        .ok_or(RadiativeError::MalformedMomentBuffer)?;
    if !energy_ev.is_finite() {
        return Err(RadiativeError::MomentQueryOutsideCoverage);
    }
    let lo_energy =
        at_offset(plasma, energy_base, lo).ok_or(RadiativeError::MalformedMomentBuffer)?;
    let hi_energy =
        at_offset(plasma, energy_base, hi).ok_or(RadiativeError::MalformedMomentBuffer)?;
    if !(lo_energy <= energy_ev && energy_ev <= hi_energy) {
        return Err(RadiativeError::MomentQueryOutsideCoverage);
    }
    // value_base + 3 * index (+ column), with overflow checked.
    let malformed = || RadiativeError::MalformedMomentBuffer;
    let value_index = |index: i64, column: i64| -> Result<i64, RadiativeError> {
        value_base
            .checked_add(index.checked_mul(3).ok_or_else(malformed)?)
            .and_then(|base| base.checked_add(column))
            .ok_or_else(malformed)
    };
    // Node hits return the stored values exactly.
    if energy_ev == lo_energy {
        return Ok((
            at(plasma, value_index(lo, 0)?).ok_or_else(malformed)?,
            at(plasma, value_index(lo, 1)?).ok_or_else(malformed)?,
        ));
    }
    if energy_ev == hi_energy {
        return Ok((
            at(plasma, value_index(hi, 0)?).ok_or_else(malformed)?,
            at(plasma, value_index(hi, 1)?).ok_or_else(malformed)?,
        ));
    }
    let x = energy_ev.ln();
    let mut lo = lo;
    let mut hi = hi;
    while hi - lo > 1 {
        let mid = (lo + hi).div_euclid(2);
        let log_mid = at_offset(plasma, log_base, mid).ok_or_else(malformed)?;
        if log_mid <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let log_lo = at_offset(plasma, log_base, lo).ok_or_else(malformed)?;
    let log_hi = at_offset(plasma, log_base, hi).ok_or_else(malformed)?;
    let f = py_min(py_max((x - log_lo) / (log_hi - log_lo), 0.0), 1.0);
    let soft = (1.0 - f) * at(plasma, value_index(lo, 0)?).ok_or_else(malformed)?
        + f * at(plasma, value_index(hi, 0)?).ok_or_else(malformed)?;
    let hard = (1.0 - f) * at(plasma, value_index(lo, 1)?).ok_or_else(malformed)?
        + f * at(plasma, value_index(hi, 1)?).ok_or_else(malformed)?;
    Ok((soft, hard))
}

/// A checked contiguous layer of the packed moment table.
pub(crate) struct MomentTable<'a> {
    energy: &'a [f64],
    log_energy: &'a [f64],
    values: &'a [[f64; 3]],
}

impl<'a> MomentTable<'a> {
    pub(crate) fn new(plasma: &'a [f64], layers: usize, layer: usize) -> Option<Self> {
        if layer >= layers {
            return None;
        }
        let (header, data) = plasma.split_at_checked(layers.checked_mul(3)?)?;
        let start = usize::try_from(np_int64(*header.get(layers + layer)?)?).ok()?;
        let count = usize::try_from(np_int64(*header.get(2 * layers + layer)?)?).ok()?;
        let end = start.checked_add(count)?;
        let total = data.len() / 5;
        if count < 2 || end > total {
            return None;
        }
        let (energy, rest) = data.split_at(total);
        let (log_energy, values) = rest.split_at(total);
        let log_energy = &log_energy[start..end];
        if !crate::energy_bracket::is_ordered(log_energy) {
            return None;
        }
        Some(Self {
            energy: &energy[start..end],
            log_energy,
            values: &values.as_chunks::<3>().0[start..end],
        })
    }

    #[inline]
    pub(crate) fn lookup(
        &self,
        energy_ev: f64,
        log_ev: f64,
        hint: &mut usize,
    ) -> Result<(f64, f64), RadiativeError> {
        let last = self.energy.len() - 1;
        if !(energy_ev.is_finite() && self.energy[0] <= energy_ev && energy_ev <= self.energy[last])
        {
            return Err(RadiativeError::MomentQueryOutsideCoverage);
        }
        // The two energy-domain endpoint hits precede the log-domain search.
        if energy_ev == self.energy[0] {
            return Ok((self.values[0][0], self.values[0][1]));
        }
        if energy_ev == self.energy[last] {
            return Ok((self.values[last][0], self.values[last][1]));
        }
        let lo = crate::energy_bracket::bracket::<true>(self.log_energy, log_ev, Some(hint));
        let hi = lo + 1;
        let log_lo = self.log_energy[lo];
        let log_hi = self.log_energy[hi];
        let f = py_min(py_max((log_ev - log_lo) / (log_hi - log_lo), 0.0), 1.0);
        let soft = (1.0 - f) * self.values[lo][0] + f * self.values[hi][0];
        let hard = (1.0 - f) * self.values[lo][1] + f * self.values[hi][1];
        Ok((soft, hard))
    }
}

/// `transport_layer_moments` on the transport tuple's members (`exact_moments`).
///
/// The stream keys of `radiative_args[0]` are accepted by the binding but never
/// read, exactly as the Numba wrapper ignores them.
///
/// Validation: bremslib-radiative-partition
#[allow(clippy::too_many_arguments)]
pub fn exact_moments(
    cutoff_ev: f64,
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
    element_rates: &mut [f64],
    plasma: &[f64],
) -> Result<(f64, f64), RadiativeError> {
    transport_layer_moments(
        n_elements,
        n_incident,
        atomic_number,
        density_cm3,
        incident_kev,
        nominal,
        top,
        scaled_sdcs,
        shapes,
        layer,
        energy_ev,
        cutoff_ev,
        element_rates,
        plasma,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A two-layer packed moment buffer with 4 and 3 nodes, as
    /// `pack_transport_moments` lays it out.
    fn table_buffer() -> Vec<f64> {
        let energies: [f64; 7] = [1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9];
        // per-layer plasma, starts, counts
        let mut plasma = vec![0.0, 31.05, 0.0, 4.0, 4.0, 3.0];
        plasma.extend(energies.iter().copied());
        plasma.extend(energies.iter().map(|e| e.ln()));
        for i in 0..energies.len() {
            plasma.extend([0.1 * (i + 1) as f64, 0.2 * (i + 1) as f64, 0.3]);
        }
        plasma
    }

    #[test]
    fn table_moments_interpolates_and_clamps() {
        let plasma = table_buffer();
        // Node hit: exact values.
        let (soft, hard) = table_moments(&plasma, 2, 0, 1.0e4).unwrap();
        assert_eq!(soft.to_bits(), (0.2_f64).to_bits());
        assert_eq!(hard.to_bits(), (0.4_f64).to_bits());
        // Interior: convex log-energy blend of the bracketing nodes.
        let (soft, _) = table_moments(&plasma, 2, 0, 10.0_f64.powf(4.5)).unwrap();
        assert!(soft > 0.2 && soft < 0.3);
        // Outside coverage and nonfinite queries raise.
        assert_eq!(
            table_moments(&plasma, 2, 0, 0.5),
            Err(RadiativeError::MomentQueryOutsideCoverage)
        );
        assert_eq!(
            table_moments(&plasma, 2, 0, f64::NAN),
            Err(RadiativeError::MomentQueryOutsideCoverage)
        );
    }

    #[test]
    fn prepared_table_matches_packed_lookup_with_duplicate_nodes() {
        let energies = [-2.0, 0.0, 2.0, 2.0, 4.0, 8.0];
        let mut plasma = vec![0.0, 0.0, energies.len() as f64];
        plasma.extend(energies);
        plasma.extend(energies.map(|e| if e < 0.0 { f64::NEG_INFINITY } else { e.ln() }));
        for i in 0..energies.len() {
            plasma.extend([i as f64, -(i as f64), 0.0]);
        }
        let table = MomentTable::new(&plasma, 1, 0).unwrap();
        let bits = |(soft, hard): (f64, f64)| (soft.to_bits(), hard.to_bits());
        for energy in energies.into_iter().chain([
            -3.0,
            -1.0,
            1.0,
            3.0,
            9.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ]) {
            for mut hint in 0..energies.len() {
                assert_eq!(
                    table.lookup(energy, energy.ln(), &mut hint).map(bits),
                    table_moments(&plasma, 1, 0, energy).map(bits)
                );
            }
        }
    }

    #[test]
    fn short_table_is_rejected() {
        let plasma = vec![
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0e3, 1.0e4, 0.0, 2.3, 9.2, 0.0, 0.0, 0.0,
        ];
        assert_eq!(
            table_moments(&plasma, 2, 0, 1.0e3),
            Err(RadiativeError::ShortMomentTable)
        );
    }

    #[test]
    fn malformed_buffers_are_rejected_without_panicking() {
        // Header-length check passes (3 >= 3 * 1), but the buffer holds no
        // energies: Python raises IndexError reading index 3.
        assert_eq!(
            table_moments(&[0.0, 0.0, 2.0], 1, 0, 1.0),
            Err(RadiativeError::MalformedMomentBuffer)
        );
        // A bracket beyond the stored nodes.
        let plasma = table_buffer();
        assert!(table_moments(&plasma, 2, 0, 1.0e3).is_ok());
        let mut bad = table_buffer();
        bad[2] = 100.0; // start far beyond `total`
        assert_eq!(
            table_moments(&bad, 2, 0, 1.0e3),
            Err(RadiativeError::MalformedMomentBuffer)
        );
        // Non-finite header values and out-of-range layers.
        let mut nan_header = table_buffer();
        nan_header[2] = f64::NAN;
        assert_eq!(
            table_moments(&nan_header, 2, 0, 1.0e3),
            Err(RadiativeError::MalformedMomentBuffer)
        );
        assert_eq!(
            table_moments(&plasma, 2, 5, 1.0e3),
            Err(RadiativeError::MalformedMomentBuffer)
        );
        assert_eq!(
            table_moments(&plasma, 0, 0, 1.0e3),
            Err(RadiativeError::MalformedMomentBuffer)
        );
        assert_eq!(
            table_moments(&[0.0, 0.0], 1, 0, 1.0),
            Err(RadiativeError::MalformedMomentBuffer)
        );
    }
}
