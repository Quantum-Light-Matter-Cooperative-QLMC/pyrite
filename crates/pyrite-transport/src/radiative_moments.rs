//! Radiative moment tables and interpolation (`montecarlo/transport/radiative_moments.py`).
//!
//! Convex log-energy interpolation of prepared per-layer moment tables and the
//! exact per-energy quadrature used to build and validate them.

use crate::radiative::{
    PackedShapes, RadiativeError, check_packed, element_slices, py_max, py_min,
    radiative_moments_scalar,
};

/// Convex log-energy interpolation of a prepared moment row (`interpolate_moments`).
///
/// `moments` is the row-major `(energy.len(), 3)` table of
/// `(soft eV/Angstrom, hard 1/Angstrom, first eV/Angstrom)` nodes. Returns the
/// interpolated row; `np.searchsorted(..., side="right")` is the
/// `partition_point(|v| *v <= x)` below.
///
/// Validation: radiative-moment-interpolation
pub fn interpolate_moments(
    energy: &[f64],
    log_energy: &[f64],
    moments: &[f64],
    energy_ev: f64,
) -> Result<[f64; 3], RadiativeError> {
    let last = energy.len() - 1;
    if !energy_ev.is_finite() || !(energy[0] <= energy_ev && energy_ev <= energy[last]) {
        return Err(RadiativeError::MomentEnergyOutsideCoverage);
    }
    if energy_ev == energy[0] {
        return Ok([moments[0], moments[1], moments[2]]);
    }
    if energy_ev == energy[last] {
        return Ok([
            moments[3 * last],
            moments[3 * last + 1],
            moments[3 * last + 2],
        ]);
    }
    let x = energy_ev.ln();
    let n = log_energy.len();
    let i = (log_energy.partition_point(|&v| v <= x) as i64 - 1)
        .min(n as i64 - 2)
        .max(0) as usize;
    let f = py_min(
        py_max(
            (x - log_energy[i]) / (log_energy[i + 1] - log_energy[i]),
            0.0,
        ),
        1.0,
    );
    let mut out = [0.0_f64; 3];
    for (j, out_j) in out.iter_mut().enumerate() {
        *out_j = (1.0 - f) * moments[3 * i + j] + f * moments[3 * (i + 1) + j];
    }
    Ok(out)
}

/// Exact `(n_energies, 3)` moment table of one layer (`_exact_layer`).
///
/// The packed tables are the full `(n_layers, ...)` arrays of
/// `pack_radiative_layer_tables`; `plasma` is the per-layer plasma vector.
/// With `uncut` the cutoff of each row is its own energy, for the closure
/// check. Returns the row-major `(energies_ev.len(), 3)` table, or a
/// [`RadiativeError`] where the packed layout or a per-element count is
/// invalid (Python indexes out of range there).
///
/// Validation: bremslib-radiative-partition, radiative-moment-interpolation
#[allow(clippy::too_many_arguments)]
pub fn exact_layer(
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
    energies_ev: &[f64],
    cutoff_ev: f64,
    uncut: bool,
    plasma: &[f64],
) -> Result<Vec<f64>, RadiativeError> {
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
        usize::MAX,
    )?;
    if layer >= plasma.len() {
        return Err(RadiativeError::MalformedPackedTables);
    }
    let layer_base = layer * shapes.max_elements;
    let mut out = vec![0.0_f64; energies_ev.len() * 3];
    for (row, &energy) in energies_ev.iter().enumerate() {
        let cutoff = if uncut { energy } else { cutoff_ev };
        for element in 0..count {
            let base = layer_base + element;
            let slices = element_slices(
                incident_kev,
                nominal,
                top,
                scaled_sdcs,
                shapes,
                base,
                n_incident[base],
            )?;
            let (soft, hard, first) = radiative_moments_scalar(
                slices.incident,
                slices.nominal,
                slices.top,
                slices.sdcs,
                f64::from(atomic_number[base]),
                energy,
                cutoff,
                plasma[layer],
            );
            let scale = density_cm3[base] * 1e-8;
            out[3 * row] += scale * soft;
            out[3 * row + 1] += scale * hard;
            out[3 * row + 2] += scale * first;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolate_moments_hits_nodes_and_interiors() {
        let energy: [f64; 3] = [1.0e3, 1.0e4, 1.0e5];
        let log_energy: Vec<f64> = energy.iter().map(|e| e.ln()).collect();
        let moments = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        assert_eq!(
            interpolate_moments(&energy, &log_energy, &moments, 1.0e3).unwrap(),
            [1.0, 2.0, 3.0]
        );
        assert_eq!(
            interpolate_moments(&energy, &log_energy, &moments, 1.0e5).unwrap(),
            [7.0, 8.0, 9.0]
        );
        let mid = interpolate_moments(&energy, &log_energy, &moments, 1.0e4).unwrap();
        assert_eq!(mid, [4.0, 5.0, 6.0]);
        // f = 0.5 in log energy between 1e3 and 1e4.
        let quarter = 10.0_f64.powf(3.5);
        let got = interpolate_moments(&energy, &log_energy, &moments, quarter).unwrap();
        assert_eq!(got, [2.5, 3.5, 4.5]);
        assert_eq!(
            interpolate_moments(&energy, &log_energy, &moments, 0.5),
            Err(RadiativeError::MomentEnergyOutsideCoverage)
        );
        assert_eq!(
            interpolate_moments(&energy, &log_energy, &moments, f64::INFINITY),
            Err(RadiativeError::MomentEnergyOutsideCoverage)
        );
    }
}
