//! The array-numeric parts of `pyrite/detectors/_si_sensor.py`: the fixed
//! silicon-sensor constants, `prep_spectrum`'s `nan_to_num`, and the
use crate::DetectorError;
/// `expected` counts of `poisson_core` (the Poisson draw itself stays with the
/// caller's RNG, so only the clipped expectation is ported here).
use crate::response::{
    DEFAULT_UNIFORM_RTOL, is_uniform_grid, nan_to_num_zero, node_bin_edges_and_widths,
};

/// `W_EHP_EV`: mean energy to make one electron-hole pair [eV].
pub const W_EHP_EV: f64 = 3.65;
/// `FANO_SI`: Fano factor, `Var(N) = F * N` for Si.
pub const FANO_SI: f64 = 0.115;
/// `SI_DENSITY_G_CM3`.
pub const SI_DENSITY_G_CM3: f64 = 2.329;
/// `SI_A`: Si molar mass [g/mol].
pub const SI_A: f64 = 28.085;
/// `0.602214076 = N_A * 1e-24`, cm^-3 to Ang^-3.
pub const N_A_1E_24: f64 = 0.602214076;
/// `SI_N_PER_ANG3 = SI_DENSITY_G_CM3 / SI_A * 0.602214076`.
pub const SI_N_PER_ANG3: f64 = SI_DENSITY_G_CM3 / SI_A * N_A_1E_24;

/// `np.nan_to_num(spec, nan=0.0, posinf=0.0, neginf=0.0)` of `prep_spectrum`,
/// in place.
pub fn prep_spectrum_in_place(values: &mut [f64]) {
    for v in values.iter_mut() {
        *v = nan_to_num_zero(*v);
    }
}

/// The `expected` counts of `poisson_core`:
/// `np.clip(density * widths * time_s, 0.0, None)` where `widths` are the
/// midpoint-cell widths, overridden by the single spacing `E[1] - E[0]` on a
/// uniform grid (including grids with harmless jitter, per the Python
/// comment). `np.clip(x, 0.0, None)` is `np.maximum(x, 0.0)`: NaN passes
/// through, `-0.0` and negatives become `+0.0`.
///
/// # Errors
/// Returns the grid validation of [`node_bin_edges_and_widths`] and the
/// shape `ValueError` of `poisson_core` when the density length differs from
/// the grid.
pub fn poisson_expected(
    e: &[f64],
    density: &[f64],
    time_s: f64,
) -> Result<Vec<f64>, DetectorError> {
    let (_edges, mut widths) = node_bin_edges_and_widths(e)?;
    if is_uniform_grid(e, DEFAULT_UNIFORM_RTOL) {
        // Preserve the historical uniform path bit-for-bit.
        let w = e[1] - e[0];
        widths = vec![w; e.len()];
    }
    if density.len() != e.len() {
        return Err(DetectorError::DensityShapeMismatch {
            density: density.len(),
            grid: e.len(),
        });
    }
    Ok((0..e.len())
        .map(|i| {
            let x = (density[i] * widths[i]) * time_s;
            if x.is_nan() || x > 0.0 { x } else { 0.0 }
        })
        .collect())
}
