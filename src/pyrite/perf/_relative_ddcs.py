"""CUDA interpolation of one electron-relative escape photon packet."""

from functools import cache

from pyrite.montecarlo.spectrum.brem_bremslib import (
    _ELECTRON_REST_EV,
    _MB_CM2,
    _PHOTON_DIVISOR_MIN_EV,
)


@cache
def _kernel():
    import cupy

    return cupy.ElementwiseKernel(
        "float64 photon, float64 t_kev, int64 table_row, float64 incident_fraction, "
        "raw float64 inner, raw float64 nominal, raw float64 top, "
        "raw float64 lower, raw float64 upper, int64 n_inner, int64 n_ratios, "
        "int64 n_photons, float64 z, float64 mb_cm2, float64 divisor_min, "
        "float64 survival, float64 plasma_ev, float64 rest_ev",
        "float64 cross_section",
        r"""
        const double reduced = photon / fmax(t_kev * 1000.0, 1e-30);
        cross_section = 0.0;
        if (photon > 0.0 && reduced <= 1.0) {
            // The two incident rows share the same inner knots. Only the top
            // reduced-energy node can move with incident energy.
            int lo = 0;
            int hi = n_inner;
            while (lo < hi) {
                const int mid = lo + (hi - lo) / 2;
                if (reduced < inner[mid]) {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            const double x0 = nominal[lo];
            const bool tip = lo == n_ratios - 2;
            const double x1_lower = tip ? top[table_row] : nominal[lo + 1];
            const double x1_upper = tip ? top[table_row + 1] : nominal[lo + 1];
            const double delta = reduced - x0;
            const double f_lower = fmin(1.0, fmax(0.0, delta / (x1_lower - x0)));
            const double f_upper = fmin(1.0, fmax(0.0, delta / (x1_upper - x0)));
            const long long base = (i / n_photons) * n_ratios + lo;
            const double a = lower[base] + f_lower * (lower[base + 1] - lower[base]);
            const double b = upper[base] + f_upper * (upper[base + 1] - upper[base]);
            const double scaled = a + incident_fraction * (b - a);
            cross_section = scaled * mb_cm2 * z * z / fmax(photon, divisor_min);
            // Match dielectric_scoring_factor before applying the arc survival.
            if (plasma_ev != 0.0) {
                const double scale = (1.0 + t_kev * 1000.0 / rest_ev) * plasma_ev;
                const double ratio = photon / hypot(photon, scale);
                cross_section *= ratio * ratio;
            }
            cross_section *= survival;
        }
        """,
        "pyrite_relative_escape_ddcs",
        options=("--fmad=false",),
    )


def weighted_relative_ddcs(staged, state, grid, survival, plasma):
    """Fuse interpolation and cell weights, leaving the basis reduction unchanged.

    Validation: dielectric-suppression, forward-cone-relative-escape
    """
    return _kernel()(
        grid,
        state.incident_energy_keV[:, None],
        state.lower_row[:, None],
        state.energy_fraction[:, None],
        staged.inner_reduced_energy,
        staged.nominal_reduced_energy,
        staged.top_reduced_energy,
        state.lower_values,
        state.upper_values,
        staged.inner_reduced_energy.size,
        staged.nominal_reduced_energy.size,
        grid.shape[1],
        float(staged.table.atomic_number),
        _MB_CM2,
        _PHOTON_DIVISOR_MIN_EV,
        survival.reshape(-1, grid.shape[1]),
        float(plasma),
        _ELECTRON_REST_EV,
    ).reshape(survival.shape)
