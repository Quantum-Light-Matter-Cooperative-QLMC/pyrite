"""Calibrate the slice-D radiation error estimator warning thresholds.

For a low-Z/high-Z x thin/thick case matrix this measures, per case:

- the estimator summaries (CXR endpoint resonance drift in linewidths, brem
  endpoint quadrature relative error) on a frozen-energy transport run; and
- the ACTUAL spectral change when every flight's emission coefficient is
  evaluated at the flight's midpoint energy instead of its start energy --
  the same frozen segments, with only the representative energy set to
  ``(E_start + E_end)/2``. The start-energy and clock fields remain intact.

For the historical calibration and differences from this diagnostic see
``docs/validation/beam-transport/radiation-error-estimators.md``. Warning
thresholds live in ``montecarlo/spectrum/diagnostics.py``.

Run:  pixi run python checks/radiation_error_estimator_calibration.py

Validation: radiation-error-estimators
"""

import numpy as np

from pyrite.materials.crystal import CRYSTALS, reciprocal_g_vector
from pyrite.montecarlo.spectrum import (
    brem_endpoint_quadrature_error,
    cxr_endpoint_resonance_drift,
    mc_brem_spectrum,
    mc_cxr_spectrum,
)
from pyrite.montecarlo.spectrum.diagnostics import _flight_E_end_keV
from pyrite.montecarlo.transport import _simulate_trajectories as simulate_trajectories
from pyrite.validation._spectral_error import relative_l1, relative_max_bin

CARBON = [("C", 0.1136)]
TUNGSTEN = [("W", 0.06305)]

BREM_GRID = np.linspace(1.0e3, 3.0e4, 501)
# Keep both HOPG (002) peaks in band. The original grazing direction is
# outside the in-medium line solver's critical-angle limit.
CXR_GRID = np.arange(700.0, 2100.0)
CXR_KWARGS = {
    "crystal": "hopg",
    "hkl_list": [(0, 0, 2)],
    "B_ang2": 0.8,
    "theta_obs_rad": np.deg2rad(119.0),
}

CASES = [
    ("C  25 keV  2e3 Ang", CARBON, 25.0, 2.0e3),
    ("C  25 keV  2e4 Ang", CARBON, 25.0, 2.0e4),
    ("C 100 keV  2e4 Ang", CARBON, 100.0, 2.0e4),
    ("W  25 keV  5e2 Ang", TUNGSTEN, 25.0, 5.0e2),
    ("W  25 keV  5e3 Ang", TUNGSTEN, 25.0, 5.0e3),
    ("W 100 keV  5e3 Ang", TUNGSTEN, 100.0, 5.0e3),
]

_WIDTHS = (
    ("case", 22),
    ("flights", 8),
    ("drift p50", 10),
    ("drift p99", 10),
    ("cxr L1", 9),
    ("cxr max", 9),
    ("quad p50", 9),
    ("quad p99", 9),
    ("brem L1", 9),
    ("brem max", 9),
)


def _changes(start, midpoint):
    """The six lossy fixtures must exercise a real change on a live spectrum."""
    if not all(np.isfinite(s).all() and s.sum() > 0 for s in (start, midpoint)):
        raise ValueError("calibration needs finite spectra with positive yields")
    if np.array_equal(start, midpoint):
        raise ValueError("the midpoint probe did not change the spectrum on a lossy slab")
    return relative_l1(midpoint, start), relative_max_bin(midpoint, start)


def main():
    g002, g002_mag = reciprocal_g_vector((0, 0, 2), CRYSTALS["hopg"]["lattice"])
    print(f"hopg (0,0,2) |g| = {g002_mag:.4f} 1/Ang")
    print(" ".join(f"{key:>{w}}" for key, w in _WIDTHS))
    for name, comp, E0, thickness in CASES:
        segments = simulate_trajectories(
            E0_keV=E0,
            Ne=2000,
            thickness_ang=thickness,
            composition=comp,
            seed=7,
            transport_core="lockstep",
            energy_model="frozen",
            radiative_model="uncoupled",
        )
        E_end = _flight_E_end_keV(segments, comp, None)
        mid = dict(segments, E_repr_keV=0.5 * (np.asarray(segments["E_keV"]) + E_end))

        brem = dict(composition=comp, cross_section_model="eedl")
        with np.errstate(all="ignore"):
            quad = brem_endpoint_quadrature_error(
                segments, BREM_GRID, **brem, warn_threshold=np.inf
            )
        brem_l1, brem_max = _changes(
            mc_brem_spectrum(segments, BREM_GRID, **brem),
            mc_brem_spectrum(mid, BREM_GRID, **brem),
        )

        cols = {
            "case": name,
            "flights": str(segments["L_ang"].size),
            "drift p50": "--",
            "drift p99": "--",
            "cxr L1": "--",
            "cxr max": "--",
            "quad p50": f"{quad['integrated_relative_error']['p50']:.2e}",
            "quad p99": f"{quad['integrated_relative_error']['p99']:.2e}",
            "brem L1": f"{brem_l1:.2e}",
            "brem max": f"{brem_max:.2e}",
        }

        if comp is CARBON:
            with np.errstate(all="ignore"):
                drift = cxr_endpoint_resonance_drift(
                    segments,
                    g002[None, :],
                    theta_obs_rad=CXR_KWARGS["theta_obs_rad"],
                    composition=comp,
                    warn_threshold=np.inf,
                )
            line_l1, line_max = _changes(
                mc_cxr_spectrum(segments, CXR_GRID, composition=comp, **CXR_KWARGS),
                mc_cxr_spectrum(mid, CXR_GRID, composition=comp, **CXR_KWARGS),
            )
            cols["drift p50"] = f"{drift['resonance_drift_linewidths']['p50']:.2e}"
            cols["drift p99"] = f"{drift['resonance_drift_linewidths']['p99']:.2e}"
            cols["cxr L1"] = f"{line_l1:.2e}"
            cols["cxr max"] = f"{line_max:.2e}"
        print(" ".join(f"{cols[key]:>{w}}" for key, w in _WIDTHS))


if __name__ == "__main__":
    main()
