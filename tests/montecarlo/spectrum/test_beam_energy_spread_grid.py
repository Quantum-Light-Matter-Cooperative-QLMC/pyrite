"""The emitted line's response to beam energy, end to end through the MC.

Check the first-order derivative of the PXR resonance against the full
kernel. Separately compare the broadened line's upper tail on a wide
automatic grid to the historical catalog window (task step H).

Validation: beam-energy-spread-injection
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.energy_grid.bounds import CoverageGridTooNarrow, coverage_energy, line_shift_fraction
from pyrite.montecarlo.runner import run_case
from tests.helpers.runner import interpreted_cpu

# Keep the slow peak-shift sibling at its established statistical gate.
_NE = 200


def _line_spectrum(energy_keV, *, energy_spread_frac=None, n_electrons=_NE, fast=False):
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=energy_keV, energy_spread_frac=energy_spread_frac),
        tilt_deg=30.0,
        n_electrons=n_electrons,
        n_electrons_brem=5,
        # The (002) resonance derivative is the observable; pinned dominant
        # families keep measured shell selection out of a beam-energy check.
        n_families=4,
    )
    # Continuous stopping: loss fluctuations (hard inelastic events, the
    # default shell mode) send a few electrons to low energy, and their broad
    # low-photon-energy emission can outrank the resonance at this electron
    # count. The resonance derivative is independent of the loss law.
    case = build_cases(sweep, inelastic_model="continuous", straggling=False)[0]
    out = run_case(replace(case, math="fast") if fast else case)
    # The runner's separate-component contract already excludes characteristic
    # emission from spec. Subtracting spec_characteristic again makes the
    # integral negative and turns coverage_energy into a first-bin no-op.
    return np.asarray(out["E_grid"], dtype=float), np.asarray(out["spec"], dtype=float)


def _line_peak_eV(energy_keV):
    # Dense interpolation preserves both peak bins (see the #344 cost audit).
    # Keep compiled and device references and the separate tail test exact.
    grid, spec = _line_spectrum(energy_keV, fast=interpreted_cpu())
    peak = int(np.argmax(spec))
    assert 0 < peak < grid.size - 1
    assert np.isfinite(spec).all() and spec[peak] > 0
    return grid[peak]


@pytest.mark.slow
def test_simulated_line_moves_by_the_predicted_sensitivity():
    """A 5% beam energy step must move the line by S*0.05 of its energy.

    Done with a deterministic energy offset rather than a random spread: the
    intrinsic sinc^2 line width is several times the spread-induced broadening
    at any realistic delta, so the *shift* is the observable that isolates the
    sensitivity factor.
    """
    peak_eV = _line_peak_eV(30.0)
    shifted_peak_eV = _line_peak_eV(30.0 * 1.05)

    measured = (shifted_peak_eV - peak_eV) / peak_eV
    # theta_obs is 90 deg here, so the Doppler denominator is exactly 1.
    assert measured == pytest.approx(line_shift_fraction(30.0, 0.05), rel=0.1)


def _line_tail_edge(grid, spec, ceiling):
    """Use the complete reference tail so a clipped grid cannot renormalize it."""
    peak = int(np.argmax(spec))
    assert 0 < peak < grid.size - 1, "reference line peak must be interior"
    assert np.all(spec >= 0), "line component must be a nonnegative density"
    assert np.trapezoid(spec[peak:], grid[peak:]) > 0, "reference tail must emit"
    edge = coverage_energy(grid[peak:], spec[peak:], 0.9)
    if edge >= ceiling:
        raise CoverageGridTooNarrow()
    return edge


def test_spread_line_stays_inside_the_catalog_window():
    """Check 90% of the upper tail against the historical 30 keV HOPG stop.

    The bare sweep chooses an automatic grid. Its wider band keeps emission
    beyond the candidate stop in the normalization for both controls.
    """
    # Job 1768, docs/validation/beam-transport/line-grid-sinc-convergence.md:
    # 2,470.3 eV at 95% coverage, margined and rounded to the stored stop.
    catalog_stop_eV = 2600.0
    grid, spec = _line_spectrum(30.0, energy_spread_frac=0.01, n_electrons=50)
    assert grid[-1] > catalog_stop_eV
    assert np.any(spec[grid > catalog_stop_eV] > 0)
    edge = _line_tail_edge(grid, spec, catalog_stop_eV)
    peak_eV = grid[int(np.argmax(spec))]
    assert peak_eV < edge < catalog_stop_eV

    # Cut through the upper side of the broadened line. Reuse the full
    # simulation: no extra transport or stochastic negative-control noise.
    clipped_ceiling = peak_eV + 0.5 * (edge - peak_eV)
    with pytest.raises(CoverageGridTooNarrow):
        _line_tail_edge(grid, spec, clipped_ceiling)
