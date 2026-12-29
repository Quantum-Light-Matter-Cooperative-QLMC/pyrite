"""``fast`` math is statistically equivalent to ``reproducible`` (#1468).

One representative incoherent case (silicon slab, 30 keV, CXR lines plus the
continuum) runs under both modes from the same seed. Tolerances are explicit:

- spectra: integrated CXR and continuum yields within ``YIELD_RTOL`` and binned
  spectra within ``SPECTRUM_L1`` relative L1. This is the spectrum-kernel
  budget of #1469/#1463 adoption (approximate transcendentals, no RNG change);
- transport tallies: backscatter fraction within ``K_SIGMA`` binomial standard
  errors, and transmitted fraction and segment count within ``TALLY_RTOL``.

A kernel adoption that changes RNG consumption (transport accept/reject) must
widen these to Monte Carlo error with validation evidence, not loosen them
silently. The CPU node-window reducer differs between modes (#1469); its
own bound is tested in ``test_node_support_window.py``. The
``math-fast`` CI job runs this module with ``PYRITE_TEST_MATH=fast``.
"""

import os

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite._backend import REAL, xp
from pyrite._math_mode import case_math_mode, resolve_math_mode
from pyrite.config import CxrReflections, FixedSampling, RadiationNumerics
from pyrite.montecarlo import run_case

HISTORIES = 24
LINE_GRID = np.linspace(1.0e3, 6.0e3, 120)
BREM_GRID = np.arange(1.0e3, 30.1e3, 500.0)
YIELD_RTOL = 2.0e-2
SPECTRUM_L1 = 5.0e-2
TALLY_RTOL = 5.0e-2
K_SIGMA = 3.0

pytestmark = pytest.mark.slow


def _case(math, *, line_grid=LINE_GRID, brem_grid=BREM_GRID):
    scene = pr.Scene(
        pr.Beam(30.0, transverse=pr.beams.PointSpot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("silicon", thickness_ang=2.0e4, tilt_deg=30.0, width=None, height=None),
    )
    numerics = pr.Numerics(
        sampling=FixedSampling(cxr_histories=HISTORIES, brem_histories=HISTORIES),
        seed=7,
        execution=pr.KernelTuning(math=math),
        radiation=RadiationNumerics(
            # Compare math modes on the same reflection families.
            cxr_reflections=CxrReflections(n_families=4),
            energy_bins=pr.detectors.EnergyBins(cxr=line_grid, brem=brem_grid),
        ),
    )
    return api.build_case(scene, numerics)


@pytest.fixture(scope="module")
def runs():
    return {mode: run_case(_case(mode)) for mode in ("reproducible", "fast")}


def _l1(a, b):
    return float(np.sum(np.abs(a - b)) / max(np.sum(np.abs(b)), np.finfo(float).tiny))


def test_spectra_agree_within_the_fast_budget(runs):
    fast, exact = runs["fast"], runs["reproducible"]
    for key, grid in (("spec", "E_grid"), ("brem_wide", "E_grid_brem")):
        np.testing.assert_array_equal(fast[grid], exact[grid])
        integral = np.trapezoid(fast[key], fast[grid])
        reference = np.trapezoid(exact[key], exact[grid])
        assert reference > 0
        assert integral == pytest.approx(reference, rel=YIELD_RTOL), key
        assert _l1(fast[key], exact[key]) <= SPECTRUM_L1, key


def test_transport_tallies_agree_within_monte_carlo_error(runs):
    fast, exact = runs["fast"], runs["reproducible"]
    eta = exact["eta"]
    sigma = np.sqrt(max(eta * (1.0 - eta), 1.0 / HISTORIES) / HISTORIES)
    assert abs(fast["eta"] - eta) <= K_SIGMA * sigma
    assert fast["hit_frac"] == pytest.approx(exact["hit_frac"], rel=TALLY_RTOL)
    assert fast["n_segments"] == pytest.approx(exact["n_segments"], rel=TALLY_RTOL)


def test_unset_mode_follows_the_process_resolution():
    assert case_math_mode(_case(None)) == resolve_math_mode().mode


@pytest.mark.skipif(
    xp is not np or REAL != np.float64 or os.environ.get("NUMBA_DISABLE_JIT") == "1",
    reason="compiled CPU FP64 final scoring integration",
)
def test_kernel_tuning_dispatches_both_final_scorers(monkeypatch):
    from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused
    from pyrite.montecarlo.spectrum.cxr import _fast_dense as dense

    line = np.linspace(1000.0, 6000.0, 4103)
    photons = np.geomspace(1000.0, 30_000.0, 1025)
    compress = dense._compress
    tiles = fused._spectrum_photon_tiles
    interpolated_rows = []
    photon_counts = []

    def observe_lines(ids, *args):
        interpolated_rows.append(len(ids))
        return compress(ids, *args)

    def observe_photons(rows, weights, grid, *args):
        photon_counts.append(len(grid))
        return tiles(rows, weights, grid, *args)

    monkeypatch.setattr(dense, "_compress", observe_lines)
    monkeypatch.setattr(fused, "_spectrum_photon_tiles", observe_photons)
    exact = run_case(_case("reproducible", line_grid=line, brem_grid=photons))
    assert not interpolated_rows
    full = sum(photon_counts)
    photon_counts.clear()
    fast = run_case(_case("fast", line_grid=line, brem_grid=photons))
    assert sum(interpolated_rows) > 0
    assert 0 < sum(photon_counts) < full // 2
    for key in ("eta", "hit_frac", "n_segments", "E_grid", "E_grid_brem"):
        np.testing.assert_array_equal(fast[key], exact[key])
    for key, grid in (("spec", line), ("brem_wide", photons)):
        yield_ratio = np.trapezoid(fast[key], grid) / np.trapezoid(exact[key], grid)
        assert abs(yield_ratio - 1.0) < 1e-3
        assert _l1(fast[key], exact[key]) < 1e-2
        assert np.all(fast[key] >= 0.0)
