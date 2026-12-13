"""Planar CR over a quasi-static tilt/strain ensemble (#1340).

Validation: strain-quasi-static-ensemble
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from pyrite.materials.channeling import planar_profile
from pyrite.materials.strain import LatticeStrain, QuasiStaticDistribution
from pyrite.montecarlo.channeling import channeling_spectrum, planar_solver_factory
from pyrite.montecarlo.channeling.strain import planar_strain_ensemble

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("xraydb") is None, reason="material scattering stack needs xraydb"
)
E_KIN = 16.92e6
GRID = np.linspace(2e3, 40e3, 200)
KW = {"dz_ang": 100.0, "sample_ang": 500.0, "absorption": False, "include_capture": False}


def _factory(profile, kinetic_eV):
    return planar_solver_factory(profile, n_cells=2, max_order=5)(kinetic_eV)


def _ensemble(**kwargs):
    return planar_strain_ensemble(
        "silicon", (1, 1, 0), E_KIN, 1000.0, GRID, 0.0, solver_factory=_factory, **KW, **kwargs
    )


def test_zero_amplitude_and_zero_strain_reproduce_the_aligned_spectrum():
    direct = channeling_spectrum(
        _factory(planar_profile("silicon", (1, 1, 0)), E_KIN), 1000.0, GRID, 0.0, **KW
    )
    ens = _ensemble(tilt=QuasiStaticDistribution(0.0, 0.0), strain=QuasiStaticDistribution())
    assert ens.weights.shape == (1, 1)
    assert np.array_equal(ens.spectrum, direct.spectrum)


def test_tilt_ensemble_is_weighted_member_mean_and_strain_redshifts_lines():
    a = 3e-4
    ens = _ensemble(tilt=QuasiStaticDistribution(0.0, a), n_tilt=2, even_tilt=True)
    assert ens.tilt_rad.size == 2 and np.all(ens.tilt_rad > 0)
    singles = [
        channeling_spectrum(
            _factory(planar_profile("silicon", (1, 1, 0)), E_KIN),
            1000.0,
            GRID,
            0.0,
            incidence_rad=float(t),
            **KW,
        ).spectrum
        for t in ens.tilt_rad
    ]
    np.testing.assert_allclose(ens.spectrum, np.mean(singles, axis=0), rtol=1e-12, atol=0)

    def centroid(spectrum):
        return spectrum @ GRID / spectrum.sum()

    aligned = _ensemble()
    strained = _ensemble(strain=QuasiStaticDistribution(1e-3), strain_mode=LatticeStrain(0.0))
    dlnE = (centroid(strained.spectrum) / centroid(aligned.spectrum) - 1) / 1e-3
    # Harmonic estimate d ln E / d eps = -3/2 plus a form-factor slope (#1058: -1.4 to -1.7).
    assert -2.0 < dlnE < -1.2


def test_biaxial_normal_oblique_to_the_planes_is_refused():
    # (001) film normal, (011) planes: the plane normal rotates under the strain.
    with pytest.raises(ValueError, match="plane normal"):
        planar_strain_ensemble(
            "silicon",
            (0, 1, 1),
            E_KIN,
            1000.0,
            GRID,
            0.0,
            strain=QuasiStaticDistribution(1e-3),
            strain_mode=LatticeStrain.biaxial(0.0, (0, 0, 1), poisson_ratio=0.28),
            solver_factory=_factory,
            **KW,
        )
