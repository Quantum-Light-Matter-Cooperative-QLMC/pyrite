"""Two vacuum hemispheres before optical acceptance.

Validation: cherenkov-joint-face-energy
"""

import numpy as np
import pytest

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from pyrite.montecarlo.spectrum._cherenkov_accounting import (
    _joint_energy_bound_eV,
    _joint_face_energy,
    _joint_face_spectrum,
)
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from pyrite.montecarlo.spectrum.transition_radiation import planar_transition_radiation
from pyrite.montecarlo.transport.events import EVENT_EXIT_TOP
from tests.montecarlo.spectrum.test_cherenkov_field import _BETA, _DEPTH, _straight
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import _silica_pass
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows


def test_vacuum_cancellation_and_full_band_required():
    medium = _medium(1)
    options = dict(thickness_mm=_DEPTH, subdivisions=1, n_cos=8, n_phi=12)
    band = np.asarray(medium.band_eV)
    result = _joint_face_energy(_straight(), medium, band, **options)
    np.testing.assert_allclose(result, 0, atol=1e-23)
    for grid in ([1.6, 3.2], [1.4, 2.9], [1.4, np.nan, 3.2], [1.4, 2, 2, 3.2]):
        with pytest.raises(ValueError, match="full bound band"):
            _joint_face_energy(_straight(), medium, np.array(grid), **options)
    for order in (0, -1, True, 2.5):
        with pytest.raises(ValueError, match="hemisphere orders"):
            _joint_face_energy(_straight(), medium, band, **(options | dict(n_phi=order)))


def _return_path(beta, v):
    u = np.array([0.0, 0.0, 1.0])
    returning_mm = -0.008 / v[2]
    kinetic = M_E_EV * (1 / np.sqrt(1 - beta**2) - 1) * 1e-3
    kink = u * 0.008
    segments = _rows(
        [kinetic] * 2,
        [kinetic] * 2,
        [8e4, returning_mm * 1e7],
        electron=[0, 0],
        v_hat=np.stack((u, v)),
        r_mid=np.stack((kink / 2, kink + returning_mm / 2 * v)) * 1e7,
        t_start_ang=np.array([0.0, 8e4 / beta]),
    )
    segments["event_kind"][-1] = EVENT_EXIT_TOP
    return segments


def test_normal_reversal_energy_per_hemisphere():
    # Independent endpoint integral in cherenkov-joint-face-energy.md.
    beta = 0.8
    medium = _medium(1)
    lo, hi = medium.band_eV
    expected = ALPHA_FS * (hi - lo) / np.pi * ((1 + beta**2) * np.arctanh(beta) / beta - 1)
    path = _return_path(beta, np.array([0.0, 0.0, -1.0]))
    grid = np.array([lo, 1.8, 2.7, hi])
    options = dict(thickness_mm=_DEPTH, subdivisions=2, n_cos=32, n_phi=4)
    # Constant energy per eV implies a 1/E photon spectrum on each face.
    photons = _joint_face_spectrum(path, medium, grid, **options)
    assert photons.shape == (len(grid), 2)
    np.testing.assert_allclose(grid[:, None] * photons, expected / (hi - lo), rtol=1e-11, atol=0)
    got = _joint_face_energy(path, medium, grid, **options)
    np.testing.assert_allclose(got, [expected, expected], rtol=1e-11, atol=0)


def test_upstream_return_vacuum_kink():
    # Uniform legs cancel to the velocity jump. Phase is referenced to z=0.
    beta = 0.8
    u, v = np.array([0.0, 0.0, 1.0]), np.array([0.6, 0.0, -0.8])
    kink = u * 0.008
    segments = _return_path(beta, v)
    energy = 2.0
    nx, ny = np.array([-0.6, 0.3]), np.array([0.3, -0.15])
    n = np.column_stack((nx, ny, -np.sqrt(1 - nx**2 - ny**2)))
    s = np.column_stack((-ny, nx, np.zeros_like(nx))) / np.hypot(nx, ny)[:, None]
    p = np.cross(n, s)
    jump = u / (1 / beta - n @ u)[:, None] - v / (1 / beta - n @ v)[:, None]
    k = 2 * np.pi * energy / (HC_EV_ANG * 1e-7)
    phase = np.exp(1j * k * (0.008 / beta - n @ kink))
    projections = np.column_stack(((jump * s).sum(axis=1), (jump * p).sum(axis=1)))
    expected = np.sqrt(ALPHA_FS / energy) / (2j * np.pi) * phase[:, None] * projections
    got = _joint_slab_field(
        segments,
        _medium(1),
        nx,
        ny,
        energy_eV=energy,
        thickness_mm=_DEPTH,
        subdivisions=2,
        observe_upstream=True,
    )
    np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-15)


def _stack_energy(velocity, depth, index, order):
    # Independent stack solver, Gauss rules in E and theta (not cos theta).
    # Reflect velocity into the observer's local outward frame for the back face.
    nodes, w = np.polynomial.legendre.leggauss(order)
    energy = 2.3 + 0.9 * nodes
    theta = (1 + nodes[:, None]) * np.pi / 4
    phi = np.arange(order) * 2 * np.pi / order
    directions = np.stack(
        (
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta) * np.ones_like(phi),
        ),
        axis=-1,
    )
    result = []
    for sign in (1, -1):
        density = planar_transition_radiation(
            energy[:, None, None], directions, velocity * [1, 1, sign], [(index**2, depth * 1e7)]
        )
        weights = 0.9 * w[:, None] * energy[:, None] * w[None, :] * (np.pi / 4) * np.sin(theta.T)
        result.append(2 * np.pi * np.sum(weights * density.mean(axis=2)))
    return np.asarray(result)


@pytest.mark.slow
def test_face_energies_against_independent_stack():
    depth = 0.00025
    index = 1.46 + 1e-5j
    segments = _straight()
    for key in ("L_ang", "r_mid"):
        segments[key] *= depth / _DEPTH
    medium = _medium(index.real, index.imag)
    velocity = _BETA * segments["v_hat"][0]
    reference = _stack_energy(velocity, depth, index, 64)
    assert np.all(reference > 0)
    # Reserve 1/10 of the study allowance for the numerical comparison.
    np.testing.assert_allclose(_stack_energy(velocity, depth, index, 48), reference, rtol=0.005)
    got = _joint_face_energy(
        segments,
        medium,
        np.linspace(*medium.band_eV, 33),
        thickness_mm=depth,
        subdivisions=1,
        n_cos=48,
        n_phi=64,
    )
    np.testing.assert_allclose(got, reference, rtol=0.005)


@pytest.mark.slow
def test_native_face_refinement_does_not_certify_feedback():
    medium, segments = _silica_pass(0.001, 1, seed=11)

    def score(count, n_cos, n_phi, cells):
        return _joint_face_energy(
            segments,
            medium,
            np.linspace(*medium.band_eV, count),
            thickness_mm=0.001,
            subdivisions=cells,
            n_cos=n_cos,
            n_phi=n_phi,
        )

    coarse = score(17, 20, 24, 1)
    fine = score(33, 40, 48, 2)
    # 65 energies, 64 x 64 directions, 4 clock cells per row on these rows.
    reference = [0.0062817998326015175, 0.0002571153844128406]
    np.testing.assert_allclose([coarse, fine], [reference, reference], rtol=0.005)
    loss = 1e3 * np.sum(segments["E_start_keV"] - segments["E_end_keV"])
    with pytest.raises(ValueError, match="unobserved"):
        _joint_energy_bound_eV(
            downstream_eV=fine.downstream_eV,
            upstream_eV=fine.upstream_eV,
            remainder_bound_eV=None,
            soft_loss_eV=loss,
            min_kinetic_eV=1e3 * np.min(segments["E_end_keV"]),
            max_photon_eV=medium.band_eV[1],
        )
