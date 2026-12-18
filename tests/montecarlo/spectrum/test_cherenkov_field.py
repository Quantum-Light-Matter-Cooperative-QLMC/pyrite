"""Checks of the joint optical field on complete primary histories.

Validation: cherenkov-joint-slab-field
"""

import numpy as np
import pytest

from pyrite.materials.crystal import ALPHA_FS, HC_EV_ANG, M_E_EV
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from pyrite.montecarlo.spectrum.transition_radiation import planar_transition_radiation
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import (
    _propagating_plane_flux,
    _reciprocal_current_overlap,
)
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import (
    _history_legs,
    _silica_pass,
    _slab_histories,
)
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows

_DEPTH = 0.025
_BETA = 0.92


def _straight():
    kinetic = (1 / np.sqrt(1 - _BETA**2) - 1) * M_E_EV * 1e-3
    u = np.array([0.28, 0, np.sqrt(1 - 0.28**2)])
    length = _DEPTH * 1e7 / u[2]
    return _rows(
        [kinetic],
        [kinetic],
        length,
        v_hat=u[None, :],
        r_mid=0.5 * length * u[None, :],
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
        t_start_ang=np.zeros(1),
    )


def _field(segments, medium, nx, ny, **kwargs):
    options = dict(energy_eV=2.0, thickness_mm=_DEPTH, subdivisions=2)
    return _joint_slab_field(segments, medium, nx, ny, **(options | kwargs))


def test_uniform_motion_in_vacuum_cancels():
    amplitude = _field(_straight(), _medium(1), np.array([0, 0.4, -0.82]), 0)
    np.testing.assert_allclose(amplitude, 0, atol=1e-13)


@pytest.mark.parametrize("index", [1.46, 1.46 + 1e-5j])
def test_joint_polarized_density_matches_planar_stack(index):
    segments = _straight()
    nx = np.array([-0.84, -0.33, 0.15, 0.55])
    ny = np.array([0.12, -0.28, 0.14, 0.15])
    nz = np.sqrt(1 - nx**2 - ny**2)
    directions = np.column_stack((nx, ny, nz))
    got = _field(segments, _medium(index.real, index.imag), nx, ny)
    _, stack = planar_transition_radiation(
        2.0,
        directions,
        _BETA * segments["v_hat"][0],
        [(index**2, _DEPTH * 1e7)],
        return_amplitude=True,
    )
    s = np.column_stack((-ny, nx, np.zeros_like(nx))) / np.hypot(nx, ny)[:, None]
    p = np.cross(s, directions)
    components = np.column_stack([np.sum(stack * axis, axis=1) for axis in (s, p)])
    density = 2 * nz[:, None] ** 2 * np.abs(components) ** 2 / (16 * np.pi**4)
    # Same rounded-constant allowance as the straight reciprocal benchmark.
    np.testing.assert_allclose(np.abs(got) ** 2, density, rtol=2e-5, atol=1e-13)


@pytest.mark.slow
@pytest.mark.parametrize("seed,count,upstream", [(29, 1, False), (47, 4, True)])
def test_native_complex_field_and_plane(seed, count, upstream):
    medium, segments = _silica_pass(_DEPTH, count, seed=seed)
    rows, histories = _slab_histories(segments, count, _DEPTH)
    [(order, betas, _)] = [h for h in histories if h[-1] == upstream]
    batch = {
        key: value[order[::-1]]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == rows.electron_id.shape
    }
    legs = _history_legs(rows, order, 2)
    index = complex(np.sqrt(medium.response.epsilon(2.0)))

    def reference(nx, ny):
        return _reciprocal_current_overlap(
            nx,
            ny,
            index=index,
            energy_eV=2.0,
            thickness=_DEPTH,
            legs=legs,
            vacuum_betas=betas,
            exit_upstream=upstream,
        )[1]

    def joint(nx, ny):
        return _field(batch, medium, nx, ny)

    axis = np.linspace(-0.6, 0.6, 9)
    # Reference alpha has three more digits. Check phase as well as intensity.
    np.testing.assert_allclose(
        joint(axis[:, None], axis), reference(axis[:, None], axis), rtol=1e-9, atol=1e-12
    )
    if not upstream:
        options = dict(energy_eV=2.0, distance_mm=0.012, nodes=96)
        flux, _ = _propagating_plane_flux(joint, **options)
        expected, _ = _propagating_plane_flux(reference, **options)
        np.testing.assert_allclose(flux, expected, rtol=1e-9, atol=1e-11 * np.max(abs(expected)))


def test_invalid_histories_and_modes_refused():
    row = _straight()
    medium = _medium(1.46)
    with pytest.raises(ValueError, match="propagating"):
        _field(row, medium, 1.0, 0.0)
    with pytest.raises(ValueError, match="bound band"):
        _field(row, medium, 0.0, 0.0, energy_eV=4.0)
    with pytest.raises(ValueError, match="continuous"):
        _field(row, medium, 0.0, 0.0, thickness_mm=0.024)
    with pytest.raises(ValueError, match="one primary"):
        _field(row | {"generation": np.ones(1)}, medium, 0.0, 0.0)
    with pytest.raises(ValueError, match="start times"):
        _field(row | {"t_start_ang": None}, medium, 0.0, 0.0)
    with pytest.raises(ValueError, match="terminal"):
        _field(row | {"event_kind": np.zeros(1)}, medium, 0.0, 0.0)


def test_normal_subthreshold_half_wave_film():
    # Independent half-wave calculation in cherenkov-joint-slab-field.md.
    # The bulk cone is absent, but the joint p field remains nonzero.
    energy = 2.0
    depth = 5 * HC_EV_ANG * 1e-7 / (12 * energy)
    kinetic = (1 / np.sqrt(1 - 0.5**2) - 1) * M_E_EV * 1e-3
    segments = _rows(
        [kinetic],
        [kinetic],
        depth * 1e7,
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
        t_start_ang=np.zeros(1),
    )
    expected = (
        np.sqrt(ALPHA_FS / (4 * np.pi**2 * energy)) * (5 / 96) * (1 + np.exp(5j * np.pi / 3)) / 1j
    )
    for subdivisions in (1, 8):
        got = _field(
            segments,
            _medium(np.sqrt(1.8)),
            0.6,
            0.0,
            thickness_mm=depth,
            subdivisions=subdivisions,
            energy_eV=energy,
        )
        np.testing.assert_allclose(got, [0, expected], rtol=1e-13, atol=1e-17)


@pytest.mark.slow
def test_native_clock_refinement_over_wide_aperture():
    medium, segments = _silica_pass(_DEPTH, 1, seed=29)
    # 400 mm square at 100 mm in the far-field slope convention.
    axis = np.linspace(-2, 2, 65)
    radius = np.sqrt(1 + axis[:, None] ** 2 + axis**2)
    yields = []
    for cells in (2, 4, 8):
        field = _field(segments, medium, axis[:, None] / radius, axis / radius, subdivisions=cells)
        density = np.sum(np.abs(field) ** 2, axis=-1) / radius**3
        yields.append(np.trapezoid(np.trapezoid(density, axis), axis))
    # Isolate clock error on the same angular mesh. The smooth-cell clock
    # interpolation should converge quadratically. Allow a factor of three.
    assert abs(yields[2] - yields[1]) < abs(yields[1] - yields[0]) / 3
    # 32 cells per row, same mesh. Reserve 1/100 of the 5% study target.
    np.testing.assert_allclose(yields, 0.07680776095830508, rtol=5e-4)


def test_internal_phase_matching_is_regular():
    # At the bulk pole g = 1/beta the forward cell integral is its length.
    # A finite film is regular there, even though infinite-track formulas
    # would contain a singular denominator.
    beta = 0.8
    kinetic = (1 / np.sqrt(1 - beta**2) - 1) * M_E_EV * 1e-3
    segments = _rows(
        [kinetic],
        [kinetic],
        _DEPTH * 1e7,
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
        t_start_ang=np.zeros(1),
    )
    nx = np.sqrt(1.5**2 - beta**-2)
    medium = _medium(1.5)
    field = _field(segments, medium, nx, 0.0, subdivisions=1)
    assert np.isfinite(field).all() and abs(field[1]) > 0
    np.testing.assert_allclose(
        _field(segments, medium, nx, 0.0, subdivisions=16), field, rtol=1e-12
    )


def test_accepted_joint_yield_against_refined_planar_stack():
    """Inclined crossing, weak loss, finite far-field rectangle at 2 eV."""
    segments = _straight()
    index = 1.46 + 1e-5j

    def accepted(nodes, *, stack):
        x = np.linspace(-1, -0.2, nodes)
        y = np.linspace(-0.4, 0.4, nodes)
        radius = np.sqrt(1 + x[:, None] ** 2 + y**2)
        nx, ny = x[:, None] / radius, y / radius
        if stack:
            density = planar_transition_radiation(
                2.0,
                np.stack((nx, ny, 1 / radius), axis=-1),
                _BETA * segments["v_hat"][0],
                [(index**2, _DEPTH * 1e7)],
            )
        else:
            field = _field(segments, _medium(index.real, index.imag), nx, ny)
            density = np.sum(np.abs(field) ** 2, axis=-1)
        return np.trapezoid(np.trapezoid(density / radius**3, y), x)

    # Resolve the independent integral to 1/1000 of the 5% study target.
    reference = accepted(129, stack=True)
    assert reference > 0
    assert accepted(65, stack=True) == pytest.approx(reference, rel=5e-5, abs=0)
    assert accepted(33, stack=False) == pytest.approx(reference, rel=5e-3, abs=0)
