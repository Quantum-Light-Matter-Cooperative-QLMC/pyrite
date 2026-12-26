"""First-pass ray accumulation on slab transport rows.

Validation: cherenkov-optical-escape
"""

import numpy as np
import pytest

from pyrite._planar_geometry import PlanarPose
from pyrite.materials.crystal import M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_field import _joint_slab_field
from pyrite.montecarlo.spectrum._cherenkov_slab_tracks import _slab_track_tally
from pyrite.montecarlo.spectrum.cherenkov_tracks import cherenkov_track_rows
from pyrite.montecarlo.transport import _simulate_trajectories
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM, EVENT_EXIT_TOP
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import (
    _propagating_plane_flux,
    _reciprocal_current_overlap,
)
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows

_GRID = np.array([1.5, 2.0, 3.0])


def _check_partition(tally):
    np.testing.assert_allclose(
        tally.upstream + tally.downstream + tally.absorbed + tally.retained,
        tally.source.photons_per_eV,
        rtol=2e-12,
        atol=1e-16,
    )


def test_threshold_split_and_bidirectional_first_pass():
    medium = _medium(1.46, kappa=1e-5)
    rows = _rows([245.0, 240.0], [170.0, 220.0], [1e6, 1e6], electron=[0, 0])
    rows["v_hat"][1, 2] = -1
    options = dict(
        n_incident=2,
        size_mm=(5.0, 5.0, 0.1),
        azimuth_samples=8,
        aperture=(PlanarPose((0.0, 0.0, 0.2)), (5.0, 5.0)),
    )
    coarse = _slab_track_tally(rows, medium, _GRID, path_samples=8, **options)
    fine = _slab_track_tally(rows, medium, _GRID, path_samples=32, **options)
    _check_partition(coarse)
    _check_partition(fine)
    for outcome in ("upstream", "downstream", "absorbed", "retained"):
        assert np.all(getattr(fine, outcome) > 0)
        np.testing.assert_allclose(getattr(coarse, outcome), getattr(fine, outcome), rtol=2e-3)
    np.testing.assert_allclose(fine.aperture, fine.downstream, rtol=1e-14)


def test_emitting_interval_checks_sidewall_before_path_samples():
    # The widest cone would hit the side on the first part of the row.
    # The narrowed midpoint cone fits even if it is the sole path sample.
    rows = _rows([245.0], [188.0], 1e6)
    with pytest.raises(ValueError, match="sidewall"):
        _slab_track_tally(
            rows,
            _medium(1.46),
            _GRID,
            n_incident=1,
            size_mm=(0.06, 1.0, 0.1),
            path_samples=1,
            azimuth_samples=1,
        )


def test_empty_emission_preserves_denominator_and_validates_aperture():
    options = dict(n_incident=2, size_mm=(5.0, 5.0, 0.1), path_samples=1, azimuth_samples=1)
    rows = _rows([100.0], [90.0], 1e6)
    tally = _slab_track_tally(rows, _medium(1.46), _GRID, **options)
    _check_partition(tally)
    np.testing.assert_array_equal(tally.source.photons_per_eV, 0)
    assert tally.aperture is None
    with pytest.raises(ValueError, match="downstream face"):
        _slab_track_tally(
            rows, _medium(1.46), _GRID, aperture=(PlanarPose((0.0, 0.0, 0.01)), (1, 1)), **options
        )


def _silica_pass(thickness_mm, n_incident, *, seed=11, energy_keV=230.0):
    medium = fused_silica_cherenkov_medium((1.5, 3.0))
    segments = _simulate_trajectories(
        E0_keV=energy_keV,
        Ne=n_incident,
        thickness_ang=thickness_mm * 1e7,
        composition=list(medium.transport_composition),
        seed=seed,
        crystal_width_mm=4.0,
        crystal_height_mm=4.0,
        energy_model="midpoint",
        radiative_model="uncoupled",
        elastic_model="sr",
        transport_precision="fp64",
    )
    assert segments["r_mid"].shape[0] > n_incident
    return medium, segments


@pytest.fixture(scope="module")
def short_silica_pass():
    return _silica_pass(0.001, 6)


def test_native_transport_tally_converges_and_adds_on_disjoint_histories(short_silica_pass):
    medium, segments = short_silica_pass
    options = dict(
        size_mm=(4.0, 4.0, 0.001), aperture=(PlanarPose((40.0, 0.0, 100.001)), (40.0, 64.0))
    )
    low = _slab_track_tally(
        segments, medium, _GRID, n_incident=6, path_samples=1, azimuth_samples=128, **options
    )
    fine_options = dict(path_samples=2, azimuth_samples=512, **options)
    high = _slab_track_tally(segments, medium, _GRID, n_incident=6, **fine_options)
    _check_partition(high)
    assert np.all((high.aperture > 0) & (high.aperture < high.downstream))
    np.testing.assert_allclose(low.aperture, high.aperture, rtol=0.025)
    for name in ("upstream", "downstream", "retained", "absorbed"):
        np.testing.assert_allclose(getattr(low, name), getattr(high, name), rtol=1e-6, atol=1e-16)

    electron = segments["electron_id"]
    batches = []
    for mask in (electron < 3, electron >= 3):
        batch = {
            key: value[mask]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == mask.shape
        }
        batches.append(_slab_track_tally(batch, medium, _GRID, n_incident=3, **fine_options))
    for name in ("downstream", "retained", "aperture"):
        first, second = (getattr(batch, name) for batch in batches)
        np.testing.assert_allclose((first + second) / 2, getattr(high, name), rtol=2e-14)


def _history_legs(rows, order, subdivisions):
    """Clock-integrated legs for a continuous linear-gamma transport history."""
    ct = 0.0
    legs = []
    fractions = np.linspace(0, 1, subdivisions + 1)
    for r in order:
        length = rows.length_ang[r] * (1e-7 / subdivisions)
        direction = rows.direction[r]
        kinetic = rows.kinetic_start_keV[r] + fractions * (
            rows.kinetic_end_keV[r] - rows.kinetic_start_keV[r]
        )
        gamma = 1 + kinetic * (1e3 / M_E_EV)
        momentum = np.sqrt(gamma**2 - 1)
        # Integral of 1/beta over a linear gamma interval divided by its
        # width equals (g0+g1)/(p0+p1), even for constant gamma.
        delta_ct = length * (gamma[:-1] + gamma[1:]) / (momentum[:-1] + momentum[1:])
        for sub in range(subdivisions):
            ct += delta_ct[sub]
            end = rows.start_ang[r] * 1e-7 + (sub + 1) * length * direction
            legs.append((direction, end, ct, length, delta_ct[sub]))
    return legs


def _slab_histories(segments, n_incident, thickness):
    rows = cherenkov_track_rows(segments)
    ends = rows.start_ang + rows.length_ang[:, None] * rows.direction
    histories = []
    for primary in range(n_incident):
        order = np.flatnonzero(rows.electron_id == primary)
        order = order[np.argsort(segments["t_start_ang"][order])]
        exit_event = segments["event_kind"][order[-1]]
        assert exit_event in (EVENT_EXIT_BOTTOM, EVENT_EXIT_TOP)
        exit_upstream = exit_event == EVENT_EXIT_TOP
        assert rows.start_ang[order[0], 2] == pytest.approx(0, abs=1e-9)
        exit_z = 0.0 if exit_upstream else thickness * 1e7
        assert ends[order[-1], 2] == pytest.approx(exit_z, abs=1e-9)
        np.testing.assert_allclose(rows.start_ang[order[1:]], ends[order[:-1]], atol=1e-9)
        endpoint_keV = [rows.kinetic_start_keV[order[0]], rows.kinetic_end_keV[order[-1]]]
        betas = np.sqrt(1 - (1 + np.asarray(endpoint_keV) * 1e3 / M_E_EV) ** -2)
        histories.append((order, betas, exit_upstream))
    return rows, histories


def _aperture_fields(rows, histories, medium, thickness, slopes, energies, *, nodes, subdivisions):
    xlo, xhi, ylo, yhi = slopes
    x = np.linspace(xlo, xhi, nodes)[:, None]
    y = np.linspace(ylo, yhi, nodes)[None, :]
    radius = np.sqrt(1 + x**2 + y**2)
    nx, ny = x / radius, y / radius
    clocked = [
        (_history_legs(rows, order, subdivisions), betas, exit_upstream)
        for order, betas, exit_upstream in histories
    ]
    field = np.empty((len(energies), len(histories), 2))
    indices = np.sqrt(medium.response.epsilon(energies))
    for j, (energy, index) in enumerate(zip(energies, indices, strict=True)):
        for i, (legs, betas, exit_upstream) in enumerate(clocked):
            amplitudes = _reciprocal_current_overlap(
                nx,
                ny,
                index=index,
                energy_eV=energy,
                thickness=thickness,
                legs=legs,
                vacuum_betas=betas,
                exit_upstream=exit_upstream,
            )
            density = np.sum(np.abs(amplitudes) ** 2, axis=-1) / radius**3
            field[j, i] = np.trapezoid(np.trapezoid(density, y.ravel(), axis=-1), x.ravel())
    return field


@pytest.mark.parametrize(
    ("thickness", "slopes", "expected_ratios"),
    [
        pytest.param(
            0.001, (0.2, 0.6, -0.32, 0.32), (8.869, 8.369), marks=pytest.mark.slow, id="thin-offset"
        ),
        pytest.param(0.001, (-1.0, 1.0, -1.0, 1.0), (2.396, 3.438), id="thin-wide"),
        pytest.param(0.020, (0.2, 0.6, -0.32, 0.32), (1.106, 1.115), id="thick-offset"),
        pytest.param(0.020, (-1.0, 1.0, -1.0, 1.0), (1.043, 1.075), id="thick-wide"),
    ],
)
def test_native_local_cones_against_reciprocal_far_field(
    thickness, slopes, expected_ratios, record_property
):
    n_incident = 2
    medium, segments = _silica_pass(thickness, n_incident)
    rows, histories = _slab_histories(segments, n_incident, thickness)
    xlo, xhi, ylo, yhi = slopes
    energy, distance = 2.0, 100.0
    center = (distance * (xlo + xhi) / 2, distance * (ylo + yhi) / 2, distance + thickness)
    aperture = PlanarPose(center), (distance * (xhi - xlo), distance * (yhi - ylo))
    ray = []
    for samples in (512, 2048):
        tally = _slab_track_tally(
            segments,
            medium,
            _GRID,
            n_incident=n_incident,
            size_mm=(4.0, 4.0, thickness),
            path_samples=2,
            azimuth_samples=samples,
            aperture=aperture,
        )
        ray.append(tally.aperture[1])

    # The in-slab offsets subtend negligible angles compared to the
    # far-field aperture widths.
    field = [
        _aperture_fields(
            rows,
            histories,
            medium,
            thickness,
            slopes,
            np.array([energy]),
            nodes=nodes,
            subdivisions=subdivisions,
        )[0].mean(axis=0)
        for nodes, subdivisions in ((65, 1), (129, 2))
    ]
    assert ray[0] == pytest.approx(ray[1], rel=0.01)
    np.testing.assert_allclose(field[0], field[1], rtol=3e-4)
    record_property("rays_photons_per_eV_primary", float(ray[-1]))
    direct, complete = field[-1]
    record_property("direct_photons_per_eV_primary", float(direct))
    record_property("complete_photons_per_eV_primary", float(complete))
    # The 1% regression tolerance allows for numerical aperture sampling.
    np.testing.assert_allclose(ray[-1] / field[-1], expected_ratios, rtol=0.01)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("thickness", "n_incident", "seed", "half_span", "field_tolerance", "expected_ratios"),
    [
        pytest.param(0.020, 2, 11, 1.0, 3e-4, (1.0392, 1.0666), id="20um-seed11"),
        pytest.param(0.025, 4, 29, 2.0, 5e-3, (1.0325, 1.0575), id="25um-seed29"),
    ],
)
def test_native_wide_aperture_against_reciprocal_field_over_optical_band(
    thickness, n_incident, seed, half_span, field_tolerance, expected_ratios, record_property
):
    medium, segments = _silica_pass(thickness, n_incident, seed=seed)
    rows, histories = _slab_histories(segments, n_incident, thickness)
    assert all(not upstream for _, _, upstream in histories)
    width = 200 * half_span
    aperture = PlanarPose((0.0, 0.0, 100.0 + thickness)), (width, width)
    slopes = (-half_span, half_span, -half_span, half_span)
    bands = []
    for count, nodes, subdivisions, azimuth_samples in ((17, 49, 1, 256), (33, 73, 2, 1024)):
        energies = np.linspace(*medium.band_eV, count)
        tally = _slab_track_tally(
            segments,
            medium,
            energies,
            n_incident=n_incident,
            size_mm=(4.0, 4.0, thickness),
            path_samples=2,
            azimuth_samples=azimuth_samples,
            aperture=aperture,
        )
        fields = _aperture_fields(
            rows,
            histories,
            medium,
            thickness,
            slopes,
            energies,
            nodes=nodes,
            subdivisions=subdivisions,
        )
        densities = np.column_stack((tally.aperture, fields.mean(axis=1)))
        bands.append(np.trapezoid(densities, energies, axis=0))
    np.testing.assert_allclose(*bands, rtol=field_tolerance, atol=0)
    rays, direct, complete = bands[-1]
    record_property("band_rays_photons_per_primary", float(rays))
    record_property("band_direct_photons_per_primary", float(direct))
    record_property("band_complete_photons_per_primary", float(complete))
    # The direct field agrees at 5%, while the full crossing exceeds that bias.
    np.testing.assert_allclose(rays / bands[-1][1:], expected_ratios, atol=5e-4, rtol=0)


def _rectangle_photons(field, energy, distance, nodes, bounds, *, padding=2):
    """Integrate signed plane flux over a rectangle in mm, including fractional pixels."""
    flux, spacing = _propagating_plane_flux(
        field, energy_eV=energy, distance_mm=distance, nodes=nodes, padding=padding
    )
    axis = (np.arange(len(flux)) - len(flux) // 2) * spacing
    low, high = axis - spacing / 2, axis + spacing / 2
    xlo, xhi, ylo, yhi = bounds
    if not (low[0] <= xlo < xhi <= high[-1] and low[0] <= ylo < yhi <= high[-1]):
        raise ValueError("aperture outside sampled plane")
    width_x = np.maximum(0, np.minimum(xhi, high) - np.maximum(xlo, low))
    width_y = np.maximum(0, np.minimum(yhi, high) - np.maximum(ylo, low))
    return width_x @ flux @ width_y


@pytest.mark.slow
def test_native_history_against_finite_plane_propagating_field(record_property):
    thickness, distance, energy = 0.025, 0.012, 2.0
    medium, segments = _silica_pass(thickness, 1, seed=29)
    rows, [(order, betas, exit_upstream)] = _slab_histories(segments, 1, thickness)
    assert not exit_upstream
    legs = _history_legs(rows, order, 2)
    index = complex(np.sqrt(medium.response.epsilon(energy)))
    xlo, xhi, ylo, yhi = 0.004, 0.024, -0.020, 0.020
    aperture = PlanarPose(((xlo + xhi) / 2, 0, thickness + distance)), (xhi - xlo, yhi - ylo)

    def complete(nx, ny):
        return _reciprocal_current_overlap(
            nx,
            ny,
            index=index,
            energy_eV=energy,
            thickness=thickness,
            legs=legs,
            vacuum_betas=betas,
        )[1]

    # Validation: cherenkov-joint-slab-field. Compare the joint scorer
    # on a coarser angular mesh to both refined reciprocal calculations.
    def joint(nx, ny):
        return _joint_slab_field(
            segments, medium, nx, ny, energy_eV=energy, thickness_mm=thickness, subdivisions=2
        )

    collected = []
    for nodes, field in ((256, joint), (384, complete), (576, complete)):
        collected.append(_rectangle_photons(field, energy, distance, nodes, (xlo, xhi, ylo, yhi)))
    assert collected[1] == pytest.approx(collected[2], rel=5e-4)
    record_property("joint_plane_photons_per_eV", float(collected[0]))
    record_property("reference_plane_photons_per_eV", float(collected[-1]))
    # Reserve one tenth of the 5% target for this mesh comparison alone.
    assert collected[0] == pytest.approx(collected[-1], rel=0.005)

    # Replacing the plane with the matching solid angle at the exit origin
    # neglects transverse source extent and phase evolution.
    slopes = (xlo / distance, xhi / distance, ylo / distance, yhi / distance)
    far = [
        _aperture_fields(
            rows,
            [(order, betas, exit_upstream)],
            medium,
            thickness,
            slopes,
            np.array([energy]),
            nodes=n,
            subdivisions=2,
        )[0, 0, 1]
        for n in (97, 145)
    ]
    assert far[0] == pytest.approx(far[1], rel=0.005)
    record_property("far_to_plane_ratio", float(far[-1] / collected[-1]))
    assert abs(far[-1] / collected[-1] - 1) > 0.05

    rays = []
    for path_samples, azimuth_samples in ((2, 2048), (4, 4096)):
        tally = _slab_track_tally(
            segments,
            medium,
            np.array([1.999, energy]),
            n_incident=1,
            size_mm=(4.0, 4.0, thickness),
            path_samples=path_samples,
            azimuth_samples=azimuth_samples,
            aperture=aperture,
        )
        rays.append(tally.aperture[-1])
    assert rays[0] == pytest.approx(rays[1], rel=0.004)
    record_property(
        "finite_plane_rays_to_complete_propagating_ratio", float(rays[-1] / collected[-1])
    )
    assert rays[-1] / collected[-1] == pytest.approx(1.051, abs=0.004)


def test_native_upstream_exit_has_downstream_field_when_local_cone_is_refused():
    thickness = 0.025
    medium, segments = _silica_pass(thickness, 4, seed=47)
    rows, histories = _slab_histories(segments, 4, thickness)
    returning = [history for history in histories if history[-1]]
    assert len(returning) == 1
    order, _, _ = returning[0]
    batch = {
        key: value[order]
        for key, value in segments.items()
        if getattr(value, "shape", ())[:1] == rows.electron_id.shape
    }
    with pytest.raises(ValueError, match="grazes the slab plane or can reach a sidewall"):
        _slab_track_tally(
            batch,
            medium,
            _GRID,
            n_incident=1,
            size_mm=(4.0, 4.0, thickness),
            path_samples=2,
            azimuth_samples=32,
        )
    fields = [
        _aperture_fields(
            rows,
            returning,
            medium,
            thickness,
            (-2.0, 2.0, -2.0, 2.0),
            np.array([2.0]),
            nodes=nodes,
            subdivisions=subdivisions,
        )[0, 0]
        for nodes, subdivisions in ((65, 1), (129, 2))
    ]
    # Keep the field quadrature error below one tenth of the study target.
    np.testing.assert_allclose(*fields, rtol=0.005)
    np.testing.assert_allclose(fields[-1], (0.01355, 0.01214), rtol=0.005)
