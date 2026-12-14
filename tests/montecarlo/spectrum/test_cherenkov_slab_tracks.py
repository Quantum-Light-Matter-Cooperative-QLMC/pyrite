"""First-pass ray accumulation on slab transport rows.

Validation: cherenkov-optical-escape
"""

import numpy as np
import pytest

from pyrite._planar_geometry import PlanarPose
from pyrite.materials.crystal import M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_slab_tracks import _slab_track_tally
from pyrite.montecarlo.spectrum.cherenkov_tracks import cherenkov_track_rows
from pyrite.montecarlo.transport import _simulate_trajectories
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_reciprocity import _reciprocal_current_overlap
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


def _silica_pass(thickness_mm, n_incident):
    medium = fused_silica_cherenkov_medium((1.5, 3.0))
    segments = _simulate_trajectories(
        E0_keV=230.0,
        Ne=n_incident,
        thickness_ang=thickness_mm * 1e7,
        composition=list(medium.transport_composition),
        seed=11,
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


def _crossing_histories(segments, n_incident, thickness):
    rows = cherenkov_track_rows(segments)
    ends = rows.start_ang + rows.length_ang[:, None] * rows.direction
    histories = []
    for primary in range(n_incident):
        order = np.flatnonzero(rows.electron_id == primary)
        order = order[np.argsort(segments["t_start_ang"][order])]
        assert segments["event_kind"][order[-1]] == EVENT_EXIT_BOTTOM
        assert rows.start_ang[order[0], 2] == pytest.approx(0, abs=1e-9)
        assert ends[order[-1], 2] == pytest.approx(thickness * 1e7)
        np.testing.assert_allclose(rows.start_ang[order[1:]], ends[order[:-1]], atol=1e-9)
        endpoint_keV = [rows.kinetic_start_keV[order[0]], rows.kinetic_end_keV[order[-1]]]
        betas = np.sqrt(1 - (1 + np.asarray(endpoint_keV) * 1e3 / M_E_EV) ** -2)
        histories.append((order, betas))
    return rows, histories


def _aperture_fields(rows, histories, medium, thickness, slopes, energies, *, nodes, subdivisions):
    xlo, xhi, ylo, yhi = slopes
    x = np.linspace(xlo, xhi, nodes)[:, None]
    y = np.linspace(ylo, yhi, nodes)[None, :]
    radius = np.sqrt(1 + x**2 + y**2)
    nx, ny = x / radius, y / radius
    clocked = [(_history_legs(rows, order, subdivisions), betas) for order, betas in histories]
    field = np.empty((len(energies), len(histories), 2))
    indices = np.sqrt(medium.response.epsilon(energies))
    for j, (energy, index) in enumerate(zip(energies, indices, strict=True)):
        for i, (legs, betas) in enumerate(clocked):
            amplitudes = _reciprocal_current_overlap(
                nx,
                ny,
                index=index,
                energy_eV=energy,
                thickness=thickness,
                legs=legs,
                vacuum_betas=betas,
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
    rows, histories = _crossing_histories(segments, n_incident, thickness)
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
    record_property("rays_photons_per_eV_primary", ray[-1])
    direct, complete = field[-1]
    record_property("direct_photons_per_eV_primary", direct)
    record_property("complete_photons_per_eV_primary", complete)
    # The 1% regression tolerance allows for numerical aperture sampling.
    np.testing.assert_allclose(ray[-1] / field[-1], expected_ratios, rtol=0.01)


@pytest.mark.slow
def test_native_wide_aperture_against_reciprocal_field_over_optical_band(record_property):
    thickness, n_incident = 0.020, 2
    medium, segments = _silica_pass(thickness, n_incident)
    rows, histories = _crossing_histories(segments, n_incident, thickness)
    aperture = PlanarPose((0.0, 0.0, 100.0 + thickness)), (200.0, 200.0)
    slopes = (-1.0, 1.0, -1.0, 1.0)
    bands = []
    for count, nodes, subdivisions, azimuth_samples in ((17, 49, 1, 256), (33, 65, 2, 1024)):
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
    np.testing.assert_allclose(*bands, rtol=3e-4, atol=0)
    rays, direct, complete = bands[-1]
    record_property("band_rays_photons_per_primary", rays)
    record_property("band_direct_photons_per_primary", direct)
    record_property("band_complete_photons_per_primary", complete)
    # The direct field agrees at 5%, while the full crossing exceeds that bias.
    np.testing.assert_allclose(rays / bands[-1][1:], (1.0392, 1.0666), atol=5e-4, rtol=0)
