"""Track-integrated Frank--Tamm Cherenkov source (#692 stage 2).

Validation: cherenkov-track-integration
"""

from __future__ import annotations

import numpy as np
import pytest

from pyrite.materials.crystal import M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum.cherenkov import (
    FRANK_TAMM_PER_EV_M,
    ChargedPassage,
    frank_tamm_yield,
    gated_refractive_index,
)
from pyrite.montecarlo.spectrum.cherenkov_tracks import (
    CHERENKOV_TRACK_MODEL,
    cherenkov_track_rows,
    cherenkov_track_source,
    row_cherenkov_yield,
)
from pyrite.montecarlo.transport.events import (
    EVENT_CUTOFF,
    EVENT_ELASTIC,
    EVENT_GROOVE_SURFACE,
)

BAND = (1.5, 3.5)
GRID = np.linspace(*BAND, 21)


@pytest.fixture(scope="module")
def medium():
    return fused_silica_cherenkov_medium(BAND)


@pytest.fixture(scope="module")
def index(medium):
    return gated_refractive_index(GRID, medium.response)


def _beta(kinetic_eV):
    gamma = 1.0 + np.asarray(kinetic_eV, dtype=float) / M_E_EV
    return np.sqrt(1.0 - 1.0 / gamma**2)


def _rows(start_keV, end_keV, length_ang, *, electron=None, layer=None, **extra):
    """Synthetic midpoint rows along +z, one flight per row."""
    start = np.asarray(start_keV, dtype=float)
    count = start.size
    length = np.broadcast_to(np.asarray(length_ang, dtype=float), (count,)).copy()
    rows = {
        "r_mid": np.column_stack([np.zeros(count), np.zeros(count), 0.5 * length]),
        "v_hat": np.tile([0.0, 0.0, 1.0], (count, 1)),
        "L_ang": length,
        "E_start_keV": start,
        "E_end_keV": np.asarray(end_keV, dtype=float),
        "electron_id": np.arange(count) if electron is None else np.asarray(electron),
        "layer": np.zeros(count, dtype=np.int64) if layer is None else np.asarray(layer),
        "event_kind": np.full(count, EVENT_ELASTIC, dtype=np.int8),
    }
    rows.update(extra)
    return rows


def _quadrature(start_eV, end_eV, length_m, n, points=400_001):
    s = np.linspace(0.0, length_m, points)
    beta = _beta(start_eV + (end_eV - start_eV) * s / length_m)
    integrand = np.clip(1.0 - 1.0 / (beta[:, None] * n[None, :]) ** 2, 0.0, None)
    return FRANK_TAMM_PER_EV_M * np.trapezoid(integrand, s, axis=0)


def test_constant_speed_row_is_frank_tamm_times_length(medium, index):
    beta = 0.9
    kinetic = M_E_EV * (1.0 / np.sqrt(1.0 - beta**2) - 1.0)
    got = row_cherenkov_yield([kinetic], [kinetic], [2e-4], [-1], index)[0]
    want = frank_tamm_yield(
        ChargedPassage(beta=beta, path_length_m=2e-4), GRID, medium.response
    ).photons_per_eV()
    np.testing.assert_allclose(got, want, rtol=1e-12)


@pytest.mark.parametrize(
    ("start_keV", "end_keV"),
    [(1000.0, 150.0), (400.0, 190.0), (188.0, 180.0), (220.0, 219.999)],
)
def test_closed_form_matches_quadrature_across_dispersive_threshold(index, start_keV, end_keV):
    got = row_cherenkov_yield([start_keV * 1e3], [end_keV * 1e3], [1e-4], [1], index)[0]
    want = _quadrature(start_keV * 1e3, end_keV * 1e3, 1e-4, index)
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-12 * want.max())
    if start_keV == 188.0:  # the threshold crosses the band inside this row
        assert 0 < np.count_nonzero(got) < got.size


def test_split_rows_and_batches_add_exactly(medium):
    rng = np.random.default_rng(5)
    cuts = np.sort(np.r_[0.0, rng.uniform(size=9), 1.0])
    energy = 900.0 + (170.0 - 900.0) * cuts
    whole = cherenkov_track_source(_rows([900.0], [170.0], 5e5), medium, GRID, n_incident=1)
    split_rows = _rows(energy[:-1], energy[1:], np.diff(cuts) * 5e5, electron=np.zeros(10, int))
    split = cherenkov_track_source(split_rows, medium, GRID, n_incident=1)
    np.testing.assert_allclose(split.photons_per_eV_sum, whole.photons_per_eV_sum, rtol=1e-12)
    order = rng.permutation(10)
    shuffled = cherenkov_track_source(
        {k: v[order] for k, v in split_rows.items()}, medium, GRID, n_incident=1
    )
    np.testing.assert_allclose(shuffled.photons_per_eV_sum, split.photons_per_eV_sum, rtol=1e-12)

    rows = _rows([800.0, 600.0, 300.0], [500.0, 250.0, 100.0], 2e5)
    full = cherenkov_track_source(rows, medium, GRID, n_incident=5)
    halves = [
        cherenkov_track_source({k: v[part] for k, v in rows.items()}, medium, GRID, n_incident=m)
        for part, m in ((slice(0, 1), 2), (slice(1, 3), 3))
    ]
    merged = halves[0].combine(halves[1])
    assert merged.n_incident == 5
    np.testing.assert_allclose(merged.photons_per_eV, full.photons_per_eV, rtol=1e-12)
    assert merged.soft_loss_eV_sum == pytest.approx(full.soft_loss_eV_sum)


def test_limits_zero_length_subthreshold_other_layer_and_vacuum(medium, index):
    rows = _rows(
        [800.0, 150.0, 800.0, 800.0],
        [700.0, 100.0, 700.0, 700.0],
        [0.0, 1e5, 1e5, 1e5],
        layer=np.array([0, 0, 1, 0]),
    )
    yields = row_cherenkov_yield(
        rows["E_start_keV"] * 1e3, rows["E_end_keV"] * 1e3, rows["L_ang"] * 1e-10, [-1] * 4, index
    )
    assert not yields[:2].any()  # zero length; below every threshold in the band
    source = cherenkov_track_source(rows, medium, GRID, n_incident=4)
    assert source.n_rows == 3  # the layer-1 row is not in this medium
    assert source.n_radiating_rows == 1
    np.testing.assert_allclose(source.photons_per_eV_sum, yields[3], rtol=1e-12)
    vacuum = row_cherenkov_yield([1e9], [1e9], [1.0], [-1], np.ones(3))
    assert not vacuum.any()


def test_normalization_keeps_zero_yield_primaries_and_charge(medium):
    rows = _rows(
        [800.0, 800.0],
        [600.0, 600.0],
        1e5,
        electron=np.array([0, 0]),
        track_id=np.array([0, 7]),
        generation=np.array([0, 1]),
        secondary_tracks={"track_id": np.array([0, 7]), "launch_kind": np.array([0, 3])},
    )
    one = cherenkov_track_source(_rows([800.0], [600.0], 1e5), medium, GRID, n_incident=1)
    both = cherenkov_track_source(rows, medium, GRID, n_incident=4)
    assert cherenkov_track_rows(rows).charge.tolist() == [-1, 1]
    np.testing.assert_allclose(both.photons_per_eV_sum, 2 * one.photons_per_eV_sum, rtol=1e-12)
    np.testing.assert_allclose(both.primary_photons_per_eV_sum, one.photons_per_eV_sum)
    np.testing.assert_allclose(both.photons_per_eV, one.photons_per_eV_sum / 2.0)
    assert both.model == CHERENKOV_TRACK_MODEL
    assert both.medium_digest == medium.digest


def test_energy_budget_matches_band_integral(medium, index):
    rows = _rows([900.0], [200.0], 4e6)
    source = cherenkov_track_source(rows, medium, GRID, n_incident=1)
    assert source.emitted_energy_eV_sum == pytest.approx(
        np.trapezoid(source.photons_per_eV_sum * GRID, GRID)
    )
    assert source.soft_loss_eV_sum == pytest.approx(700e3)
    assert 0.0 < source.energy_fraction < 1e-2
    assert source.min_radiating_kinetic_eV >= 200e3


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"E_end_keV": None}, "midpoint rows"),
        ({"event_kind": np.array([EVENT_GROOVE_SURFACE], dtype=np.int8)}, "grooved"),
        ({"vacuum_elec_id": np.array([0])}, "grooved"),
        ({"channeling_zone": np.array([True])}, "channeling-zone"),
        ({"E_end_keV": np.array([900.0])}, "nonincreasing"),
        ({"L_ang": np.array([-1.0])}, "nonnegative"),
    ],
)
def test_unsupported_rows_are_refused(medium, change, message):
    rows = _rows([800.0], [700.0], 1e5)
    rows.update(change)
    with pytest.raises(ValueError, match=message):
        cherenkov_track_source(rows, medium, GRID, n_incident=1)


def test_grid_population_and_validity_gates(medium):
    rows = _rows([800.0, 800.0], [700.0, 700.0], 1e5)
    with pytest.raises(ValueError, match="outside the bound band"):
        cherenkov_track_source(rows, medium, np.linspace(1.0, 3.0, 5), n_incident=2)
    with pytest.raises(ValueError, match="strictly increasing"):
        cherenkov_track_source(rows, medium, GRID[::-1], n_incident=2)
    with pytest.raises(ValueError, match="smaller than the number"):
        cherenkov_track_source(rows, medium, GRID, n_incident=1)
    with pytest.raises(ValueError, match="feedback"):
        cherenkov_track_source(rows, medium, GRID, n_incident=2, max_energy_fraction=1e-6)
    with pytest.raises(ValueError, match="recoil"):
        cherenkov_track_source(rows, medium, GRID, n_incident=2, max_recoil_fraction=1e-6)
    lossless = _rows([800.0], [800.0], 1e5)  # emission with no soft loss to compare
    with pytest.raises(ValueError, match="feedback"):
        cherenkov_track_source(lossless, medium, GRID, n_incident=1)
    cutoff = _rows([150.0], [150.0], 1e5, event_kind=np.array([EVENT_CUTOFF], dtype=np.int8))
    assert cherenkov_track_source(cutoff, medium, GRID, n_incident=1).energy_fraction == 0.0


@pytest.fixture(scope="module")
def stopping_rows(medium):
    from pyrite.montecarlo.transport import _simulate_trajectories

    return _simulate_trajectories(
        E0_keV=400.0,
        Ne=6,
        thickness_ang=1e7,
        composition=list(medium.transport_composition),
        seed=11,
        energy_model="midpoint",
        E_cut_keV=50.0,
        radiative_model="uncoupled",
    )


def _csda_photons(medium, start_keV, end_keV, points=20_001):
    """Photons over the band of one history slowing from start to end: int Y(T)/|S(T)| dT."""
    from pyrite.montecarlo.transport import spliced_stopping_keV_per_ang

    kinetic = np.linspace(end_keV, start_keV, points)
    stopping = -np.asarray(
        spliced_stopping_keV_per_ang(list(medium.transport_composition), kinetic)
    )
    per_m = np.array(
        [
            np.trapezoid(
                frank_tamm_yield(ChargedPassage(beta=b), GRID, medium.response).yield_per_m_per_eV,
                GRID,
            )
            for b in _beta(kinetic * 1e3)
        ]
    )
    return np.trapezoid(per_m * 1e-10 / stopping, kinetic)


def test_stopped_transported_histories_match_csda_track_integral(medium, stopping_rows):
    """A history that stops by continuous loss radiates int Y(T)/S(T) dT.

    Multiple scattering changes direction, not the path length per unit
    energy loss, so every fully stopped history in a thick slab carries the
    same CSDA yield; backscattered or transmitted histories leave early.
    """
    from pyrite.montecarlo.transport.events import (
        EVENT_EXIT_BOTTOM,
        EVENT_EXIT_SIDE,
        EVENT_EXIT_TOP,
    )

    kind, electron = stopping_rows["event_kind"], stopping_rows["electron_id"]
    exited = np.isin(kind, [EVENT_EXIT_TOP, EVENT_EXIT_BOTTOM, EVENT_EXIT_SIDE])
    stopped = np.setdiff1d(electron[kind == EVENT_CUTOFF], electron[exited])
    assert stopped.size >= 3
    keep = np.isin(electron, stopped)
    rows = {
        k: v[keep] for k, v in stopping_rows.items() if getattr(v, "shape", ())[:1] == keep.shape
    }
    source = cherenkov_track_source(rows, medium, GRID, n_incident=stopped.size)
    assert source.n_radiating_rows > 100
    got = np.trapezoid(source.photons_per_eV, GRID)
    assert got == pytest.approx(_csda_photons(medium, 400.0, 50.0), rel=1e-4)
    everyone = cherenkov_track_source(stopping_rows, medium, GRID, n_incident=6)
    assert np.all(everyone.photons_per_eV_sum >= source.photons_per_eV_sum)


def test_long_lossy_flights_converge_under_subdivision(medium):
    """Linear-gamma rows converge as stored flights resolve the E(s) curvature.

    ``subdivide_flights`` re-integrates the transport stopping along fixed
    geometry, so only the in-row energy profile changes. Two 0.3 mm flights
    lose most of a 600 keV electron's energy and cross the threshold.
    """
    from pyrite.montecarlo.spectrum import subdivide_flights

    composition = list(medium.transport_composition)
    flights = _rows(
        [600.0, 330.0],
        [600.0, 330.0],
        3e6,
        electron=np.array([0, 0]),
        flight_id=np.array([0, 1]),
        substep_id=np.zeros(2, dtype=np.int64),
        t_start_ang=np.zeros(2),
        E_keV=np.array([600.0, 330.0]),
        t_ang=np.zeros(2),
        t0_ang=np.zeros(2),
        elec_id=np.array([0, 0]),
    )
    flights["r_mid"][1, 2] += 3e6
    totals = []
    for frac in (0.0, 0.05, 0.01, 0.001):
        rows, _ = subdivide_flights(flights, composition=composition, max_dE_frac=frac)
        source = cherenkov_track_source(rows, medium, GRID, n_incident=1)
        totals.append(np.trapezoid(source.photons_per_eV, GRID))
    errors = np.abs(np.array(totals[:-1]) - totals[-1]) / totals[-1]
    assert errors[0] > 1e-3  # unrefined flights are visibly too coarse
    assert np.all(np.diff(errors) < 0.0)
    assert errors[-1] < 1e-3
