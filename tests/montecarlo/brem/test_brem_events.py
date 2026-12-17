"""Post-transport hard-photon scoring uses the conditional BremsLib DDCS.

Validation: bremslib-radiative-event-spectrum
"""

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite._grid_semantics import node_bin_edges_and_widths
from pyrite.montecarlo.groove import blazed_groove_spec
from pyrite.montecarlo.spectrum import brem_events
from pyrite.montecarlo.spectrum.brem_bremslib import (
    bremslib_segment_state,
    evaluate_bremslib,
    evaluate_bremslib_rows,
    prepare_bremslib_table,
    stage_bremslib_table,
)
from pyrite.montecarlo.transport.events import (
    EVENT_CUTOFF,
    EVENT_ELASTIC,
    EVENT_HARD_RADIATIVE,
    check_segment_event_contract,
)
from tests.helpers.bremslib import faint_tip_bremslib_arrays, synthetic_bremslib_arrays


@pytest.fixture
def table():
    return prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=6)


def _segments():
    return {
        "event_kind": np.array([EVENT_HARD_RADIATIVE, EVENT_ELASTIC]),
        "hard_radiative_k_eV": np.array([20_000.0, 0.0]),
        "hard_radiative_Z": np.array([6, 0], dtype=np.int16),
        "E_end_keV": np.array([50.0, 30.0]),
        "r_mid": np.array([[0.0, 0.0, 50.0], [0.0, 0.0, 60.0]]),
        "v_hat": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        "L_ang": np.array([10.0, 10.0]),
        "electron_id": np.array([0, 0]),
        "Ne": 1,
        "thickness_ang": 100.0,
    }


def test_host_bremslib_coverage_does_not_use_selected_device_namespace(monkeypatch, table):
    from pyrite._physics_fallback import PhysicsFallbackWarning, collect_physics_fallbacks
    from pyrite.montecarlo.spectrum import brem_bremslib

    monkeypatch.setattr(brem_bremslib, "xp", object())
    composition = [("C", 0.1)]
    energies = np.array([50.0])
    with collect_physics_fallbacks() as audit:
        _, covered = brem_bremslib.stage_bremslib_elements(
            composition, {"C": table}, energies, array_module=np
        )
    assert covered == {"C": True} and not audit.events()
    with collect_physics_fallbacks(), pytest.raises(PhysicsFallbackWarning, match="no BremsLib"):
        brem_bremslib.stage_bremslib_elements(composition, {}, energies, array_module=np)


def test_hard_event_spectrum_uses_conditional_angle_without_reweighting_rate(monkeypatch, table):
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )
    grid = np.array([10_000.0, 20_000.0, 30_000.0])
    got = brem_events.mc_hard_brem_event_spectrum(
        _segments(),
        grid,
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        element="C",
        n_atoms_per_ang3=0.1,
        n_hat=[0.0, 0.0, 1.0],
    )
    staged = stage_bremslib_table(table)
    sdcs = evaluate_bremslib(staged, bremslib_segment_state(staged, [50.0]), [20_000.0])[0, 0]
    ddcs = evaluate_bremslib(staged, bremslib_segment_state(staged, [50.0], [1.0]), [20_000.0])[
        0, 0
    ]
    np.testing.assert_allclose(got, [0.0, ddcs / sdcs / 10_000.0, 0.0])


def test_hard_event_escape_uses_groove_and_recovers_flat_limit(monkeypatch, table):
    mu = 0.05  # Ang^-1, chosen to make the transport-independent path difference visible.
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.full_like(energy, mu)
    )
    tilt = np.pi / 4
    segments = _segments()
    grid = [10_000.0, 20_000.0, 30_000.0]
    kwargs = dict(
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        composition=[("C", 0.1)],
        n_hat=[np.cos(tilt), 0.0, -np.sin(tilt)],
    )
    flat = brem_events.mc_hard_brem_event_spectrum(segments, grid, **kwargs)
    assert flat[1] > 0
    groove = blazed_groove_spec(100.0, np.pi / 2, tilt, np.pi)
    got = brem_events.mc_hard_brem_event_spectrum(segments, grid, groove=groove, **kwargs)
    # From (0, 0, 55), the first working facet hit is x=z at z=27.5 Ang.
    expected = flat * np.exp(mu * 27.5 / np.sin(tilt))
    np.testing.assert_allclose(got, expected, rtol=1e-6)

    tiny = blazed_groove_spec(1e-7, np.pi / 2, tilt, np.pi)
    np.testing.assert_allclose(
        brem_events.mc_hard_brem_event_spectrum(segments, grid, groove=tiny, **kwargs),
        flat,
        rtol=1e-6,
    )
    with pytest.raises(ValueError, match="working-facet normal"):
        brem_events.mc_hard_brem_event_spectrum(
            segments, grid, groove=groove, **(kwargs | {"n_hat": [0, 0, -1]})
        )
    with pytest.raises(ValueError, match="single-slab"):
        brem_events.mc_hard_brem_event_spectrum(
            segments, grid, groove=groove, layers=[(0, 100, kwargs["composition"])], **kwargs
        )


@pytest.mark.skipif(BACKEND.name != "cpu", reason="CPU FP32 emulation of accelerator staging")
def test_fp32_backward_tip_event_weights_stay_normal(monkeypatch):
    """#1019: FP32 DDCS/SDCS event weights use millibarn cells, not subnormal cm²."""
    from pyrite.montecarlo.spectrum import brem_bremslib

    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )
    table = prepare_bremslib_table(
        faint_tip_bremslib_arrays(), atomic_number=6, key="k", digest="d"
    )
    k = np.array([29.9e6, 29.5e6, 29.15e6])
    T_keV = np.array([29999.0, 29990.0, 29980.0])
    # Backward electrons, forward observer: cos(theta) = -1, -0.8, -0.6.
    v = np.array([[0.0, 0.0, -1.0], [0.6, 0.0, -0.8], [0.0, 0.8, -0.6]])
    segments = {
        "event_kind": np.full(3, EVENT_HARD_RADIATIVE),
        "hard_radiative_k_eV": k,
        "hard_radiative_Z": np.full(3, 6, dtype=np.int16),
        "E_end_keV": T_keV,
        "r_mid": np.array([[0.0, 0.0, 50.0]] * 3),
        "v_hat": v,
        "L_ang": np.full(3, 10.0),
        "Ne": 3,
        "thickness_ang": 100.0,
    }
    grid = np.sort(k)

    def score():
        return brem_events.mc_hard_brem_event_spectrum(
            segments,
            grid,
            cutoff_eV=1000.0,
            bremslib_tables={"C": table},
            element="C",
            n_atoms_per_ang3=0.1,
            n_hat=[0.0, 0.0, 1.0],
        )

    staged = stage_bremslib_table(table, array_module=np)
    sdcs = evaluate_bremslib_rows(staged, bremslib_segment_state(staged, T_keV), k)
    ddcs = evaluate_bremslib_rows(staged, bremslib_segment_state(staged, T_keV, v[:, 2]), k)
    tiny = np.finfo(np.float32).tiny
    assert np.all(sdcs > 100 * tiny) and np.all(ddcs < tiny)
    reference = score()
    assert np.all(reference > 0.0)
    # Accelerator FP32 table precision without accelerator hardware.
    monkeypatch.setattr(brem_bremslib, "REAL", np.float32)
    np.testing.assert_allclose(score(), reference, rtol=1e-4)
    # Negative control: the same FP32 cells in cm² are subnormal.
    monkeypatch.setattr(brem_events, "_cell_unit_cm2", lambda _staged: 1.0)
    assert np.max(abs(score() / reference - 1.0)) > 1e-3


def test_soft_track_and_hard_event_bins_do_not_overlap(monkeypatch, table):
    monkeypatch.setattr(
        brem_events, "mc_brem_spectrum", lambda *_args, **_kwargs: np.array([1.0, 2.0, 3.0])
    )
    got = brem_events.mc_soft_brem_spectrum(
        {}, [10_000.0, 20_000.0, 30_000.0], cutoff_eV=15_000.0, bremslib_tables={"C": table}
    )
    np.testing.assert_array_equal(got, [1.0, 0.0, 0.0])


def test_hard_event_requires_matching_bremslib_coverage(monkeypatch, table):
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )
    segments = _segments()
    segments["hard_radiative_Z"][0] = 14
    with pytest.raises(ValueError, match="Z=14"):
        brem_events.mc_hard_brem_event_spectrum(
            segments,
            [10_000.0, 20_000.0, 30_000.0],
            cutoff_eV=15_000.0,
            bremslib_tables={"C": table},
            element="C",
            n_atoms_per_ang3=0.1,
        )


def test_cutoff_inside_a_bin_splits_it_between_soft_width_and_hard_events(monkeypatch, table):
    # Production brem grids put k_c = 1 keV on a node, mid-bin.
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )
    monkeypatch.setattr(
        brem_events, "mc_brem_spectrum", lambda *_args, **_kwargs: np.array([1.0, 2.0, 3.0])
    )
    grid = [10_000.0, 20_000.0, 30_000.0]  # edges 5, 15, 25, 35 keV
    soft = brem_events.mc_soft_brem_spectrum(
        {}, grid, cutoff_eV=20_000.0, bremslib_tables={"C": table}
    )
    np.testing.assert_allclose(soft, [1.0, 1.0, 0.0])
    on_edge = brem_events.mc_soft_brem_spectrum(
        {}, grid, cutoff_eV=np.nextafter(15_000.0, 16_000.0), bremslib_tables={"C": table}
    )
    np.testing.assert_allclose(on_edge, [1.0, 0.0, 0.0], atol=1e-12)
    first_bin = brem_events.mc_soft_brem_spectrum(
        {}, grid, cutoff_eV=10_000.0, bremslib_tables={"C": table}
    )
    np.testing.assert_allclose(first_bin, [0.5, 0.0, 0.0])

    segments = _segments()  # one hard photon at 20 keV, in the straddling bin
    hard = brem_events.mc_hard_brem_event_spectrum(
        segments,
        grid,
        cutoff_eV=20_000.0,
        bremslib_tables={"C": table},
        element="C",
        n_atoms_per_ang3=0.1,
        n_hat=[0.0, 0.0, 1.0],
    )
    assert hard[0] == 0.0 and hard[1] > 0.0 and hard[2] == 0.0
    segments["hard_radiative_k_eV"][0] = 19_000.0
    with pytest.raises(ValueError, match="cutoff"):
        brem_events.mc_hard_brem_event_spectrum(
            segments,
            grid,
            cutoff_eV=20_000.0,
            bremslib_tables={"C": table},
            element="C",
            n_atoms_per_ang3=0.1,
        )


def test_radiative_event_payload_closes_flight_and_matches_energy_jump():
    segments = _segments()
    segments.update(
        event_kind=np.array([EVENT_HARD_RADIATIVE, EVENT_CUTOFF]),
        E_start_keV=np.array([50.0, 29.9]),
        E_end_keV=np.array([49.9, 29.8]),
        t_start_ang=np.array([0.0, 10.0]),
        t_end_ang=np.array([10.0, 20.0]),
        flight_id=np.array([0, 1]),
        substep_id=np.array([0, 0]),
    )
    check_segment_event_contract(segments)
    segments["hard_radiative_k_eV"][0] = 19_000.0
    with pytest.raises(ValueError, match="photon energy disagrees"):
        check_segment_event_contract(segments)


def test_terminal_cutoff_photon_is_still_scored(monkeypatch, table):
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )
    regular = _segments()
    terminal = _segments()
    terminal["event_kind"][0] = EVENT_CUTOFF
    kwargs = dict(
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        element="C",
        n_atoms_per_ang3=0.1,
    )
    expected = brem_events.mc_hard_brem_event_spectrum(
        regular, [10_000.0, 20_000.0, 30_000.0], **kwargs
    )
    got = brem_events.mc_hard_brem_event_spectrum(
        terminal, [10_000.0, 20_000.0, 30_000.0], **kwargs
    )
    np.testing.assert_array_equal(got, expected)


def _mu_by_composition(values):
    def mu(comp, energy):
        return np.full(np.shape(energy), values[comp[0][0]])

    return mu


def _score(segments, table, **kwargs):
    return brem_events.mc_hard_brem_event_spectrum(
        segments,
        [10_000.0, 20_000.0, 30_000.0],
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        n_hat=[0.0, 0.0, 1.0],
        **kwargs,
    )


def test_hard_event_escape_reduces_to_slab_for_one_layer_and_wide_footprint(monkeypatch, table):
    comp = [("C", 0.1)]
    monkeypatch.setattr(brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.0}))
    unattenuated = _score(_segments(), table, composition=comp)
    monkeypatch.setattr(brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.01}))
    slab = _score(_segments(), table, composition=comp)
    # Endpoint z = 55 Ang, forward exit through z = 100: exp(-0.01 * 45).
    np.testing.assert_allclose(slab, unattenuated * np.exp(-0.45))
    np.testing.assert_allclose(
        _score(_segments(), table, layers=[(0.0, 100.0, comp)]), slab, rtol=1e-12
    )
    wide = _segments()
    wide.update(crystal_width_ang=1e9, crystal_height_ang=1e9)
    np.testing.assert_allclose(_score(wide, table, composition=comp), slab, rtol=1e-12)


def test_hard_event_escape_sums_optical_depth_over_crossed_layers(monkeypatch, table):
    layers = [(0.0, 80.0, [("C", 0.1)]), (80.0, 100.0, [("Si", 0.05)])]
    layered = _segments()
    layered["n_layers"] = 2
    monkeypatch.setattr(brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.0, "Si": 0.0}))
    reference = _score(layered, table, layers=layers)
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.01, "Si": 0.03})
    )
    got = _score(layered, table, layers=layers)
    # z = 55: 25 Ang of C, then 20 Ang of Si.
    np.testing.assert_allclose(got, reference * np.exp(-(0.01 * 25.0 + 0.03 * 20.0)))
    with pytest.raises(ValueError, match="absorbing layers"):
        _score(layered, table, composition=[("C", 0.1)])


def test_hard_event_escape_uses_nearest_footprint_face(monkeypatch, table):
    monkeypatch.setattr(brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.01}))
    comp = [("C", 0.1)]
    direction = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    kwargs = dict(composition=comp, n_hat=direction)
    slab = brem_events.mc_hard_brem_event_spectrum(
        _segments(),
        [10_000.0, 20_000.0, 30_000.0],
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        **kwargs,
    )
    narrow = _segments()
    narrow.update(crystal_width_ang=20.0, crystal_height_ang=20.0)
    got = brem_events.mc_hard_brem_event_spectrum(
        narrow,
        [10_000.0, 20_000.0, 30_000.0],
        cutoff_eV=15_000.0,
        bremslib_tables={"C": table},
        **kwargs,
    )
    # From x = 0 the +x face at 10 Ang is 10*sqrt(2) away, before z = 100.
    ratio = np.exp(-0.01 * 10.0 * np.sqrt(2.0)) / np.exp(-0.01 * 45.0 * np.sqrt(2.0))
    np.testing.assert_allclose(got, slab * ratio)


def test_cutoff_below_grid_scores_every_bin_as_hard(monkeypatch, table):
    monkeypatch.setattr(
        brem_events, "_mu_total_inv_ang", lambda _comp, energy: np.zeros_like(energy)
    )

    def unexpected(*_args, **_kwargs):
        raise AssertionError("no soft bin lies on the grid")

    monkeypatch.setattr(brem_events, "mc_brem_spectrum", unexpected)
    grid = [30_000.0, 40_000.0, 50_000.0]
    segments = _segments()
    segments["hard_radiative_k_eV"][0] = 30_000.0
    segments["E_end_keV"][0] = 60.0
    np.testing.assert_array_equal(
        brem_events.mc_soft_brem_spectrum(
            {}, grid, cutoff_eV=1_000.0, bremslib_tables={"C": table}
        ),
        0.0,
    )
    got = brem_events.mc_hard_brem_event_spectrum(
        segments,
        grid,
        cutoff_eV=1_000.0,
        bremslib_tables={"C": table},
        element="C",
        n_atoms_per_ang3=0.1,
        n_hat=[0.0, 0.0, 1.0],
    )
    assert got[0] > 0.0 and np.all(got[1:] == 0.0)
    above = brem_events._cutoff_edge(grid, 60_000.0)[2]
    assert above == 3


def _random_events(n, seed=3):
    rng = np.random.default_rng(seed)
    energy_keV = rng.uniform(20.0, 150.0, n)
    flight = rng.normal(size=(n, 3))
    flight /= np.linalg.norm(flight, axis=1)[:, None]
    return energy_keV, rng.uniform(15_000.0, 0.95 * energy_keV * 1e3), flight


def test_row_evaluation_is_the_diagonal_of_the_grid_evaluation(table):
    staged = stage_bremslib_table(table)
    energy_keV, photon_eV, flight = _random_events(40)
    for cos_theta in (None, flight[:, 2]):
        state = bremslib_segment_state(staged, energy_keV, cos_theta)
        np.testing.assert_allclose(
            evaluate_bremslib_rows(staged, state, photon_eV),
            np.diag(evaluate_bremslib(staged, state, photon_eV)),
            rtol=1e-12,
            atol=0.0,
        )


def test_vectorized_event_weights_match_per_event_evaluation(monkeypatch, table):
    """The per-element vector pass reproduces the per-event DDCS/SDCS loop."""
    monkeypatch.setattr(brem_events, "_mu_total_inv_ang", _mu_by_composition({"C": 0.0}))
    silicon = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=14)
    tables = {"C": table, "Si": silicon}
    n = 60
    energy_keV, photon_eV, flight = _random_events(n)
    element = np.where(np.arange(n) % 3 == 0, 14, 6)
    segments = {
        "event_kind": np.full(n, EVENT_HARD_RADIATIVE),
        "hard_radiative_k_eV": photon_eV,
        "hard_radiative_Z": element.astype(np.int16),
        "E_end_keV": energy_keV,
        "r_mid": np.tile([0.0, 0.0, 50.0], (n, 1)),
        "v_hat": flight,
        "L_ang": np.zeros(n),
        "Ne": n,
        "thickness_ang": 100.0,
    }
    grid = np.arange(10_000.0, 150_001.0, 5_000.0)
    got = brem_events.mc_hard_brem_event_spectrum(
        segments,
        grid,
        cutoff_eV=1_000.0,
        bremslib_tables=tables,
        composition=[("C", 0.1)],
        n_hat=[0.0, 0.0, 1.0],
    )
    staged = {6: stage_bremslib_table(table), 14: stage_bremslib_table(silicon)}
    weights = []
    for Z, T, k, v in zip(element, energy_keV, photon_eV, flight, strict=True):
        s = staged[int(Z)]
        sdcs = evaluate_bremslib(s, bremslib_segment_state(s, [T]), [k])[0, 0]
        ddcs = evaluate_bremslib(s, bremslib_segment_state(s, [T], [v[2]]), [k])[0, 0]
        weights.append(ddcs / sdcs)
    edges, widths = node_bin_edges_and_widths(grid)
    expected = np.histogram(photon_eV, bins=edges, weights=weights)[0] / (n * widths)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("tilt", [25, 45, 65])
def test_periodic_hard_event_attenuation_matches_complete_endpoint_chord(monkeypatch, table, tilt):
    """Use the saved row end, each photon's own angle law and exactly one attenuation."""
    from pyrite.montecarlo.transport.profile_navigation import PeriodicProfile
    from tests.helpers import scaled_rtol

    angle = np.deg2rad(tilt)
    direction = np.array([np.cos(angle), 0.0, -np.sin(angle)])
    groove = blazed_groove_spec(100.0, np.pi / 2, angle, np.pi)
    profile = PeriodicProfile.from_case(
        dict(
            groove_spacing_ang=100.0,
            theta_obs_rad=np.pi / 2,
            tilt_deg=tilt,
            tilt_azim_deg=180.0,
            thickness_ang=1000.0,
        )
    )
    segments = _segments()
    segments.update(thickness_ang=1000.0, Ne=3, electron_id=np.array([0, 1]))
    segments["event_kind"][1] = EVENT_CUTOFF
    segments["hard_radiative_Z"][1] = 6
    segments["hard_radiative_k_eV"][1] = 28_000.0
    segments["r_mid"][:] = [[-17.0, 0.0, 200.0], [31.0, 0.0, 240.0]]
    segments["v_hat"][:] = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]

    def score(mu):
        monkeypatch.setattr(brem_events, "_mu_total_inv_ang", lambda comp, k: np.full_like(k, mu))
        return brem_events.mc_hard_brem_event_spectrum(
            segments,
            [10000.0, 20000.0, 30000.0],
            cutoff_eV=15000.0,
            bremslib_tables={"C": table},
            composition=[("C", 0.1)],
            n_hat=direction,
            groove=groove,
        )

    raw = score(0.0)[1:]
    assert (raw > 0).all()
    endpoints = np.array([[-12.0, 0.0, 200.0], [26.0, 0.0, 240.0]])
    lo, hi = profile.visits(endpoints, np.tile(direction, (2, 1)), 1000.0)
    lengths = (hi - lo).sum(axis=1)
    assert (lengths > 0).all()
    # Optical depths below 6. Account for REAL path and histogram rounding.
    np.testing.assert_allclose(
        score(0.01)[1:], raw * np.exp(-0.01 * lengths), rtol=scaled_rtol(1e-11, eps_multiple=64)
    )


@pytest.mark.parametrize("concave", [False, True])
def test_assembly_hard_escape_counts_return_and_mesh(tmp_path, monkeypatch, concave):
    from pyrite.geometry import Assembly, prepare_photon_geometry
    from pyrite.materials import CATALOG
    from tests.campaign.test_geometry_photons import _plate
    from tests.campaign.test_mesh_navigation import _sheared_frame, _snapshot
    from tests.campaign.test_stl import _TETRA

    if concave:
        geom = prepare_photon_geometry(catalog=CATALOG, stl=_snapshot(tmp_path, _sheared_frame()))
    else:
        geom = prepare_photon_geometry(
            Assembly((_plate(),)),
            catalog=CATALOG,
            stl=_snapshot(tmp_path, _TETRA + [4, -0.5, -0.75]),
        )
    rows = _segments()
    del rows["thickness_ang"]
    rows["hard_radiative_Z"][0] = 13
    rows["r_mid"][0] = [-2e7, 0, -5]
    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=13)

    def score(mu):
        monkeypatch.setattr(brem_events, "_mu_total_inv_ang", lambda comp, k: np.full_like(k, mu))
        return brem_events.mc_hard_brem_event_spectrum(
            rows,
            [10000.0, 20000.0, 30000.0],
            cutoff_eV=15000.0,
            bremslib_tables={"Al": table},
            layers=geom,
            n_hat=[1.0, 0.0, 0.0],
        )

    # Both cover [-2,-1] and [1,3] mm. Only the plate also has a tetrahedron at [4,4.5].
    vacuum = score(0.0)
    assert vacuum[1] > 0
    np.testing.assert_allclose(score(1e-7), vacuum * np.exp(-3 if concave else -3.5), rtol=1e-12)
    rows["r_mid"][0, 0] = 0
    with pytest.raises(ValueError, match="outside"):
        score(1e-7)
