"""Per-primary cone-detector scoring plumbing around the production estimator."""

import math

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.perf import detector_scoring
from pyrite.perf.comparison import cone_solid_angle, validate_primary_scores


def test_band_panels_split_at_edges_and_cap_width():
    panels = detector_scoring.band_panels(10.0, 800.0, [5.0, 10.2, 69.5, 900.0])
    assert panels[0] == (10.0, 10.2) and panels[1] == (10.2, 69.5)
    assert panels[-1][1] == 800.0
    assert all(b - a <= detector_scoring.MAX_PANEL_KEV + 1e-9 for a, b in panels)
    assert all(p[1] == q[0] for p, q in zip(panels, panels[1:], strict=False))


def test_band_rule_integrates_polynomials_exactly_in_eV():
    nodes, weights = detector_scoring.band_rule([(10.0, 20.0), (20.0, 50.0)], 3)
    assert weights.sum() == pytest.approx(40e3)
    # Degree 5 is exact for 3-node Gauss-Legendre on each panel.
    exact = ((50e3) ** 6 - (10e3) ** 6) / 6
    assert weights @ nodes**5 == pytest.approx(exact, rel=1e-12)


def test_detector_axis_lies_in_the_plane_of_incidence():
    assert detector_scoring.detector_axis(0) == pytest.approx([0, 0, 1])
    assert detector_scoring.detector_axis(90) == pytest.approx([1, 0, 0], abs=1e-15)
    assert detector_scoring.detector_axis(135) == pytest.approx([0.5**0.5, 0, -(0.5**0.5)])


@pytest.fixture
def fake_estimator(monkeypatch):
    """Per-electron density c_e photons/eV/sr; half survives a nonzero absorber."""
    calls = []

    def estimator(segments, energies, *, layers, electron_band_weights, n_hat, **kwargs):
        calls.append(kwargs)
        assert kwargs["cutoff_eV"] == 1000.0 and np.isclose(np.linalg.norm(n_hat), 1.0)
        transmission = 1.0 if all(n == 0.0 for _el, n in layers[0][2]) else 0.5
        # Sum each primary's segments before returning, as the estimator does.
        per_row = segments["density"] * np.sum(electron_band_weights)
        totals = np.bincount(segments["elec_id"], weights=per_row, minlength=segments["Ne"])
        return transmission * totals

    monkeypatch.setattr(
        "pyrite.montecarlo.spectrum.brem_events.mc_coupled_brem_spectrum", estimator
    )
    return calls


def segments(n=3):
    # Primary 1 has no segment that emits: its zero score must be kept.
    return {
        "Ne": n,
        "elec_id": np.array([0, 0, 2, 2, 2]),
        "density": np.array([1e-6, 1e-6, 2e-6, 0.0, 1e-6]),
        "thickness_ang": 1e5,
        "n_layers": 1,
        "radiative": {"model": "bremslib-soft-hard", "cutoff_eV": 1000.0},
    }


def test_scores_are_per_incident_primary_cone_and_band_integrals(fake_estimator):
    out = detector_scoring.cone_detector_scores(
        segments(),
        composition=[("Si", 0.05)],
        energy_keV=90.0,
        center_deg=90,
        half_angle_deg=5,
        bremslib_tables={},
        rtol=1e-9,
    )
    omega = cone_solid_angle(math.radians(5))
    density = np.array([2e-6, 0.0, 3e-6])
    scores = out["scores"]
    assert scores["cone_source_photons_10_50kev"] == pytest.approx(density * omega * 40e3)
    # The 50-100 keV band stops at the 90 keV endpoint; >=100 keV is exactly zero.
    assert scores["cone_source_photons_50_100kev"] == pytest.approx(density * omega * 40e3)
    assert not np.any(scores["cone_source_photons_ge100kev"])
    assert scores["cone_escape_photons_ge10kev"] == pytest.approx(
        0.5 * scores["cone_source_photons_ge10kev"]
    )
    assert scores["cone_source_photons_ge10kev"][1] == 0.0
    acceptance = out["acceptance"]
    assert acceptance["converged"] and acceptance["solid_angle_sr"] == pytest.approx(omega)
    assert acceptance["fields"]["cone_escape_photons_ge100kev"]["status"] == "exact-zero"
    transport = {
        "transmitted": [1, 0, 1],
        "backscattered": [0, 1, 0],
        "side_exited": [0, 0, 0],
        "stopped": [0, 0, 0],
        "transmitted_energy_keV_per_primary": [50.0, 0, 20.0],
    }
    validate_primary_scores(transport | scores, 3, 90.0, kind="detector")
    assert {tuple(c["composition"]) for c in fake_estimator} == {(("Si", 0.05),)}


def test_uncoupled_or_layered_rows_are_refused(fake_estimator):
    kwargs = dict(
        composition=[("Si", 0.05)], energy_keV=90.0, center_deg=0, half_angle_deg=1,
        bremslib_tables={}, rtol=1e-3,
    )  # fmt: skip
    with pytest.raises(ValueError, match="coupled single-layer"):
        detector_scoring.cone_detector_scores(segments() | {"radiative": None}, **kwargs)
    with pytest.raises(ValueError, match="coupled single-layer"):
        detector_scoring.cone_detector_scores(segments() | {"n_layers": 2}, **kwargs)
    assert not fake_estimator


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_replay_integrates_ray_dependent_survival_and_energy_moments(monkeypatch):
    """Separately integrate polynomials in photon energy and ray cosine."""
    from pyrite.montecarlo.spectrum import brem_events

    def score(rows, energies, *, layers, electron_band_weights, n_hat, **kwargs):
        assert energies.size == 1  # Force even a two-node panel to cross tile boundaries.
        mu = n_hat[2]
        survival = mu / 2 if layers[0][2][0][1] else 1
        by_row = rows["density"] * ((energies / 1e3) @ electron_band_weights)
        return survival * (1 + mu) * np.bincount(rows["elec_id"], by_row, minlength=rows["Ne"])

    monkeypatch.setattr(brem_events, "mc_coupled_brem_spectrum", score)
    monkeypatch.setattr(detector_scoring, "absorption_edges_keV", lambda _: [15.0])
    kwargs = dict(
        composition=[("Si", 0.05)],
        energy_keV=30.0,
        center_deg=0.0,
        half_angle_deg=60.0,
        bin_edges_eV=[10e3, 20e3, 40e3, 50e3],
        bremslib_tables={},
        photon_tile=1,
        chunk=4,
    )
    actual = detector_scoring.replay_cone_spectrum(
        segments(), **kwargs, angular_order=2, energy_order=2
    )
    density = np.array([2e-6, 0, 3e-6])
    counts = np.array([20**2 - 10**2, 30**2 - 20**2, 0]) * 500
    energy = np.array([20**3 - 10**3, 30**3 - 20**3, 0]) * (1e6 / 3)
    c = 0.5
    source_omega = 2 * math.pi * ((1 - c) + (1 - c**2) / 2)
    escape_omega = math.pi * ((1 - c**2) / 2 + (1 - c**3) / 3)
    for stage, omega in (("source", source_omega), ("escape", escape_omega)):
        np.testing.assert_allclose(actual[f"{stage}_photons"], omega * np.outer(density, counts))
        np.testing.assert_allclose(actual[f"{stage}_energy_eV"], omega * np.outer(density, energy))

    raised_floor = detector_scoring.replay_cone_spectrum(
        segments(), **kwargs, angular_order=2, energy_order=2, score_floor_eV=20e3
    )
    for field, values in raised_floor.items():
        assert np.all(values[:, 0] == 0)
        np.testing.assert_array_equal(values[:, 1:], actual[field][:, 1:])

    # One angular node preserves the linear source but misses quadratic escape.
    coarse_angular = detector_scoring.replay_cone_spectrum(
        segments(), **kwargs, angular_order=1, energy_order=2
    )
    np.testing.assert_allclose(coarse_angular["source_photons"], actual["source_photons"])
    assert coarse_angular["escape_photons"][0, 0] < actual["escape_photons"][0, 0]
    # One energy node per panel preserves counts but misses the energy moment.
    coarse_energy = detector_scoring.replay_cone_spectrum(
        segments(), **kwargs, angular_order=2, energy_order=1
    )
    np.testing.assert_allclose(coarse_energy["escape_photons"], actual["escape_photons"])
    assert coarse_energy["escape_energy_eV"][0, 0] < actual["escape_energy_eV"][0, 0]


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_replay_with_bremslib_and_epdl_is_invariant_to_energy_tiles():
    """The production scorer keeps the same escaped spectrum across an edge."""
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=74)
    rows = segments() | dict(
        E_keV=np.array([120.0, 80.0, 65.0, 50.0, 100.0]),
        L_ang=np.array([10_000.0, 1.0, 0.5, 0.0, 1.0]),
        r_mid=np.array([[20_700.0, 0.0, 50_000.0]] + [[0.0, 0.0, 50_000.0]] * 4),
        v_hat=np.array([[0.0, 0.0, 1.0]] * 5),
        crystal_width_ang=8e4,
        crystal_height_ang=1e7,
        radiative={
            "model": "bremslib-soft-hard",
            "cutoff_eV": 1000.0,
            "bremslib_tables": (("W", 74, table.key, table.digest),),
        },
    )
    kwargs = dict(
        composition=[("W", 0.0631)],
        energy_keV=120.0,
        center_deg=0.0,
        half_angle_deg=30.0,
        bin_edges_eV=[65e3, 72e3, 80e3, 120e3, 130e3],
        bremslib_tables={"W": table},
        angular_order=1,
        energy_order=2,
        chunk=2,
    )
    assert any(65 < edge < 72 for edge in detector_scoring.absorption_edges_keV([("W", 0.0631)]))
    reference = detector_scoring.replay_cone_spectrum(rows, **kwargs, photon_tile=128)
    tiled = detector_scoring.replay_cone_spectrum(rows, **kwargs, photon_tile=1)
    batched = detector_scoring.replay_cone_spectrum(
        rows, **kwargs, photon_tile=1, escape_angle_tile=2
    )
    masked = detector_scoring.replay_cone_spectrum(
        rows, **kwargs, photon_tile=1, escape_angle_tile=2, score_floor_eV=72e3
    )
    escape_only = detector_scoring.replay_cone_spectrum(
        rows, **kwargs, photon_tile=1, escape_angle_tile=2, workload="D"
    )
    assert set(escape_only) == {"escape_photons", "escape_energy_eV"}
    for name, values in escape_only.items():
        np.testing.assert_array_equal(values, batched[name])
    for name in reference:
        np.testing.assert_allclose(tiled[name], reference[name], rtol=1e-13, atol=0.0)
        np.testing.assert_allclose(batched[name], reference[name], rtol=1e-13, atol=0.0)
        assert np.all(tiled[name][1, :] == 0.0)
        assert np.all(tiled[name][:, -1] == 0.0)
        assert np.all(masked[name][:, 0] == 0.0)
        np.testing.assert_array_equal(masked[name][:, 1:], batched[name][:, 1:])
    assert 0 < tiled["escape_photons"][0, 0] < tiled["source_photons"][0, 0]
    mean_eV = tiled["escape_energy_eV"][0, 0] / tiled["escape_photons"][0, 0]
    assert 65e3 < mean_eV < 72e3


@pytest.mark.parametrize("cone_half_deg", [15, 45, 90, 140, 180])
def test_electron_relative_ring_acceptance_conserves_isotropic_solid_angle(cone_half_deg):
    from pyrite.perf._source_cone import _ring_basis_weights

    knots = np.radians([0, 0.1, 1, 2, 5, 20, 45, 80, 110, 140, 180])
    cosines = np.cos(np.radians([0, 0.5, 15, 45, 90, 120, 179.5, 180]))
    half_angle = math.radians(cone_half_deg)
    weights = _ring_basis_weights(knots, cosines, half_angle, angular_order=24)
    assert np.all(weights >= 0)
    np.testing.assert_allclose(weights.sum(axis=1), cone_solid_angle(half_angle), rtol=5e-9)


def test_electron_relative_ring_integrates_linear_theta_in_analytic_hemispheres():
    from pyrite.perf._source_cone import _ring_basis_weights

    knots = np.array([0.0, 0.3, 1.2, math.pi])
    weights = _ring_basis_weights(knots, np.array([1.0, 0.0, -1.0]), math.pi / 2, 24)
    # Integrate theta sin(theta) dtheta. A transverse axis accepts half of every ring.
    integral = [2 * math.pi, math.pi**2, 2 * math.pi * (math.pi - 1)]
    np.testing.assert_allclose(weights @ knots, integral, rtol=1e-13)


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_electron_relative_source_matches_point_scoring_replay():
    from pyrite.materials import MediumSpec
    from pyrite.materials.attenuation import plasma_energy_eV
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=14)
    comp = [("Si", 0.05)]
    plasma = plasma_energy_eV(MediumSpec("synthetic", tuple(comp)))
    theta = np.radians([0, 15, 60, 110, 180])
    rows = segments() | dict(
        E_keV=np.full(5, 120.0),
        E_repr_keV=np.array([118.0, 110.0, 105.0, 90.0, 80.0]),
        L_ang=np.array([10.0, 1.0, 2.0, 0.0, 1.0]),
        r_mid=np.array([[0.0, 0.0, 50_000.0]] * 5),
        v_hat=np.column_stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)]),
        crystal_width_ang=1e7,
        crystal_height_ang=1e7,
        radiative={
            "model": "bremslib-soft-hard",
            "cutoff_eV": 1000.0,
            "bremslib_tables": (("Si", 14, table.key, table.digest),),
            "dielectric_model": "ter-mikaelian-v1",
            "plasma_energy_eV_by_layer": (plasma,),
        },
    )
    kwargs = dict(
        composition=comp,
        energy_keV=120.0,
        center_deg=0.0,
        half_angle_deg=30.0,
        bin_edges_eV=[50.0, 500.0, 100e3, 120e3],
        bremslib_tables={"Si": table},
        angular_order=12,
        energy_order=3,
        photon_tile=4,
        chunk=2,
    )
    lab = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    electron = detector_scoring.replay_cone_spectrum(
        rows, **kwargs, source_angular_frame="electron-relative"
    )
    for name in ("source_photons", "source_energy_eV"):
        # The independent fixed lab mesh crosses DDCS interpolation knots.
        np.testing.assert_allclose(electron[name], lab[name], rtol=3e-4, atol=0)
        assert np.all(electron[name][1] == 0)
    for name in ("escape_photons", "escape_energy_eV"):
        np.testing.assert_array_equal(electron[name], lab[name])


def _relative_escape_rows():
    """Tilted W rows near side faces and corners of a finite box."""
    from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
    from tests.helpers.bremslib import synthetic_bremslib_arrays

    table = prepare_bremslib_table(synthetic_bremslib_arrays(), atomic_number=74)
    theta = np.radians([0, 10, 25, 40, 70, 120])
    phi = np.radians([0, 30, 90, 200, 300, 45])
    rows = {
        "Ne": 3,
        "elec_id": np.array([0, 0, 1, 1, 2, 2]),
        "thickness_ang": 1e5,
        "n_layers": 1,
        "E_keV": np.full(6, 120.0),
        "L_ang": np.array([3e4, 1e4, 2e4, 5e3, 1e4, 2e4]),
        "r_mid": np.array(
            [
                [3.5e4, 0, 5e4],
                [0, 3.8e4, 2e4],
                [-3e4, 1e4, 8e4],
                [0, 0, 5e4],
                [3.9e4, -3.9e4, 9e4],
                [0, 0, 1e4],
            ]
        ),
        "v_hat": np.column_stack(
            [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
        ),
        "crystal_width_ang": 8e4,
        "crystal_height_ang": 8e4,
        "radiative": {
            "model": "bremslib-soft-hard",
            "cutoff_eV": 1000.0,
            "bremslib_tables": (("W", 74, table.key, table.digest),),
        },
    }
    kwargs = dict(
        composition=[("W", 0.0631)],
        energy_keV=120.0,
        center_deg=0.0,
        half_angle_deg=30.0,
        bin_edges_eV=[20e3, 50e3, 65e3, 72e3, 100e3, 120e3],
        bremslib_tables={"W": table},
        energy_order=3,
        photon_tile=8,
        chunk=4,
    )
    return rows, kwargs


def test_box_escape_pieces_match_production_geometry_for_one_direction():
    from pyrite.montecarlo.spectrum.segment_escape import segment_escape_paths
    from pyrite.perf._escape_relative import _box_escape_pieces

    rows, _ = _relative_escape_rows()
    rows["r_mid"][3] = [0.0, 0.0, 2.5e3]  # starts on the entrance face
    rows["v_hat"][3] = [0.0, 0.0, 1.0]
    half = 0.5 * rows["L_ang"][:, None]
    r0, r1 = rows["r_mid"] - half * rows["v_hat"], rows["r_mid"] + half * rows["v_hat"]
    layers = [(0.0, rows["thickness_ang"], [("W", 0.0631)])]
    index = np.arange(6)
    for direction in ([0, 0, 1], [0.6, 0, 0.8], [0.3, -0.5, 0.812404], [1, 0, 0], [0, -0.6, -0.8]):
        n_hat = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        expected = segment_escape_paths(rows, index, n_hat, layers=layers)
        actual = _box_escape_pieces(rows, r0, r1, np.broadcast_to(n_hat, (6, 3)))
        np.testing.assert_array_equal(actual[0], expected[0])
        for got, want in zip(actual[1:], expected[1:], strict=True):
            np.testing.assert_allclose(got, np.reshape(want, got.shape), rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("per_row", [False, True])
def test_relative_escape_shares_energy_lookup_across_basis(monkeypatch, per_row):
    from pyrite.montecarlo.spectrum import brem_bremslib as br
    from pyrite.perf._escape_relative import _relative_yield

    _, kwargs = _relative_escape_rows()
    table = br.stage_bremslib_table(kwargs["bremslib_tables"]["W"], array_module=np)
    energy = np.array([64.0, 85.0])
    weights = np.zeros((2, 3, table.theta_rad.size))
    weights[:, np.arange(3), [0, 20, 60]] = 1.0
    state = br._integrated_bremslib_segment_state(table, energy, weights)
    # Exercise interior knots, the moving top knot, and the kinematic cutoff.
    nodes = np.array([1000.0, 6400.0, 63950.0, 63999.0, 64000.0, 64001.0])
    if per_row:
        nodes = np.stack([nodes, nodes + 21000.0])
    survival = np.linspace(0.1, 1.0, 36).reshape(2, 3, 6)
    grid = np.repeat(nodes, 3, axis=0) if per_row else nodes[None, :]
    cells = br._evaluate(table, state, grid)
    cells *= br.dielectric_scoring_factor(state.incident_energy_keV, grid, 80.0, array_module=np)
    expected = np.sum(cells.reshape(survival.shape) * survival, axis=1)

    searches = []
    search = np.searchsorted

    def record(knots, values, **kwargs):
        searches.append(values.size)
        return search(knots, values, **kwargs)

    monkeypatch.setattr(np, "searchsorted", record)
    actual = _relative_yield(
        np, kwargs["composition"], {"W": table}, {"W": (np.ones(2), state)}, survival, nodes, 80.0
    )
    np.testing.assert_array_equal(actual, expected)
    assert searches == [expected.size]


def test_relative_escape_stages_only_required_pieces_per_region():
    from pyrite.perf._escape_relative import _stage_arc_geometry

    # Two directions per arc. Only the last direction switches exit face.
    live = np.array([0])
    weights = np.full((1, 1, 2), 0.5)
    single = (np.array([0, 1]), [1, 1], [3, 4], [2, 3])
    mixed = (np.array([0, 1, 1]), [1, 0.25, 0.75], [3, 4, 3], [2, 3, 5])
    arcs = [(0, live, single, weights), (1, live, mixed, weights)]
    (_, first, _), (_, second, _) = _stage_arc_geometry(np, arcs)
    np.testing.assert_array_equal(first, [[[1, 1]], [[3, 4]], [[2, 3]]])
    np.testing.assert_array_equal(
        second, [[[1, 0.25], [0, 0.75]], [[3, 4], [0, 3]], [[2, 3], [0, 5]]]
    )


@pytest.mark.parametrize("tau", [0.0, 1.5, 3.0])
def test_downstream_slab_isotropic_matches_lab_integral(tau):
    from pyrite.perf._escape_relative import _arc_survival, _stage_arc_geometry
    from pyrite.perf._escape_slab import SLAB_ORDER, _slab_basis, slab_arc_geometry

    half_angle = math.pi / 6
    tilts = np.cos(np.radians([0, 20, 30, 70, 150, 179]))
    depths = np.broadcast_to(np.array([[0.25], [1.0]]), (2, tilts.size))
    arcs = _stage_arc_geometry(np, slab_arc_geometry(depths, half_angle))
    survival = _arc_survival(np, arcs, tilts.size, SLAB_ORDER, np.array([tau]))[..., 0]
    knots = np.linspace(0, math.pi, 17)
    weights = _slab_basis(knots, tilts, half_angle, 16).sum(axis=2)
    integrated = np.sum(weights * survival, axis=1)

    # Isotropy leaves an independent product quadrature in lab cosine and depth.
    nodes, q = np.polynomial.legendre.leggauss(32)
    span = 1.0 - math.cos(half_angle)
    cosines = 1.0 - 0.5 * span * (1.0 - nodes)
    line = 0.25 + 0.375 * (1.0 + nodes)
    reference = 0.5 * math.pi * span * (q @ np.exp(-tau * line[:, None] / cosines) @ q)
    np.testing.assert_allclose(integrated, reference, rtol=6e-6, atol=0)


def test_downstream_slab_guard_checks_side_face_and_optical_depth():
    from pyrite.perf._escape_slab import _downstream_depths

    segments = dict(
        thickness_ang=10.0,
        crystal_width_ang=12.0,
        crystal_height_ang=12.0,
        r_mid=np.array([[0.0, 0.0, 4.0], [5.0, 0.0, 4.0]]),
        L_ang=np.full(2, 2.0),
        v_hat=np.array([[0.0, 0.0, 1.0]] * 2),
    )
    axis = np.array([0.0, 0.0, 1.0])
    angle = math.pi / 6
    depths = _downstream_depths(segments, np.array([0]), axis, angle, 0.4)
    np.testing.assert_array_equal(depths, [[7.0], [5.0]])
    assert _downstream_depths(segments, np.array([0, 1]), axis, angle, 0.4) is None
    assert _downstream_depths(segments, np.array([0]), axis, angle, 0.5) is None
    assert _downstream_depths(segments, np.array([0]), axis, 0.1, 0.4) is None


def test_downstream_slab_replay_uses_guarded_route(monkeypatch):
    from pyrite.perf import _escape_slab
    from pyrite.perf.detector_scoring import replay_cone_spectrum

    segments, kwargs = _relative_escape_rows()
    kwargs.update(
        angular_order=12, survival_order=12, workload="D", escape_angular_frame="electron-relative"
    )
    packed = replay_cone_spectrum(segments, **kwargs, escape_route="packed")
    # One-row tiles exercise admission and side-exit fallback in the same request.
    kwargs["chunk"] = 1
    original = _escape_slab._downstream_depths
    admissions = []

    def record(*args):
        result = original(*args)
        admissions.append(result is not None)
        return result

    monkeypatch.setattr(_escape_slab, "_downstream_depths", record)
    slab = replay_cone_spectrum(segments, **kwargs, escape_route="slab")
    assert any(admissions) and not all(admissions)
    for name, output in slab.items():
        np.testing.assert_array_equal(output == 0, packed[name] == 0)
        np.testing.assert_allclose(output, packed[name], rtol=2e-4, atol=0)


def test_relative_escape_interpolates_only_accepted_panels(monkeypatch):
    from pyrite.perf import _escape_relative

    lagrange = _escape_relative._lagrange
    sizes = []

    def record(nodes, x):
        sizes.append(x.size)
        return lagrange(nodes, x)

    monkeypatch.setattr(_escape_relative, "_lagrange", record)
    # On axis, a hemisphere covers exactly two of four polar panels.
    knots = np.linspace(0, math.pi, 5)
    weights = _escape_relative._basis_weights(knots, np.array([1.0]), math.pi / 2, 8, 3)
    assert sum(sizes) == 2 * 8
    assert weights.sum() == pytest.approx(2 * math.pi, rel=1e-13)
    np.testing.assert_array_equal(weights[..., 3:], 0.0)


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_relative_escape_without_attenuation_reproduces_relative_source(monkeypatch):
    import pyrite.materials.attenuation as attenuation

    mu = attenuation._mu_total_inv_ang
    monkeypatch.setattr(attenuation, "_mu_total_inv_ang", lambda comp, e: 0.0 * mu(comp, e))
    rows, kwargs = _relative_escape_rows()
    scores = detector_scoring.replay_cone_spectrum(
        rows,
        **kwargs,
        angular_order=6,
        survival_order=3,
        source_angular_frame="electron-relative",
        escape_angular_frame="electron-relative",
    )
    # The survival basis is a partition of unity, so S = 1 recovers C exactly.
    for field in ("photons", "energy_eV"):
        np.testing.assert_allclose(
            scores[f"escape_{field}"], scores[f"source_{field}"], rtol=1e-13, atol=0
        )
    assert np.all(scores["escape_photons"] > 0)


def test_relative_escape_shrinks_the_photon_tile_to_fit_one_row(monkeypatch):
    from pyrite.perf import _escape_relative

    rows, kwargs = _relative_escape_rows()
    kwargs.update(
        angular_order=6,
        survival_order=8,
        workload="D",
        escape_angular_frame="electron-relative",
        source_angular_frame="electron-relative",
    )
    expected = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    # Survival order 8 has 1536 pieces per photon, so only two photons now fit.
    monkeypatch.setattr(_escape_relative, "_MAX_TILE_CELLS", 4500)
    scores = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    for key, values in expected.items():
        np.testing.assert_allclose(scores[key], values, rtol=1e-12, atol=0)


def test_relative_escape_skips_shared_packets_above_every_row_endpoint(monkeypatch):
    from pyrite.perf import _escape_relative

    rows, kwargs = _relative_escape_rows()
    # These rows can contribute through the clipped first bin, below the first shared node.
    rows["E_keV"][:] = 21.0
    kwargs.update(
        angular_order=4,
        survival_order=3,
        workload="D",
        escape_angular_frame="electron-relative",
    )
    evaluate = _escape_relative._relative_yield

    def clipped_only(xp, comp, staged, states, survival, nodes, plasma):
        assert nodes.ndim == 2
        return evaluate(xp, comp, staged, states, survival, nodes, plasma)

    monkeypatch.setattr(_escape_relative, "_relative_yield", clipped_only)
    shared = detector_scoring.replay_cone_spectrum(rows, **kwargs, photon_endpoint="shared")
    clipped = detector_scoring.replay_cone_spectrum(rows, **kwargs, photon_endpoint="row-clipped")
    for field, values in clipped.items():
        np.testing.assert_array_equal(shared[field], 0.0)
        assert np.all(values[:, 0] > 0.0)
        np.testing.assert_array_equal(values[:, 1:], 0.0)


@pytest.mark.parametrize("workload", ["C", "D"])
def test_relative_cone_reports_allocation_failure_with_effective_tiles(monkeypatch, workload):
    from pyrite.montecarlo.spectrum import brem_bremslib
    from pyrite.perf import _escape_relative

    rows, kwargs = _relative_escape_rows()
    # Force D to shrink its tile from 5 to 2 photons, then fail at allocation.
    monkeypatch.setattr(_escape_relative, "_MAX_TILE_CELLS", 4500)

    def fail_allocation(*args, **kwargs):
        raise MemoryError("injected allocation failure")

    monkeypatch.setattr(brem_bremslib, "stage_bremslib_elements", fail_allocation)
    monkeypatch.setattr(BACKEND, "oom_exceptions", (MemoryError,))
    tile = 5 if workload == "C" else 2
    message = (
        rf"{workload} electron-relative FP64 {BACKEND.name} out of memory "
        rf"with 3 primaries, 5 bins, .*photon tile {tile}, row tile [1-9][0-9]*"
    )
    with pytest.raises(RuntimeError, match=message) as exc:
        detector_scoring.replay_cone_spectrum(
            rows,
            **{**kwargs, "photon_tile": 5},
            angular_order=6,
            workload=workload,
            survival_order=8,
            source_angular_frame="electron-relative",
            escape_angular_frame="electron-relative",
        )
    assert isinstance(exc.value.__cause__, MemoryError)


@pytest.mark.skipif(BACKEND.name != "cuda", reason="FP64 CUDA transmission parity")
def test_cuda_escape_piece_transmission_matches_array_path():
    from pyrite._backend import xp
    from pyrite.montecarlo.spectrum.segment_escape import mean_transmission
    from pyrite.perf._escape_relative import _cuda_piece_transmission

    fraction = xp.asarray([[0.25, 0.5, 0.5, 0.0, 1.0]])[..., None]
    start = xp.asarray([[0.0, 1.0, 0.0001001, 0.0, 2000.0]])[..., None]
    end = xp.asarray([[0.0001, 1.0, 0.0, 0.0, 2020.0]])[..., None]
    shared = xp.asarray([0.0, 0.5, 1.0, 2.0])
    per_direction = shared * xp.arange(1.0, 6.0)[:, None]
    for mu in (shared, per_direction):
        reference = fraction * mean_transmission(start * mu, end * mu, xp=xp)
        actual = _cuda_piece_transmission()(fraction, start, end, mu)
        xp.testing.assert_array_equal(actual, reference)


@pytest.mark.skipif(BACKEND.name != "cuda", reason="FP64 CUDA arc contraction parity")
@pytest.mark.parametrize("per_row", [False, True])
def test_cuda_packed_arc_survival_matches_array_path(per_row):
    from pyrite._backend import xp
    from pyrite.perf._escape_relative import (
        _arc_survival,
        _packed_arc_survival,
        _stage_arc_geometry,
    )

    rng = np.random.default_rng(172)
    arcs = []
    for region, live in enumerate((np.array([0, 2]), np.array([1, 2, 3]))):
        n_phi = 8 * (region + 1)
        weights = np.full((live.size, 2, n_phi), 1 / n_phi)
        owners = np.repeat(np.arange(weights.size), 2)
        lengths = rng.uniform(0, 80, (2, owners.size))
        arcs.append((region, live, (owners, np.full(owners.size, 0.5), *lengths), weights))
    geometry = _stage_arc_geometry(xp, arcs)
    shape = (4, 24) if per_row else (24,)
    mu = xp.asarray(np.geomspace(1e-9, 1, math.prod(shape)).reshape(shape))
    expected = _arc_survival(xp, geometry, 4, 2, mu).get()
    actual = _packed_arc_survival(xp, geometry, 4, 2, mu).get()
    np.testing.assert_array_equal(actual == 0, expected == 0)
    np.testing.assert_allclose(actual, expected, rtol=3e-15, atol=0)


@pytest.mark.skipif(BACKEND.name != "cuda", reason="FP64 CUDA replay parity")
@pytest.mark.parametrize("photon_endpoint", ["shared", "row-clipped"])
@pytest.mark.parametrize(("workload", "dielectric"), [("C", False), ("D", False), ("D", True)])
def test_relative_cone_cuda_matches_cpu_across_edge_and_endpoints(
    monkeypatch, workload, dielectric, photon_endpoint
):
    from pyrite import _backend
    from pyrite.materials import MediumSpec
    from pyrite.materials.attenuation import plasma_energy_eV
    from pyrite.montecarlo.spectrum import _ordered_bincount
    from pyrite.perf import _escape_relative

    rows, kwargs = _relative_escape_rows()
    if dielectric:
        plasma = plasma_energy_eV(MediumSpec("synthetic", tuple(kwargs["composition"])))
        rows["radiative"].update(
            dielectric_model="ter-mikaelian-v1", plasma_energy_eV_by_layer=(plasma,)
        )
    rows["Ne"] += 1  # Preserve a primary with no scoring rows.
    rows["E_keV"][:2] = [64.0, 85.0]  # Endpoints bracket the W K edge.
    kwargs.update(
        angular_order=6,
        survival_order=4,
        workload=workload,
        source_angular_frame="electron-relative",
        escape_angular_frame="electron-relative",
        photon_endpoint=photon_endpoint,
    )
    with monkeypatch.context() as cpu:
        cpu.setattr(_backend, "xp", np)
        reference = detector_scoring.replay_cone_spectrum(
            rows, **{**kwargs, "photon_tile": 3, "chunk": 2}
        )

    reduce = _ordered_bincount._sum_prepared_bins
    reduce_packet = _escape_relative._reduce_relative_packet
    reductions = []
    packets = []

    def device_reduce(xp, values, gather, bounds):
        assert _backend.is_device_array(values)
        reductions.append(values.size)
        return reduce(xp, values, gather, bounds)

    monkeypatch.setattr(_ordered_bincount, "_sum_prepared_bins", device_reduce)

    def device_packet(xp, tally, yield_, quadrature, spans, layout, endpoint, clipped):
        assert _backend.is_device_array(yield_)
        assert _backend.is_device_array(spans)
        packets.append(spans.shape[0])
        return reduce_packet(xp, tally, yield_, quadrature, spans, layout, endpoint, clipped)

    monkeypatch.setattr(_escape_relative, "_reduce_relative_packet", device_packet)
    actual = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    repeat = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    if workload == "D":
        assert any(spans > 1 for spans in packets)
    else:
        assert reductions
    for name in reference:
        np.testing.assert_allclose(actual[name], reference[name], rtol=1e-12, atol=0)
        np.testing.assert_array_equal(repeat[name], actual[name])
        np.testing.assert_array_equal(actual[name][-1], 0.0)
        assert actual[name][0, -1] == 0.0
        assert np.any(actual[name][1:, -1] > 0.0)


@pytest.mark.parametrize("half_angle_deg", [0.0, -5.0, 181.0, float("nan")])
def test_replay_refuses_cone_half_angle_outside_the_sphere(half_angle_deg):
    rows, kwargs = _relative_escape_rows()
    kwargs["half_angle_deg"] = half_angle_deg
    with pytest.raises(ValueError, match="half-angle"):
        detector_scoring.replay_cone_spectrum(rows, **kwargs, angular_order=4)


@pytest.mark.slow
@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_relative_escape_matches_refined_lab_replay_across_faces():
    rows, kwargs = _relative_escape_rows()
    lab = detector_scoring.replay_cone_spectrum(rows, **kwargs, angular_order=32)
    relative = {
        order: detector_scoring.replay_cone_spectrum(
            rows,
            **kwargs,
            angular_order=8,
            survival_order=order,
            workload="D",
            escape_angular_frame="electron-relative",
        )
        for order in (4, 16)
    }
    for field in ("escape_photons", "escape_energy_eV"):
        coarse = np.max(np.abs(relative[4][field] / lab[field] - 1))
        fine = np.max(np.abs(relative[16][field] / lab[field] - 1))
        # Face switches put kinks in survival, so interpolation converges algebraically.
        assert fine < 6e-4 < coarse < 1e-2
    absorbed = 1 - relative[16]["escape_photons"].sum() / lab["source_photons"].sum()
    assert 0.05 < absorbed < 0.2


def test_row_endpoint_rule_integrates_clipped_panels_exactly():
    from pyrite.perf._endpoint_rule import endpoint_panels, row_endpoint_rule

    bands = [
        (1, detector_scoring.band_panels(20.0, 50.0, [])),
        (3, detector_scoring.band_panels(65.0, 72.0, [69.5])),
        (4, detector_scoring.band_panels(72.0, 300.0, [])),
    ]
    panels = endpoint_panels(bands, order=3)
    endpoint_eV = np.array([10e3, 35e3, 50e3, 60e3, 68e3, 71e3, 250e3, 300e3, 400e3])
    rule = row_endpoint_rule(panels, endpoint_eV)
    np.testing.assert_array_equal(rule.columns, [-1, 1, -1, -1, 3, 3, 4, -1, -1])
    low = np.array([20e3, 65e3, 65e3, 72e3])
    clipped = rule.columns >= 0
    assert np.all(rule.weights_eV[~clipped] == 0)
    assert np.all(rule.nodes_eV[clipped] <= endpoint_eV[clipped, None])
    # Order 3 integrates a quintic exactly on every clipped panel, across the split edge.
    for k in range(6):
        expected = (endpoint_eV[clipped] ** (k + 1) - low ** (k + 1)) / (k + 1)
        actual = np.sum(rule.weights_eV[clipped] * rule.nodes_eV[clipped] ** k, axis=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def _single_row(rows, index):
    per_row = ("elec_id", "E_keV", "L_ang", "r_mid", "v_hat")
    return rows | {key: rows[key][index : index + 1] for key in per_row}


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_row_clipped_endpoints_match_a_row_endpoint_split_reference():
    rows, kwargs = _relative_escape_rows()
    # Endpoints inside bins, on either side of the W K edge, on a bin edge and below the floor.
    rows["E_keV"] = np.array([110.0, 68.0, 85.0, 72.0, 15.0, 69.9])
    kwargs.update(
        angular_order=4,
        survival_order=3,
        photon_tile=5,
        source_angular_frame="electron-relative",
        escape_angular_frame="electron-relative",
    )
    clipped = detector_scoring.replay_cone_spectrum(rows, **kwargs)
    shared = detector_scoring.replay_cone_spectrum(rows, **kwargs, photon_endpoint="shared")
    reference = {name: np.zeros_like(values) for name, values in clipped.items()}
    for index, energy in enumerate(rows["E_keV"]):
        # The beam-energy cap splits this row's own endpoint bin at its endpoint.
        single = detector_scoring.replay_cone_spectrum(
            _single_row(rows, index),
            **{**kwargs, "energy_keV": float(energy)},
            photon_endpoint="shared",
        )
        for name, values in single.items():
            reference[name] += values
    for name, values in clipped.items():
        np.testing.assert_allclose(values, reference[name], rtol=1e-12, atol=0)
        # Rows ending inside a bin change only that bin; the shared bins are reused.
        assert np.any(values != shared[name])
        np.testing.assert_array_equal(values[:, 0], shared[name][:, 0])


@pytest.mark.skipif(BACKEND.name != "cpu", reason="FP64 CPU replay oracle")
def test_row_clipped_endpoint_removes_the_shared_rule_jump_error():
    rows, kwargs = _relative_escape_rows()
    rows["E_keV"] = np.array([110.0, 68.0, 85.0, 93.0, 104.0, 117.0])
    kwargs.update(angular_order=4, workload="C", source_angular_frame="electron-relative")

    def bins(order, rule):
        scores = detector_scoring.replay_cone_spectrum(
            rows, **{**kwargs, "energy_order": order}, photon_endpoint=rule
        )
        return scores["source_photons"].sum(axis=0)

    reference = bins(24, "row-clipped")

    def error(order, rule):
        return np.max(np.abs(bins(order, rule) / reference - 1))

    # Shared nodes stall at the in-bin jump; clipped panels converge to the DDCS knots.
    assert error(4, "row-clipped") < 3e-5
    assert min(error(4, "shared"), error(12, "shared")) > 1e-2


@pytest.mark.parametrize(
    "frames", [{}, {"source_angular_frame": "electron-relative"}, {"escape_angle_tile": 2}]
)
def test_row_clipped_endpoints_refuse_lab_frame_routes(frames):
    rows, kwargs = _relative_escape_rows()
    with pytest.raises(ValueError, match="row-clipped"):
        detector_scoring.replay_cone_spectrum(
            rows, **kwargs, **frames, angular_order=2, photon_endpoint="row-clipped"
        )


@pytest.mark.parametrize(
    ("rule", "workload", "source", "escape", "expected"),
    [
        (None, "CD", "electron-relative", "electron-relative", "row-clipped"),
        (None, "C", "electron-relative", "lab", "row-clipped"),
        (None, "D", "lab", "electron-relative", "row-clipped"),
        (None, "CD", "electron-relative", "lab", "shared"),
        (None, "CD", "lab", "lab", "shared"),
        ("shared", "CD", "electron-relative", "electron-relative", "shared"),
    ],
)
def test_photon_endpoint_defaults_to_row_clipped_on_relative_routes(
    rule, workload, source, escape, expected
):
    actual = detector_scoring.effective_photon_endpoint(rule, workload, source, escape)
    assert actual == expected
