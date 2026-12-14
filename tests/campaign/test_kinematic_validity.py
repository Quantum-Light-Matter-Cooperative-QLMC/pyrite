"""Runtime warning/provenance behavior for the central-ray Born screen."""

import json
import warnings

import numpy as np
import pytest

from pyrite import api
from pyrite.campaign.config import MATERIALS, material_sweep
from pyrite.campaign.kinematic_validity import (
    KinematicValidityWarning,
    case_kinematic_validity,
    warn_kinematic_validity,
)
from pyrite.campaign.sweep import BeamSpec, build_cases
from pyrite.checkpoints.persistence import _IncrementalManifest, _manifest_save
from pyrite.materials.crystal import CRYSTALS, HBARC_EV_ANG


def _case(**changes):
    return {
        "name": "audit",
        "crystal": "silicon",
        "hkl_list": [(2, 2, 0)],
        "B_ang2": 0.0,
        "E0_keV": 100_000.0,
        "thickness_ang": 1e7,
        "theta_obs_rad": np.deg2rad(170),
        "tilt_deg": -5.0,
        "surface_hkl": (1, 1, 0),
        **changes,
    }


def test_warning_once_per_case_reflection_and_json_provenance(tmp_path):
    case = _case(hkl_list=[(2, 2, 0), (2, 2, 0), (-2, -2, 0)])
    with pytest.warns(KinematicValidityWarning) as emitted:
        warn_kinematic_validity(case)
    assert len(emitted) == 1
    audit = api.run_provenance(case, None)["kinematic_validity"]
    assert len(audit["reflections"]) == 2
    assert audit["reflections"][0]["extinction_reachable"]
    assert audit["reflections"][1]["status"] == "no_positive_resonance"
    json.dumps(audit, allow_nan=False)
    records = {"audit": {100_000.0: {"case": case}}}
    path = tmp_path / "checkpoint"
    _manifest_save(path, records)
    manifest = json.loads((path / "meta.json").read_text())
    assert manifest["kinematic_validity"][0]["audit"] == audit
    incremental = _IncrementalManifest()
    incremental.add(records)
    assert incremental.manifest()["kinematic_validity"] == manifest["kinematic_validity"]
    assert "kinematic_validity" not in case


def test_orientation_and_layer_thickness():
    base = _case()
    first = case_kinematic_validity(base)["reflections"][0]
    rotated = case_kinematic_validity(_case(tilt_deg=30))["reflections"][0]
    beta = np.sqrt(1 - (1 + 100_000_000 / 510_998.95) ** -2)
    g = 2 * np.pi * np.sqrt(8) / CRYSTALS["silicon"]["lattice"]["a"]
    expected = (
        HBARC_EV_ANG * beta * g * np.cos(np.deg2rad(30)) / (1 - beta * np.cos(np.deg2rad(170)))
    )
    assert rotated["photon_energy_eV"] == pytest.approx(expected)
    assert rotated["photon_energy_eV"] < first["photon_energy_eV"]
    layered = _case(
        layer_radiators=[None, base],
        abs_layers=[(0, 1e6, [("Si", 0.05)]), (1e6, 1e6 + 100, [("Si", 0.05)])],
    )
    reflection = case_kinematic_validity(layered)["reflections"][0]
    assert reflection["layer"] == 1
    assert reflection["thickness_ang"] == 100
    assert not reflection["extinction_reachable"]


def test_case_lowering_warns_for_thick_silicon():
    sweep = material_sweep(
        "silicon",
        thickness_ang=1e7,
        tilt_deg=-5,
        tilt_azim_deg=0,
        theta_obs_deg=170,
        beam=BeamSpec(energy_keV=100_000),
        beam_uvw=(1, 1, 0),
    )
    with pytest.warns(KinematicValidityWarning):
        cases = build_cases(
            sweep,
            inelastic_model="continuous",
            straggling=False,
            elastic_model="mott",
            bremsstrahlung_model="eedl",
            radiative_model="uncoupled",
        )
    assert cases
    assert "kinematic_validity" not in cases[0].to_dict()


def test_transport_only_case_lowering_omits_photon_born_screen(monkeypatch):
    from pyrite.campaign import kinematic_validity as screen
    from pyrite.campaign.config import default_settings, trajectory_sweep

    calls = []
    monkeypatch.setattr(screen, "warn_kinematic_validity", lambda case: calls.append(case["name"]))
    sweep = trajectory_sweep("hopg", energies=(30,), tilts=(45,), thickness_ang=20000)

    cases = api.build_configured_cases(sweep, default_settings(), check_kinematic_validity=False)
    assert cases
    assert calls == []

    api.build_configured_cases(sweep, default_settings())
    assert len(calls) == len(cases)


@pytest.mark.slow
@pytest.mark.parametrize("material", MATERIALS)
def test_standard_profile_passes_screen(material):
    # Resolve all configured energies/orientations/thicknesses, no transport,
    # external tables or GPU probes. The acceptance is a catalog audit.
    sweep = material_sweep(material)
    with warnings.catch_warnings():
        warnings.simplefilter("error", KinematicValidityWarning)
        build_cases(
            sweep,
            inelastic_model="continuous",
            straggling=False,
            elastic_model="mott",
            bremsstrahlung_model="eedl",
            radiative_model="uncoupled",
        )


def test_extinction_alone_does_not_warn_off_bragg():
    case = _case(theta_obs_rad=np.deg2rad(119))
    audit = case_kinematic_validity(case)["reflections"][0]
    assert audit["extinction_reachable"] and not audit["photon_mixing"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", KinematicValidityWarning)
        warn_kinematic_validity(case)


def test_batched_optics_pair_each_reflection_with_its_resonance():
    from pyrite.materials.crystal import chi_g, crystal_absorption_length_ang

    audit = case_kinematic_validity(_case(hkl_list=[(1, 1, 1), (-1, -1, -1), (2, 2, 0), (4, 4, 0)]))
    for record in audit["reflections"]:
        if record["status"] != "evaluated":
            continue
        energy = record["photon_energy_eV"]
        # xraydb's local spline brackets depend on the energy-array span;
        # tolerate 1 ppm while rejecting row/energy mispairing by orders more.
        expected = abs(chi_g("silicon", tuple(record["hkl"]), energy, 0, True))
        assert record["chi_abs"] == pytest.approx(expected, rel=1e-6)
        expected_absorption = float(crystal_absorption_length_ang("silicon", energy))
        assert record["absorption_length_ang"] == pytest.approx(expected_absorption, rel=1e-6)


def test_unsupported_optical_energy_is_recorded():
    audit = case_kinematic_validity(_case(E0_keV=1e-6))
    assert audit["reflections"][0]["status"] == "outside_optical_data"
    json.dumps(audit, allow_nan=False)


def test_high_order_silicon_set_stays_kinematic_and_ranks_with_born_parameter():
    """#1173 P1: the full |g| <= 22 /A Si set at 300 keV never trips photon mixing.

    The central-ray Born parameter falls with the ``dominant_reflections``
    ranking metric (both scale as |F_g| e^-W / g^2), so the strongest
    reflection sets the maximum and every high-order line is more kinematic.
    """
    from pyrite.materials.crystal import dominant_reflections, reciprocal_g_vector

    case = build_cases(
        material_sweep(
            "silicon", thickness_ang=1e5, energy_keV=300.0, tilt_deg=45, tilt_azim_deg=180
        ),
        n_electrons=1,
        n_electrons_brem=1,
    )[0]
    hkls = dominant_reflections(
        "silicon", n_families=10**9, B_ang2=case["B_ang2"], g_max_invang=22.0
    )
    assert len(hkls) == 5408
    records = []
    for start in range(0, len(hkls), 400):
        part = dict(case, hkl_list=hkls[start : start + 400])
        records.extend(case_kinematic_validity(part)["reflections"])
    evaluated = [r for r in records if r["status"] == "evaluated"]
    assert len(evaluated) > 2600
    dyn = np.array([r["dyn"] for r in evaluated])
    assert not any(r["photon_mixing"] for r in evaluated)
    assert dyn.max() == pytest.approx(6.54e-5, rel=0.02)
    lattice = CRYSTALS["silicon"]["lattice"]
    g = np.array(
        [np.linalg.norm(reciprocal_g_vector(tuple(r["hkl"]), lattice)[0]) for r in evaluated]
    )
    low, high = dyn[g <= 6.0], dyn[g >= 18.0]
    assert low.size and high.size
    assert np.median(high) < 1e-2 * np.median(low)


@pytest.mark.parametrize(("coupling", "expected"), [(0.024, "isolated"), (0.026, "overlap")])
def test_pair_threshold_resolves_between_energy_nodes(monkeypatch, coupling, expected):
    """Validation: photon-reflection-isolation"""
    from pyrite.montecarlo.spectrum import dtr_isolation as screen

    rows = [(1, 0, 0), (2, 0, 0)]
    vectors = dict(zip(rows, (np.array([0, 0, -2]), np.array([1, 0, -2])), strict=True))
    monkeypatch.setattr(screen, "reflection_vector", lambda case, radiator, row: vectors[row])
    monkeypatch.setattr(
        screen,
        "_coupling_envelope",
        lambda radiator, rows, energy: dict.fromkeys(rows | {(-1, 0, 0)}, coupling / 2),
    )
    energy = np.array([0.9, 1.4]) * HBARC_EV_ANG
    audit = screen.reflection_isolation(
        {}, {"hkl_list": rows}, energy, np.array([[0.0, 0.0, 1.0]]), 1e8, np.ones(2)
    )
    assert audit["status"] == expected
    # The two normalized vacuum detunings meet at k=9/8 A^-1.
    # The small finite-slab addition is negligible at this thickness.
    assert audit["pairs"][0]["separation"] == pytest.approx(0.5 / coupling, rel=1e-5)


def test_isolation_angular_overlap_degeneracy_and_unknown_widths(monkeypatch):
    """A second ray can bring a weak row into exact Bragg coincidence."""
    from pyrite.montecarlo.spectrum import dtr_isolation as screen

    rows = [(1, 0, 0), (2, 0, 0)]
    vectors = dict(zip(rows, (np.array([0, 0, -2]), np.array([1, 0, -2])), strict=True))
    monkeypatch.setattr(screen, "reflection_vector", lambda case, radiator, row: vectors[row])
    monkeypatch.setattr(
        screen, "_coupling_envelope", lambda *args: {rows[0]: 0.001, rows[1]: 0.0, (-1, 0, 0): 0.0}
    )
    energy = np.array([0.9, 1.4]) * HBARC_EV_ANG
    rays = np.array([[0.0, 0.0, 1.0], [-1 / np.sqrt(5), 0.0, 2 / np.sqrt(5)]])

    def audit(hkls, directions, eps):
        return screen.reflection_isolation({}, {"hkl_list": hkls}, energy, directions, 1e5, eps)

    isolated = audit(rows, rays[:1], np.ones(2))
    assert isolated["status"] == "isolated"
    overlap = audit(rows, rays, np.ones(2))
    assert overlap["status"] == "overlap"
    assert overlap["pairs"][0]["ray"] == 1
    assert overlap["pairs"][0]["separation"] < 1e-10
    assert audit(rows[::-1] + rows, rays, np.ones(2)) == overlap
    assert audit([rows[0], rows[0]], rays, None)["status"] == "isolated"
    assert audit(rows, rays, None)["pairs"][0]["reason"] == "missing mean optical data"
    assert audit(rows, np.array([[1.0, 0.0, 0.0]]), np.ones(2))["status"] == "unknown"
    vectors[rows[1]] = vectors[rows[0]]
    assert audit(rows, rays[:1], np.ones(2))["status"] == "overlap"
