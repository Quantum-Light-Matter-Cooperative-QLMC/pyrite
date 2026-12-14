"""Opt-in two-beam production scoring, identities and replay."""

from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite._physics_provenance import resolved_physics_view
from pyrite.checkpoints import _checkpoint_store
from pyrite.config import FixedSampling, RadiationNumerics
from pyrite.montecarlo import runner
from pyrite.montecarlo.spectrum.dtr_history import DTR_MODEL, ISOLATED_DTR_MODEL
from pyrite.montecarlo.trajectories import read_trajectory_artifact, write_trajectory_artifact
from pyrite.results.store import store_result


def _scene(mode="two-beam"):
    return pr.Scene(
        pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch()),
        pr.geometry.Slab("hopg", thickness_ang=100.0, tilt_deg=30.0, width=None, height=None),
        pr.Detector(),
        physics=pr.Physics(
            transition_radiation=mode, radiative_model="uncoupled", bremsstrahlung_model="eedl"
        ),
    )


def _numerics():
    return pr.Numerics(
        sampling=FixedSampling(cxr_histories=3, brem_histories=3),
        radiation=RadiationNumerics(
            cxr_reflections=pr.config.CxrReflections(max_reflections=1),
            energy_bins=pr.detectors.EnergyBins(
                cxr=np.linspace(500.0, 1500.0, 9), brem=np.array([500.0, 5000.0])
            ),
        ),
    )


def test_selector_is_explicit_and_provenance_is_distinct():
    off = api.build_case(_scene("none"), _numerics())
    on = api.build_case(_scene(), _numerics())
    assert "transition_radiation" not in off
    assert on["transition_radiation"]["model"] == "two-beam"
    assert (
        dict(resolved_physics_view(on, table_markers={}).model_markers)["transition_model"]
        == DTR_MODEL
    )


def test_live_two_beam_path_bypasses_the_legacy_line_amplitude(monkeypatch):
    case = api.build_case(_scene(), _numerics()).to_dict()
    transport = runner._transport_case(case)

    def forbidden(*args, **kwargs):
        raise AssertionError("the opt-in model must replace the legacy PXR/CBS scorer")

    monkeypatch.setattr(runner.case_driver, "mc_cxr_spectrum", forbidden)
    output = runner._spectrum_case(case, transport)
    total = output["spec"] + output["spec_transition"]
    assert np.all(np.isfinite(total))
    assert np.all(total >= 0)
    assert np.any(total > 0)


def test_turning_off_does_not_invoke_two_beam_solver(monkeypatch):
    from pyrite.montecarlo.runner import dtr_emission

    def forbidden(*args, **kwargs):
        raise AssertionError("off must not score two-beam radiation")

    monkeypatch.setattr(dtr_emission, "case_dtr_spectrum", forbidden)
    case = api.build_case(_scene("none"), _numerics()).to_dict()
    output = runner._spectrum_case(case, runner._transport_case(case))
    assert "spec_transition" not in output


@pytest.fixture(scope="module")
def dtr_run():
    case = api.build_case(_scene(), _numerics()).to_dict()
    transport = runner._transport_case(case)
    return case, transport, runner._spectrum_case(case, transport)


def test_zero_harmonics_leave_only_the_separate_tr_component(dtr_run, monkeypatch):
    from pyrite.montecarlo.runner import dtr_emission

    case, transport, _ = dtr_run
    original = dtr_emission._row_parameters

    def zero(case, energy):
        return original(case, energy) | dict(
            chi_transfer=0.0,
            chi_reverse=0.0,
            potential_transfer_over_m=0.0,
            potential_reverse_over_m=0.0,
        )

    monkeypatch.setattr(dtr_emission, "_row_parameters", zero)
    output = runner._spectrum_case(case, transport)
    np.testing.assert_array_equal(output["spec"], 0.0)
    assert np.any(output["spec_transition"] > 0)


def test_two_beam_checkpoint_and_full_streamed_replay(dtr_run, tmp_path):
    case, transport, live = dtr_run
    records = {}
    store_result(records, dict(case), live)
    _checkpoint_store.save("hopg", tmp_path, records)
    restored = next(iter(next(iter(_checkpoint_store.load("hopg", tmp_path).values())).values()))
    for key in ("spec", "spec_transition"):
        np.testing.assert_array_equal(restored[key], live[key])
    inputs = {key: value for key, value in transport.items() if key != "segs"}
    path = write_trajectory_artifact(
        tmp_path / "dtr.h5", transport["segs"], case=case, spectrum_inputs=inputs
    )
    full = runner.spectrum_from_artifact(read_trajectory_artifact(path))
    streamed = runner.stream_spectrum_from_artifact(path, max_segments=1)
    for key in ("spec", "spec_transition"):
        np.testing.assert_array_equal(full[key], live[key])
        np.testing.assert_allclose(streamed[key], live[key], rtol=1e-9, atol=1e-18)


def test_two_beam_reline_uses_the_same_amplitude_path(dtr_run):
    case, transport, live = dtr_run
    spec, coherent, _characteristic, tr = runner._cxr_pair_for_case(
        case,
        transport["E_grid"],
        want_coherent=False,
        return_characteristic=True,
        return_transition=True,
    )
    assert coherent is None
    np.testing.assert_array_equal(spec, live["spec"])
    np.testing.assert_array_equal(tr, live["spec_transition"])


def test_public_result_includes_the_signed_correction(dtr_run):
    result = pr.simulate(
        _scene().beam,
        _scene().target,
        _scene().detector,
        physics=_scene().physics,
        numerics=_numerics(),
    )
    np.testing.assert_allclose(
        result.combined_cxr().density,
        dtr_run[2]["spec"] + dtr_run[2]["spec_transition"] + dtr_run[2]["spec_characteristic"],
    )


def test_coherent_companion_uses_the_joint_field_population():
    from pyrite.campaign.beam import PointSpot

    scene = _scene()
    scene = replace(
        scene,
        beam=replace(scene.beam, transverse=PointSpot()),
        physics=replace(scene.physics, emission=("incoherent", "coherent")),
    )
    case = api.build_case(scene, _numerics()).to_dict()
    output = runner._spectrum_case(case, runner._transport_case(case))
    assert np.all(np.isfinite(output["spec_coherent"]))
    assert not np.array_equal(output["spec_coherent"], output["spec"])
    from pyrite.montecarlo.runner.dtr_emission import _power

    fields = np.ones((2, 3, 3), complex)
    np.testing.assert_allclose(_power(fields, 3, population=5), 15.0)
    np.testing.assert_allclose(_power(fields, 3, population=1), 3.0)


def test_dataset_identity_tracks_model_and_termination():
    from pyrite.campaign.config import default_settings, material_sweep
    from pyrite.campaign.profiles import dataset_identity

    base = default_settings()
    sweep = material_sweep("hopg")
    off = dataset_identity("hopg", base, sweep)
    on = dataset_identity("hopg", replace(base, transition_radiation="two-beam"), sweep)
    shifted = dataset_identity(
        "hopg",
        replace(
            base, transition_radiation="two-beam", transition_lattice_origin_ang=(0.0, 0.0, 1.0)
        ),
        sweep,
    )
    assert "transition_lattice_origin_ang" not in off["resolved_parameters"]["settings"]
    assert on["resolved_parameters"]["transition_model"] == ISOLATED_DTR_MODEL
    assert len({row["parameter_sha256"] for row in (off, on, shifted)}) == 3


def test_unsupported_configs_refuse_before_transport():
    with pytest.raises(ValueError, match="equal line and continuum"):
        api.build_case(
            _scene(), replace(_numerics(), sampling=replace(_numerics().sampling, brem_histories=2))
        )
    with pytest.raises(ValueError, match="three finite"):
        pr.Physics(
            transition_radiation="two-beam", transition_lattice_origin_ang=(float("nan"), 0.0, 0.0)
        )
    with pytest.raises(ValueError, match="requires transition_radiation"):
        pr.Physics(transition_lattice_origin_ang=(0.0, 0.0, 1.0))


@pytest.mark.parametrize("mode", ["none", "history"])
def test_automatic_joint_solver(monkeypatch, mode):
    """Validation: photon-dynamical-selection"""
    from pyrite.campaign import kinematic_validity as screen

    flags = dict(photon_mixing=True, extinction_reachable=True)
    monkeypatch.setattr(screen, "case_kinematic_validity", lambda case: {"reflections": [flags]})
    explicit = api.build_case(_scene(), _numerics())
    auto = api.build_case(_scene(mode), _numerics())
    assert auto.get("transition_radiation") == explicit["transition_radiation"]
    flags["extinction_reachable"] = False
    weak = api.build_case(_scene(mode), _numerics())
    assert (weak.get("transition_radiation") or {}).get("model") != "two-beam"


def test_thick_silicon_selects_joint_field():
    from pyrite.campaign.transition_cases import resolve_dynamical_diffraction

    case = replace(
        api.build_case(_scene("none"), _numerics()),
        crystal="silicon",
        hkl_list=[(2, 2, 0)],
        B_ang2=0.0,
        E0_keV=100000.0,
        thickness_ang=1e7,
        theta_obs_rad=np.deg2rad(170),
        tilt_deg=-5.0,
        beam_uvw=None,
        surface_hkl=(1, 1, 0),
    )
    assert resolve_dynamical_diffraction(case)["transition_radiation"]["model"] == "two-beam"

    isolated = replace(case, hkl_list=[(2, 2, 0), (4, 4, 0)])
    resolved = resolve_dynamical_diffraction(isolated)
    assert resolved["transition_radiation"]["model"] == "two-beam"
    assert resolved["photon_reflection_isolation"]["status"] == "isolated"


@pytest.mark.parametrize("mode", ["none", "history", "two-beam"])
def test_overlap_fallback_identifies_pairs_and_keeps_all_lines(monkeypatch, mode):
    from pyrite.campaign import kinematic_validity as screen
    from pyrite.campaign.transition_cases import resolve_dynamical_diffraction
    from pyrite.montecarlo.runner.dtr_emission import PhotonReflectionIsolationWarning

    case = api.build_case(_scene(mode), _numerics())
    monkeypatch.setattr(
        screen,
        "case_kinematic_validity",
        lambda case: {"reflections": [{"photon_mixing": True, "extinction_reachable": True}]},
    )
    # For n_z > 0 in this fixture, the two Friedel mates meet opposite
    # propagation branches at the same Bragg energy.
    case = replace(
        case,
        hkl_list=[(0, 0, 2), (0, 0, -2), (0, 0, 2)],
        E_grid_line=np.array([500.0, 5000.0]),
    )
    with pytest.warns(
        PhotonReflectionIsolationWarning, match=r"separation=.*threshold=.*kinematically"
    ) as caught:
        resolved = resolve_dynamical_diffraction(case)
    assert len(caught) == 1
    assert set(resolved["hkl_list"]) == {(0, 0, -2), (0, 0, 2)}
    assert resolved.get("transition_radiation") == (
        None if mode == "none" else {"model": "planar-stack", "coherence": "history"}
    )
    assert resolved["photon_reflection_isolation"]["status"] == "overlap"
    assert resolve_dynamical_diffraction(resolved) is resolved


def test_multi_reflection_selection_and_replay(dtr_run, tmp_path, monkeypatch):
    """Validation: photon-isolated-joint-field"""
    from pyrite.campaign import kinematic_validity as screen
    from pyrite.campaign.transition_cases import resolve_dynamical_diffraction

    base, transport, single = dtr_run
    hkl_weak = (0, 0, 4)
    case = replace(api.build_case(_scene(), _numerics()), hkl_list=[hkl_weak, *base["hkl_list"]])
    explicit = resolve_dynamical_diffraction(case)
    assert explicit["photon_reflection_isolation"]["status"] == "isolated"
    planar = replace(api.build_case(_scene("none"), _numerics()), hkl_list=case["hkl_list"])
    flags = {"photon_mixing": True, "extinction_reachable": True}
    monkeypatch.setattr(
        screen, "case_kinematic_validity", lambda case: {"reflections": [flags, {}]}
    )
    auto = resolve_dynamical_diffraction(planar)
    assert auto["transition_radiation"] == explicit["transition_radiation"]
    explicit_output = runner._spectrum_case(explicit, transport)
    output = runner._spectrum_case(auto, transport)
    np.testing.assert_array_equal(output["spec"], explicit_output["spec"])
    flags["extinction_reachable"] = False
    assert resolve_dynamical_diffraction(planar) is planar

    reversed_duplicates = case["hkl_list"][::-1] + case["hkl_list"]
    repeated = replace(case, hkl_list=reversed_duplicates)
    repeated = resolve_dynamical_diffraction(repeated)
    assert repeated["photon_reflection_isolation"] == explicit["photon_reflection_isolation"]
    np.testing.assert_array_equal(
        runner._spectrum_case(repeated, transport)["spec"], output["spec"]
    )
    other = runner._spectrum_case({**base, "hkl_list": [hkl_weak]}, transport)
    assert np.any(other["spec"] != 0)
    np.testing.assert_allclose(
        output["spec"], single["spec"] + other["spec"], rtol=2e-10, atol=1e-18
    )
    np.testing.assert_array_equal(output["spec_transition"], single["spec_transition"])
    assert np.all(output["spec"] + output["spec_transition"] >= -1e-18)

    inputs = {key: value for key, value in transport.items() if key != "segs"}
    path = write_trajectory_artifact(
        tmp_path / "dtr-multi.h5", transport["segs"], case=auto, spectrum_inputs=inputs
    )
    full = runner.spectrum_from_artifact(read_trajectory_artifact(path))
    streamed = runner.stream_spectrum_from_artifact(path, max_segments=1)
    for key in ("spec", "spec_transition"):
        np.testing.assert_array_equal(full[key], output[key])
        np.testing.assert_allclose(streamed[key], output[key], rtol=1e-9, atol=1e-18)
    assert full["photon_reflection_isolation"] == streamed["photon_reflection_isolation"]


def test_zero_multi_reflection_harmonics(dtr_run, monkeypatch):
    from pyrite.montecarlo.runner import dtr_emission

    case, transport, _ = dtr_run
    original = dtr_emission._row_parameters

    def zero(case, energy, hkl=None):
        return original(case, energy, hkl) | dict(
            chi_transfer=0.0,
            chi_reverse=0.0,
            potential_transfer_over_m=0.0,
            potential_reverse_over_m=0.0,
        )

    monkeypatch.setattr(dtr_emission, "_row_parameters", zero)
    output = runner._spectrum_case({**case, "hkl_list": [(0, 0, 2), (0, 0, 4)]}, transport)
    np.testing.assert_allclose(output["spec"], 0.0, atol=1e-22)
    assert np.any(output["spec_transition"] > 0)


def test_directional_overlap_falls_back_for_every_ray(dtr_run):
    from pyrite.campaign.transition_cases import resolve_dynamical_diffraction
    from pyrite.montecarlo.runner._case_geometry import _case_geometry
    from pyrite.montecarlo.runner.dtr_emission import PhotonReflectionIsolationWarning

    _, transport, _ = dtr_run
    energy = np.linspace(1700.0, 2100.0, 9)
    case = replace(
        api.build_case(_scene(), _numerics()),
        hkl_list=[(0, 0, -2), (0, 0, 2), (0, 0, 2)],
        E_grid_line=energy,
        theta_obs_rad=np.deg2rad(105.0),
    )
    joint = resolve_dynamical_diffraction(case)
    assert joint["transition_radiation"]["model"] == "two-beam"
    _, _, _, direction, _ = _case_geometry(case)
    directions = np.array([direction, [0.0, 0.0, 1.0]])
    with pytest.warns(PhotonReflectionIsolationWarning, match="history planar TR") as caught:
        output = runner._directional_outputs(joint, {**transport, "E_grid": energy}, directions)
    assert len(caught) == 1
    assert output["photon_reflection_isolation"]["status"] == "overlap"
    assert output["photon_reflection_isolation"]["pairs"][0]["ray"] == 1
    planar = replace(
        api.build_case(_scene("history"), _numerics()),
        hkl_list=[(0, 0, -2), (0, 0, 2)],
        E_grid_line=energy,
        theta_obs_rad=np.deg2rad(105.0),
    )
    reference = runner._directional_outputs(planar, {**transport, "E_grid": energy}, directions)
    for key in ("spec_by_direction", "spec_transition_by_direction"):
        np.testing.assert_array_equal(output[key], reference[key])


@pytest.mark.parametrize(
    ("amplitudes", "expected"), [((-0.125, -0.25), -0.671875), ((-1.0, -1.0), -1.0)]
)
def test_signed_corrections_keep_one_bare_solve_and_bound_projection(
    monkeypatch, amplitudes, expected
):
    from types import SimpleNamespace

    from pyrite.montecarlo.runner import dtr_emission

    rows = [(1, 0, 0), (2, 0, 0)]
    reference = np.array([[[1.0, 0.0, 0.0]]])
    bare = np.array([[[2.0, 0.0, 0.0]]])
    calls = []
    monkeypatch.setattr(dtr_emission, "_row_parameters", lambda case, energy, hkl: {"hkl": hkl})

    def fields(energy, n, stack, current, *, hkl, solve_bare):
        calls.append((hkl, solve_bare))
        field = bare + amplitudes[rows.index(hkl)] * reference
        return field, bare if solve_bare else None

    monkeypatch.setattr(dtr_emission, "two_beam_current_fields", fields)
    correction = dtr_emission._independent_corrections(
        {"hkl_list": rows + rows[::-1]},
        np.array([2000.0]),
        np.array([0.0, 0.0, 1.0]),
        [],
        SimpleNamespace(histories=1),
        reference,
        None,
    )
    assert calls == [(rows[0], True), (rows[1], False)]
    assert float(correction[0]) == pytest.approx(expected)
    combined = 1.0 + float(correction[0])
    coherent_sum = (1.0 + sum(amplitudes)) ** 2
    assert combined >= 0
    assert abs(coherent_sum - combined) <= 2 * abs(np.prod(amplitudes))


@pytest.mark.parametrize("mode", ["none", "two-beam"])
def test_unknown_fourier_data_falls_back_before_scoring(dtr_run, monkeypatch, mode):
    from pyrite.campaign import kinematic_validity as screen
    from pyrite.campaign.transition_cases import resolve_dynamical_diffraction
    from pyrite.montecarlo.runner.dtr_emission import PhotonReflectionIsolationWarning
    from pyrite.montecarlo.spectrum import dtr_isolation

    _, transport, _ = dtr_run
    case = replace(api.build_case(_scene(mode), _numerics()), hkl_list=[(0, 0, 2), (0, 0, 4)])
    monkeypatch.setattr(
        screen,
        "case_kinematic_validity",
        lambda case: {"reflections": [{"photon_mixing": True, "extinction_reachable": True}]},
    )
    monkeypatch.setattr(
        dtr_isolation,
        "_coupling_envelope",
        lambda radiator, rows, energy: dict.fromkeys(rows, np.nan),
    )
    with pytest.warns(
        PhotonReflectionIsolationWarning, match="missing Fourier optical data"
    ) as caught:
        resolved = resolve_dynamical_diffraction(case)
    assert len(caught) == 1
    output = runner._spectrum_case(resolved, transport)
    assert output["photon_reflection_isolation"]["status"] == "unknown"
    assert ("spec_transition" in output) == (mode == "two-beam")
    assert np.all(np.isfinite(output["spec"]))


def test_coherent_multi_reflection_correction_vanishes_with_zero_drive(dtr_run, monkeypatch):
    from pyrite.montecarlo.runner import dtr_emission

    base, transport, single = dtr_run
    assert np.any(single["spec_transition"] > 0)
    monkeypatch.setattr(
        dtr_emission,
        "two_beam_current_fields",
        lambda energy, n, stack, current, **params: (
            np.zeros((len(energy), current.histories, 3)),
            np.zeros((len(energy), current.histories, 3)),
        ),
    )
    inputs = (transport["segs"], transport["E_grid"], transport["n_hat"])
    for rows in (base["hkl_list"], [(0, 0, 2), (0, 0, 4)]):
        correction = dtr_emission.case_dtr_spectrum(
            {**base, "hkl_list": rows, "bunch_charge_pc": 0.0000005}, *inputs, coherent=True
        )
        np.testing.assert_array_equal(correction, 0.0)


def test_scene_and_configured_sweep_share_explicit_isolation():
    from pyrite.campaign.config import default_settings, material_sweep
    from pyrite.campaign.legacy import adapt_configured_sweep
    from pyrite.campaign.sweep import BeamSpec
    from pyrite.montecarlo.runner.dtr_emission import PhotonReflectionIsolationWarning

    scene = _scene()
    numerics = replace(
        _numerics(),
        radiation=RadiationNumerics(
            cxr_reflections=pr.config.CxrReflections(max_reflections=2),
            energy_bins=pr.detectors.EnergyBins(
                cxr=np.linspace(500.0, 5000.0, 9), brem=np.array([500.0, 5000.0])
            ),
        ),
    )
    sweep = material_sweep(
        "hopg",
        beam=BeamSpec(energy_keV=30.0),
        detector=scene.detector,
        target=scene.target_spec,
        thickness_ang=100.0,
        tilt_deg=30.0,
        tilt_azim_deg=0.0,
        cxr_grid_policy=None,
    )
    configured = adapt_configured_sweep(sweep, default_settings())
    with pytest.warns(PhotonReflectionIsolationWarning) as scene_warnings:
        scene_case = api.build_case(scene, numerics)
    with pytest.warns(PhotonReflectionIsolationWarning) as sweep_warnings:
        (sweep_case,) = api.build_sweep_cases(configured, numerics, physics=scene.physics)
    assert len(scene_warnings) == len(sweep_warnings) == 1
    assert sweep_case["photon_reflection_isolation"] == scene_case["photon_reflection_isolation"]
    assert sweep_case["transition_radiation"] == scene_case["transition_radiation"]
