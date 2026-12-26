"""BeamPhysics import anchors, using the actual optional package."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.constants import c, electron_mass, elementary_charge

from pyrite import Beam

beamphysics = pytest.importorskip("beamphysics")
REST_EV = electron_mass * c**2 / elementary_charge


def group():
    # The last row is a probe. Its much larger charge, energy and earlier
    # time must not affect normalization, grid bounds or the screen clock.
    return beamphysics.ParticleGroup(
        data=dict(
            species="electron",
            x=[1e-6, -2e-6, 0.0],
            y=0.0,
            z=0.1,
            px=0.0,
            py=0.0,
            pz=REST_EV * np.array([0.75, 0.375, 2.0]),
            t=[4e-12, 1e-12, -8e-12],
            weight=[1e-12, 3e-12, 9e-12],
            status=[1, 1, 3],
        )
    )


def test_live_charge_and_joint_screen_draws():
    beam = Beam.from_particle_group(group(), z_origin_m=0.1, rep_rate_hz=1e6)
    assert beam.bunch_charge_pc == pytest.approx(4.0)
    # 3-4-5 triangle gives total energy 5/4 mc² for the first row.
    assert beam.energy_keV == pytest.approx(REST_EV / 4000)
    data = beam.to_spec().imported_beam()
    np.testing.assert_allclose(data.probabilities, [0.25, 0.75])
    pos, direction, energy, ct = data.sample(2048, 17, 0.1)
    first = pos[:, 0] > 0
    assert 0.20 < first.mean() < 0.30
    np.testing.assert_allclose(pos[:, 0], np.where(first, 1e4, -2e4))
    np.testing.assert_allclose(direction[:, 2], 1.0)
    np.testing.assert_allclose(energy[first], REST_EV / 4000)
    np.testing.assert_allclose(ct, np.where(first, 3e-12 * c * 1e10, 0.0))
    assert Beam.from_spec(beam.to_spec()) == beam
    assert replace(beam, rep_rate_hz=2e6).bunch_charge_pc == beam.bunch_charge_pc


@pytest.mark.slow
def test_public_simulation_and_replay(tmp_path):
    import pyrite
    from pyrite.config import CxrReflections, FixedSampling, Numerics, RadiationNumerics
    from pyrite.detectors import Detector, EnergyBins
    from pyrite.geometry import Slab
    from pyrite.scoring import ScoringRefusedError
    from pyrite.storage import load_trajectories, save_trajectories
    from pyrite.transport import simulate_trajectories

    particles = group()
    particles.pz = REST_EV * np.array([0.35, 0.36, 2.0])
    path = tmp_path / "beam.h5"
    particles.write(path)
    from_file = Beam.from_openpmd(path, z_origin_m=0.1)
    direct = Beam.from_particle_group(particles, z_origin_m=0.1)
    path.unlink()
    particles.x[0] += 1e-12
    shifted = Beam.from_particle_group(particles, z_origin_m=0.1)
    particles.pz *= 2
    slab = Slab("hopg", 100.0, tilt_deg=30.0, width=None, height=None)
    detector = Detector()
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=8, brem_histories=4),
        seed=3,
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(n_families=2),
            energy_bins=EnergyBins(
                cxr=np.linspace(500.0, 8000.0, 32), brem=np.linspace(500.0, 20000.0, 16)
            ),
        ),
    )
    left, right = (
        pyrite.simulate(beam, slab, detector, numerics=numerics) for beam in (direct, from_file)
    )
    assert left.case["E0_keV"] == pytest.approx(direct.energy_keV)
    assert right.case["gdf_source"]["group"] == "/particles/electron"
    assert np.any(left.cxr.incoherent.density > 0)
    np.testing.assert_allclose(
        left.cxr.incoherent.density, right.cxr.incoherent.density, rtol=1e-10
    )
    np.testing.assert_allclose(left.brem.density, right.brem.density, rtol=1e-10)
    tr = simulate_trajectories(direct, slab, detector=detector, numerics=numerics)
    saved = save_trajectories(tr, tmp_path / "transport.h5")
    loaded = load_trajectories(saved, direct, slab, detector=detector, numerics=numerics)
    assert loaded.fingerprint == tr.fingerprint
    for stream in (False, True):
        with pytest.raises(ScoringRefusedError, match="gdf_source"):
            load_trajectories(
                saved, shifted, slab, detector=detector, numerics=numerics, stream=stream
            )
        replay = pyrite.score_spectra(load_trajectories(saved, stream=stream))
        np.testing.assert_array_equal(replay.cxr.incoherent.density, left.cxr.incoherent.density)
        np.testing.assert_array_equal(replay.brem.density, left.brem.density)
        assert replay.provenance["identity_digest"] == left.provenance["identity_digest"]


def test_snapshot_agrees_with_native_gdf():
    from pathlib import Path

    import easygdf

    from pyrite.montecarlo.gdf import load_gdf_beam

    path = Path(__file__).resolve().parents[3] / "docs/examples/data/synthetic_beam.gdf"
    native = load_gdf_beam(path, normalization="gdf_charge")
    raw = {item["name"]: item["value"] for item in easygdf.load(str(path))["blocks"][0]["children"]}
    columns = {axis: raw[axis] for axis in "xyz"}
    for axis in "xyz":
        columns["p" + axis] = REST_EV * raw["G"] * raw["B" + axis]
    particles = beamphysics.ParticleGroup(
        data={
            **columns,
            "species": "electron",
            "status": 1,
            "weight": -raw["q"] * raw["nmacro"],
            "t": 1e-9,
        }
    )
    beam = Beam.from_particle_group(particles, z_origin_m=0.1)
    converted = beam.to_spec().imported_beam()
    assert beam.bunch_charge_pc == pytest.approx(1.0)
    assert converted.arrival_time_s is None
    # Two equivalent routes through beta and gamma differ by roundoff.
    args = (64, 1, 0.1, np.deg2rad(30), 0.2)
    for expected, actual in zip(native.sample(*args), converted.sample(*args), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_snapshot_signed_flight_and_low_energy():
    p = group()
    p.t = 0.0
    p.z = [-48e-6, 48e-6, 0.0]
    p.x = 0.0
    p.px = [0.45 * REST_EV, 0.0, 0.0]
    p.pz = [0.60 * REST_EV, 0.75 * REST_EV, 0.0]
    source = Beam.from_particle_group(p, z_origin_m=0.0).to_spec().imported_beam()
    position, _, _, ct = source.sample(64, 2200, 0.0)
    # First row has beta=(0.36,0,0.48), second beta_z=0.6.
    first = position[:, 0] > 0
    assert first.any() and not first.all()
    np.testing.assert_allclose(position[:, 0], np.where(first, 36e4, 0.0), rtol=1e-14)
    np.testing.assert_allclose(ct, np.where(first, 1e6, -8e5), rtol=1e-14)
    p.px = 0.0
    p.pz = 1e-3
    cold = Beam.from_particle_group(p, z_origin_m=0.0)
    assert cold.energy_keV == pytest.approx(1e-6 / (2 * REST_EV) / 1000, rel=1e-14, abs=0)


def test_live_selection_is_immutable_and_content_addressed(tmp_path):
    import pickle

    from pyrite.campaign.config import default_settings, material_sweep
    from pyrite.campaign.profiles import case_content_key, dataset_identity
    from pyrite.campaign.sweep import build_cases
    from pyrite.results.store import beam_current_na

    def keys(beam):
        sweep = replace(
            material_sweep("hopg", thickness_ang=[10.0], tilt_deg=[10.0], tilt_azim_deg=[0.0]),
            beam=beam.to_spec(),
        )
        case = build_cases(sweep)[0]
        identity = dataset_identity("hopg", default_settings(), sweep)
        assert identity["resolved_parameters"]["sweep"]["openpmd_source"] == dict(beam.openpmd)
        return case_content_key(case), identity["parameter_sha256"], beam_current_na(case)

    p = group()
    original = Beam.from_particle_group(p, z_origin_m=0.1, rep_rate_hz=2e6)
    before = keys(original)
    assert before[2] == pytest.approx(8000.0)
    configured = Beam.from_particle_group(
        p, z_origin_m=0.1, rep_rate_hz=2e6, normalization="pyrite_current", bunch_charge_pc=2.5
    )
    assert keys(configured)[2] == pytest.approx(5000.0)
    for src in (configured, replace(original, rep_rate_hz=1e6)):
        for left, right in zip(
            original.to_spec().imported_beam().sample(16, 7, 0.1),
            src.to_spec().imported_beam().sample(16, 7, 0.1),
            strict=True,
        ):
            np.testing.assert_array_equal(left, right)
    faster = keys(replace(original, rep_rate_hz=4e6))
    assert faster[0] == before[0] and faster[1] != before[1]
    path = tmp_path / "snapshot.h5"
    p.write(path)
    old_file = Beam.from_openpmd(path, z_origin_m=0.1)
    p.x[0] += 1e-6
    path.unlink()
    p.write(path)
    changed_file = Beam.from_openpmd(path, z_origin_m=0.1, group="/particles")
    assert old_file.openpmd["sha256"] != changed_file.openpmd["sha256"]
    assert keys(original) == before
    restored = pickle.loads(pickle.dumps(original))
    assert keys(restored) == before
    assert not restored.to_spec().imported_beam().position_m.flags.writeable
    after = keys(Beam.from_particle_group(p, z_origin_m=0.1, rep_rate_hz=2e6))
    assert after[0] != before[0] and after[1] != before[1]


@pytest.mark.parametrize(
    ("field", "bad", "message"),
    [
        ("species", "positron", "electron"),
        ("status", [0, 3, -1], "live"),
        ("status", [1, 1.5, 1], "integer"),
        ("weight", [0, 1, 2], "positive"),
        ("weight", [-1, 1, 2], "positive"),
        ("t", [np.nan, 0, 0], "finite"),
        ("px", [np.inf, 0, 0], "finite"),
        ("x", [1, 2], "matching"),
        ("pz", [0, 0, 1], "energy"),
        ("z", [0.0, 0.1, 0.1], "common time"),
    ],
)
def test_invalid_particle_group(field, bad, message):
    p = group()
    p.data[field] = bad
    with pytest.raises(ValueError, match=message):
        Beam.from_particle_group(p, z_origin_m=0.1)


def test_source_controls_and_guards():
    from pyrite.campaign.config import material_sweep
    from pyrite.campaign.realization import prepare_executor_case, prepare_executor_cases
    from pyrite.campaign.sweep import build_cases
    from pyrite.materials import MaterialConfigError

    p = group()
    with pytest.raises(TypeError, match="ParticleGroup"):
        Beam.from_particle_group(p.data, z_origin_m=0.1)
    for kwargs, error in (
        (dict(z_origin_m=np.inf), "z_origin_m"),
        (dict(z_origin_m=0.0, rep_rate_hz=0.0), "rep_rate_hz"),
        (dict(z_origin_m=0.0, normalization="unknown"), "normalization"),
        (dict(z_origin_m=0.0, bunch_charge_pc=5.0), "bunch_charge_pc"),
    ):
        with pytest.raises(ValueError, match=error):
            Beam.from_particle_group(p, **kwargs)
    b = Beam.from_particle_group(p, z_origin_m=0.1)
    for changes, error in (
        (dict(energy_spread_frac=0.1), "phase space"),
        (dict(energy_keV=10.0), "energy_keV"),
        (dict(bunch_charge_pc=5.0), "bunch_charge_pc"),
    ):
        with pytest.raises(ValueError, match=error):
            replace(b, **changes)
    sweep = replace(material_sweep("hopg"), beam=b.to_spec())
    with pytest.raises(ValueError, match="incoherent"):
        build_cases(sweep, coherent_emission=True)
    case = build_cases(sweep)[0]
    with pytest.raises(ValueError, match="local"):
        prepare_executor_case(object(), case)
    with pytest.raises(ValueError, match="local"):
        prepare_executor_cases(object(), [case])
    p.pz[1] *= -1
    incoming = Beam.from_particle_group(p, z_origin_m=0.1).to_spec().imported_beam()
    with pytest.raises(MaterialConfigError, match="point into"):
        incoming.sample(1, 12, 0.1)


def test_source_scalars_and_snapshot_identity_are_owned():
    rate = np.array(2e6)
    b = Beam.from_particle_group(group(), z_origin_m=0.1, rep_rate_hz=rate)
    rate[...] = 1
    assert b.rep_rate_hz == 2e6
    # NumPy compares a zero-dimensional string array like a scalar, but its
    # contents could later change which charge policy the snapshot enforces.
    with pytest.raises(ValueError, match="normalization"):
        Beam.from_particle_group(group(), z_origin_m=0.1, normalization=np.array("source_charge"))
    with pytest.raises(TypeError, match="z_origin_m"):
        Beam.from_particle_group(group(), z_origin_m=True)
    with pytest.raises(TypeError, match="rep_rate_hz"):
        replace(b, rep_rate_hz=True)
    with pytest.raises(TypeError, match="bunch_charge_pc"):
        replace(b, bunch_charge_pc=[4.0])
    with pytest.raises(TypeError):
        b.openpmd["charge_c"] = 0.0
    with pytest.raises(AttributeError, match="immutable"):
        b.openpmd._buffers = ()
    with pytest.raises(AttributeError, match="immutable"):
        del b.openpmd._metadata


def test_source_spec_retains_scalar_constraints():
    beam = Beam.from_particle_group(group(), z_origin_m=0.1, normalization="pyrite_current")
    for field, value in (("rep_rate_hz", np.nan), ("bunch_charge_pc", np.inf)):
        with pytest.raises(ValueError, match=field):
            replace(beam.to_spec(), **{field: value}).imported_beam()
    with pytest.raises(ValueError, match="GDF settings"):
        replace(beam.to_spec(), gdf_path="other.gdf").imported_beam()
    with pytest.raises(ValueError, match="phase-space"):
        replace(beam.to_spec(), long_offsets_fs=(1.0, 2.0)).imported_beam()


def test_openpmd_fixed_counts_and_flat_entrance():
    from pyrite._precision import DEFAULT_PRECISION
    from pyrite.campaign.config import default_settings, material_sweep
    from pyrite.campaign.profiles import profile_precision_source
    from pyrite.campaign.sweep import build_cases
    from pyrite.geometry import BlazedGrooves, Footprint, Slab

    beam = Beam.from_particle_group(group(), z_origin_m=0.1)
    sweep = replace(material_sweep("hopg"), beam=beam.to_spec())
    precision, reason = profile_precision_source(default_settings(), "standard", sweep=sweep)
    assert precision is None and "openPMD" in reason
    with pytest.raises(ValueError, match=r"openPMD.*fixed"):
        DEFAULT_PRECISION.validate_case(build_cases(sweep)[0])
    target = Slab(
        "hopg",
        tilt_deg=30,
        tilt_azim_deg=180,
        footprint=Footprint(5, 5),
        entrance_face=BlazedGrooves(2e4),
    )
    with pytest.raises(ValueError, match="flat entrance"):
        build_cases(replace(sweep, target=target))
