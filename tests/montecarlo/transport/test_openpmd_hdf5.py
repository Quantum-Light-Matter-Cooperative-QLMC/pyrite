"""Exercise the actual BeamPhysics writer, including constant record components."""

import h5py
import numpy as np
import pytest

from pyrite.montecarlo._openpmd_hdf5 import read_openpmd

beamphysics = pytest.importorskip("beamphysics")


@pytest.fixture
def particles():
    return beamphysics.ParticleGroup(
        data={
            "species": "electron",
            "x": [1e-6, -2e-6],
            "y": 0.0,
            "z": 0.1,
            "px": 2.0,
            "py": 0.0,
            "pz": [130e3, 140e3],
            "t": [1e-18, 3e-18],
            "status": [1, 3],
            "weight": [1e-12, 2e-12],
        }
    )


def test_read_preserves_relative_times_and_raw_status(tmp_path, particles):
    path = tmp_path / "beam.h5"
    # Adding this common epoch to each time would erase their attosecond spread.
    particles.write(path, t_offset=1.0)
    data, group = read_openpmd(path, None)
    assert group == "/particles/electron"
    assert data.keys() == particles.data.keys()
    assert data["species"] == "electron"
    for key in data.keys() - {"species"}:
        np.testing.assert_allclose(data[key], particles.data[key], rtol=1e-14, atol=0)


def test_read_resolves_units_and_offsets(tmp_path, particles):
    path = tmp_path / "offsets.h5"
    particles.write(path, t_offset=[0.0, 5e-18])
    with h5py.File(path, "r+") as file:
        group = file["particles/electron"]
        # A position in microns, relative to a 2 mm lab offset.
        group["position/x"][:] = [1.0, -2.0]
        group["position/x"].attrs["unitSI"] = 1e-6
        group.copy("position/y", "positionOffset/x")
        group["positionOffset/x"].attrs.update(value=2.0, unitSI=1e-3)
        # Relative longitudinal momenta in eV/c and a 150 keV/c offset.
        group["momentum/z"][:] = [-20e3, -10e3]
        group.copy("momentum/y", "momentumOffset/z")
        offset = group["momentumOffset/z"]
        offset.attrs["value"] = 150.0
        offset.attrs["unitSI"] *= 1e3
    data, _ = read_openpmd(path, "/particles")
    np.testing.assert_allclose(data["x"], [0.002001, 0.001998], rtol=1e-14)
    np.testing.assert_allclose(data["pz"], particles.pz, rtol=1e-14)
    np.testing.assert_allclose(np.diff(data["t"]), [7e-18], rtol=1e-14)


def test_named_groups_require_selection(tmp_path, particles):
    path = tmp_path / "series.h5"
    with h5py.File(path, "w") as file:
        particles.write(file, name="one")
        particles.pz *= 2
        particles.write(file["particles"], name="two")
    with pytest.raises(ValueError, match="group"):
        read_openpmd(path, None)
    data, name = read_openpmd(path, "/particles/two/electron")
    assert name == "/particles/two/electron"
    np.testing.assert_allclose(data["pz"], particles.pz, rtol=1e-14)
    with pytest.raises(ValueError, match="missing"):
        read_openpmd(path, "/missing")


@pytest.mark.parametrize("field", ["weight", "particleStatus", "time"])
def test_missing_fields_are_not_synthesized(tmp_path, particles, field):
    path = tmp_path / "incomplete.h5"
    particles.write(path)
    with h5py.File(path, "r+") as file:
        del file["particles/electron"][field]
    with pytest.raises(ValueError, match=field):
        read_openpmd(path, None)


@pytest.mark.parametrize("attribute", ["unitSI", "unitDimension", "numParticles"])
def test_corrupt_metadata(tmp_path, particles, attribute):
    path = tmp_path / "invalid.h5"
    particles.write(path)
    with h5py.File(path, "r+") as file:
        group = file["particles/electron"]
        if attribute == "numParticles":
            group.attrs[attribute] = 3
        elif attribute == "unitSI":
            del group["momentum/z"].attrs[attribute]
        else:
            group["momentum/z"].attrs[attribute] = np.zeros(7)
    with pytest.raises(ValueError, match=attribute):
        read_openpmd(path, None)


def test_vector_time_offset_preserves_live_spread(tmp_path, particles):
    path = tmp_path / "clock.h5"
    particles.status = 1
    particles.t = 1.0
    particles.write(path, t_offset=[1e-18, 3e-18])
    data, _ = read_openpmd(path, None)
    np.testing.assert_allclose(np.diff(data["t"]), [2e-18], rtol=1e-14)


def test_missing_dimension_is_ambiguous(tmp_path, particles):
    path = tmp_path / "units.h5"
    particles.write(path)
    with h5py.File(path, "r+") as file:
        del file["particles/electron/weight"].attrs["unitDimension"]
    with pytest.raises(ValueError, match="unitDimension"):
        read_openpmd(path, None)


def test_float32_offset_cannot_turn_a_bunch_into_a_screen(tmp_path, particles):
    from pyrite import Beam

    particles.status = 1
    path = tmp_path / "precise.h5"
    particles.write(path)
    with h5py.File(path, "r+") as file:
        group = file["particles/electron"]
        group.move("position/z", "positionOffset/z")
        z = group.create_dataset("position/z", data=np.array([-1e-10, 1e-10], dtype=np.float32))
        for name in ("unitSI", "unitDimension"):
            z.attrs[name] = group["positionOffset/z"].attrs[name]
    with pytest.raises(ValueError, match="common time"):
        Beam.from_openpmd(path, z_origin_m=0.1)
