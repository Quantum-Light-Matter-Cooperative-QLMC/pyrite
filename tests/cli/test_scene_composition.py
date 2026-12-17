"""Named pixel CLI profiles compose the same scientific case as legacy inputs (#695)."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from pyrite import api
from pyrite.campaign.model import Scene
from pyrite.campaign.single_scene import (
    ProfileSimulation,
    compose_pixel_scene,
    resolve_pixel_scene,
)
from pyrite.cli.commands import _simulation
from pyrite.materials import load_material_catalog
from pyrite.observations import Observation


def _assert_same_case(actual, expected):
    """Case dictionaries compare key by key; grids may be exact arrays (#278)."""
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual[key], value, err_msg=key)
        else:
            assert actual[key] == value, key


@pytest.fixture
def profile_parts():
    catalog = load_material_catalog(profile="pixelated_detector_demo")
    return resolve_pixel_scene(catalog, "hopg", "pixelated_detector_demo")


def test_profile_case_and_identity_survive_independent_composition(profile_parts):
    (
        beam,
        target,
        detector,
        filters,
        _,
        acquisition,
        numerics,
        physics,
        detector_id,
        channeling,
    ) = profile_parts
    assert channeling is None
    legacy = Scene(
        beam,
        target,
        detector,
        filters,
        acquisition=acquisition,
        physics=physics,
        numerics=numerics,
    )
    configured = compose_pixel_scene(profile_parts)
    assert isinstance(configured, ProfileSimulation)
    assert configured.detector_id == detector_id
    assert configured.scene.detector.response is None
    assert set(asdict(configured.scene)) == {"beam", "target", "detector", "filters", "assembly"}
    assert set(asdict(configured.scene)["detector"]) == {"pose", "size_mm", "pixels"}
    assert configured.observation.detector == "detector"
    assert configured.observation.response == detector.response
    assert configured.observation.acquisition == acquisition
    assert configured.observation.sampling == detector.scorer
    assert isinstance(configured.observation, Observation)

    from pyrite.campaign.profiles import case_content_key

    expected = api.build_case(legacy)
    actual = api.build_case(
        configured.scene,
        numerics=configured.numerics,
        physics=configured.physics,
        observation=configured.observation,
    )
    _assert_same_case(actual.to_dict(), expected.to_dict())
    assert case_content_key(actual) == case_content_key(expected)


def test_profile_observation_label_is_not_scientific_identity(profile_parts):
    original = compose_pixel_scene(profile_parts)
    changed = replace(
        original,
        observation=replace(original.observation, name="other-observation"),
    )
    _assert_same_case(
        api.build_case(
            original.scene,
            numerics=original.numerics,
            physics=original.physics,
            observation=original.observation,
        ).to_dict(),
        api.build_case(
            changed.scene,
            numerics=changed.numerics,
            physics=changed.physics,
            observation=changed.observation,
        ).to_dict(),
    )


def test_legacy_resolver_tuple_dispatches_independent_configuration(profile_parts, monkeypatch):
    class StopDispatch(Exception):
        pass

    received = []

    def fake_simulate(*args, **kwargs):
        received.append((args, kwargs))
        raise StopDispatch

    monkeypatch.setattr(_simulation._catalog_io, "catalog_text", lambda: ("", {}))
    monkeypatch.setattr(api, "simulate", fake_simulate)
    with pytest.raises(StopDispatch):
        _simulation.execute_simulation(
            "hopg",
            "pixelated_detector_demo",
            None,
            "table",
            None,
            resolver=lambda *_: profile_parts,
        )
    [(args, kwargs)] = received
    assert len(args) == 1 and isinstance(args[0], Scene)
    assert kwargs["physics"] == profile_parts[7]
    assert kwargs["numerics"] == profile_parts[6]
    assert kwargs["observation"].detector == "detector"
    assert kwargs["observation"].sampling == profile_parts[4]


def test_pixel_composition_normalizes_unit_values_before_case_lowering(profile_parts):
    from pyrite.units import ureg

    parts = list(profile_parts)
    parts[0] = replace(parts[0], energy_keV=parts[0].energy_keV * ureg.keV)
    composed = compose_pixel_scene(tuple(parts))
    original = compose_pixel_scene(profile_parts)
    assert composed.scene.beam.energy_keV == original.scene.beam.energy_keV
    _assert_same_case(
        api.build_case(
            composed.scene,
            numerics=composed.numerics,
            physics=composed.physics,
            observation=composed.observation,
        ).to_dict(),
        api.build_case(
            original.scene,
            numerics=original.numerics,
            physics=original.physics,
            observation=original.observation,
        ).to_dict(),
    )


def test_result_formatting_uses_independent_configuration():
    from types import SimpleNamespace

    import numpy as np

    from pyrite.config import Physics
    from pyrite.observations import Acquisition

    acquisition = Acquisition(exposure_s=2.0, measured_edges_eV=(100.0, 200.0))
    result = SimpleNamespace(
        cxr=SimpleNamespace(
            coherent=SimpleNamespace(density=np.array([3.0, 4.0])),
            incoherent=SimpleNamespace(density=np.array([1.0, 2.0])),
        ),
        provenance={
            # A physical scene has no run or acquisition attributes.
            "scene": object(),
            "physics": Physics(emission="coherent"),
            "acquisition": acquisition,
        },
        acquisition_image=lambda: np.array([[5.0, 6.0]]),
    )
    np.testing.assert_array_equal(_simulation._selected_cxr_density(result), [3.0, 4.0])
    assert _simulation._acquisition_summary(result) == {
        "mode": acquisition.mode,
        "exposure_s": 2.0,
        "measured_edges_eV": [100.0, 200.0],
        "total_counts": 11.0,
    }
    result.provenance["acquisition"] = None
    assert _simulation._acquisition_summary(result) is None


def test_pixel_profile_without_declared_brem_resolves_the_automatic_continuum_grid(profile_parts):
    """An undeclared profile band resolves the refined grid to just past E0 (#278)."""
    from pyrite._continuum_grid import automatic_continuum_grid
    from pyrite.materials import load_material_catalog

    beam, target, detector, filters, _, acquisition, numerics, physics, _, _ = profile_parts
    scan = load_material_catalog(profile="pixelated_detector_demo").material("hopg").scan
    assert not scan.E_grid_brem_declared
    energy_keV = float(scan.energy_keV[0])
    case = api.build_case(
        Scene(
            beam,
            target,
            detector,
            filters,
            acquisition=acquisition,
            physics=physics,
            numerics=numerics,
        )
    ).to_dict()
    np.testing.assert_array_equal(
        case["E_grid_brem"], automatic_continuum_grid("hopg", energy_keV * 1e3)
    )


def test_declared_uniform_brem_band_still_stops_one_step_past_beam_energy():
    """A declared uniform band keeps its #256 per-case stop through exact bins (#815)."""
    from pyrite.campaign.single_scene import _band_at_energy

    step = 25.0
    declared = (100.0, 40000.0, step)
    energy_keV = 30.0
    band = _band_at_energy(np.arange(declared[0], declared[1] + step, step), energy_keV)
    np.testing.assert_array_equal(band, np.arange(declared[0], energy_keV * 1e3 + step, step))
    # An already-exact (non-uniform) grid passes through unchanged.
    sparse = np.array([100.0, 125.0, 200.0])
    assert _band_at_energy(sparse, energy_keV) is sparse
