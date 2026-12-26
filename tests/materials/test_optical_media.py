"""Per-medium Cherenkov optical bindings: input contract only, no production physics."""

import json
from dataclasses import replace

import numpy as np
import pytest

from pyrite.detectors.optical_energy import CalibratedPulseEnergyDetector
from pyrite.materials import CATALOG
from pyrite.materials._composition_density import _density
from pyrite.materials.optical import OpticalResponse
from pyrite.materials.optical_media import CherenkovMedium, fused_silica_cherenkov_medium

BAND = (1.5, 3.5)


def _index_only(n=1.5, k=0.0):
    energy = np.array([1.0, 2.0, 4.0])
    eps = np.full(3, (n + 1j * k) ** 2)
    return OpticalResponse(
        medium="test glass",
        segments=((energy, eps),),
        source="https://example.invalid/test-glass",
        source_sha256="0" * 64,
        license="test-only",
        sample_state="synthetic index-only test record",
        dataset_id="test/glass",
        reference="synthetic",
        source_units="eV; n dimensionless",
    )


def _binding(response, **kwargs):
    base = dict(
        response=response,
        transport_medium="sio2",
        density_g_cm3=2.20,
        density_source="test",
        band_eV=(1.5, 3.5),
        absorption_basis="assumed-lossless",
    )
    return CherenkovMedium(**{**base, **kwargs})


def _detector(lo, hi):
    return CalibratedPulseEnergyDetector(
        energy_eV=np.array([lo, hi]),
        efficiency=np.array([0.5, 0.5]),
        pulse_gain_v_per_j=1.0,
        calibration_id="test-cal",
    )


def test_fused_silica_binds_amorphous_sio2_with_explicit_band():
    medium = fused_silica_cherenkov_medium(BAND)
    assert medium.transport_medium == "sio2"
    assert medium.absorption_basis == "tabulated-extinction"
    # Stoichiometric SiO2 at the nominal fused-silica density, independently.
    composition = dict(medium.transport_composition)
    assert composition["O"] == pytest.approx(2 * composition["Si"])
    si_per_ang3 = 2.20 * 6.02214076e23 * 1e-24 / (28.0855 + 2 * 15.9994)
    assert composition["Si"] == pytest.approx(si_per_ang3, rel=2e-3)
    assert medium.loss_tangent_max < 1e-6
    assert medium.band_eV == BAND


def test_band_is_required_and_must_be_supported_and_weak_loss():
    with pytest.raises(TypeError):
        fused_silica_cherenkov_medium()  # type: ignore[call-arg]
    with pytest.raises(ValueError, match=r"gap|unsupported"):
        fused_silica_cherenkov_medium((1.5, 60.0))
    # Franta's fitted extinction exceeds weak loss above ~8 eV.
    with pytest.raises(ValueError, match="not weak-loss"):
        fused_silica_cherenkov_medium((7.0, 9.0))


def test_band_check_includes_interior_nodes_not_only_endpoints():
    energy = np.array([1.0, 2.0, 2.5, 3.0, 4.0])
    eps = np.array([2.25, 2.25, 2.25 + 0.1j, 2.25, 2.25])
    lossy_node = replace(_index_only(), segments=((energy, eps),))
    with pytest.raises(ValueError, match="not weak-loss"):
        _binding(lossy_node, absorption_basis="tabulated-extinction")


def test_transport_must_be_matching_amorphous_medium():
    response = _index_only()
    with pytest.raises(ValueError, match="crystalline"):
        _binding(response, transport_medium="alpha_quartz")
    with pytest.raises(ValueError, match="unknown transport"):
        _binding(response, transport_medium="unobtainium")
    with pytest.raises(ValueError, match="does not match"):
        _binding(response, transport_medium="water")
    with pytest.raises(ValueError, match="does not match"):
        _binding(response, density_g_cm3=2.65)  # quartz density
    assert _density(CATALOG.media["sio2"].composition) == pytest.approx(2.20, rel=1e-3)


def test_assumed_lossless_only_for_index_only_data():
    assert _binding(_index_only()).absorption_basis == "assumed-lossless"
    with pytest.raises(ValueError, match="index-only"):
        _binding(_index_only(k=1e-6))
    with pytest.raises(ValueError, match="absorption_basis"):
        _binding(_index_only(), absorption_basis="atomic")
    with pytest.raises(ValueError, match="index-only"):
        replace(fused_silica_cherenkov_medium(BAND), absorption_basis="assumed-lossless")


def test_photon_band_and_detector_support_cover_whole_band():
    medium = fused_silica_cherenkov_medium(BAND)
    medium.require_photon_band(1.5, 3.5)
    medium.require_photon_band(2.0, 3.0)
    with pytest.raises(ValueError, match="outside the bound band"):
        medium.require_photon_band(1.4, 3.0)
    medium.require_detector_support(_detector(1.5, 3.5))
    medium.require_detector_support(_detector(1.0, 4.0))
    with pytest.raises(ValueError, match="does not cover"):
        medium.require_detector_support(_detector(1.6, 3.5))
    with pytest.raises(ValueError, match="does not cover"):
        medium.require_detector_support(_detector(1.5, 3.4))


def test_record_round_trip_preserves_identity_and_fails_closed():
    medium = fused_silica_cherenkov_medium(BAND)
    record = json.loads(json.dumps(medium.to_record(), allow_nan=False))
    restored = CherenkovMedium.from_record(record)
    assert restored.digest == medium.digest
    assert restored.response.digest == medium.response.digest
    assert restored.band_eV == medium.band_eV

    assert fused_silica_cherenkov_medium((1.5, 3.0)).digest != medium.digest
    for key, value in (
        ("schema", "pyrite.cherenkov-medium-v0"),
        ("digest", "0" * 64),
        ("density_source", "edited"),
        ("transport_composition", [["Si", 0.022], ["O", 0.044]]),
        ("band_eV", [1.5]),
    ):
        with pytest.raises(ValueError, match="cherenkov medium record"):
            CherenkovMedium.from_record({**record, key: value})
    with pytest.raises(ValueError, match="exactly"):
        CherenkovMedium.from_record({**record, "extra": 1})
