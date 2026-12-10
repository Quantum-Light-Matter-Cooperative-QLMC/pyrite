"""``pyrite.simulate`` scores CUDA rows in place (#1704).

A CUDA-core fixed-count scalar-detector ``simulate`` keeps transport rows on
the device through scoring, as ``run_cases`` does. The ``Result`` must equal
the host-row path bit for bit. Needs a CUDA device; runs through ``pyrite remote``.

Validation: gpu-transport-core
"""

from dataclasses import replace

import numpy as np
import pytest

import pyrite as pr
from pyrite import api
from pyrite.config import FixedSampling, KernelTuning, RadiationNumerics
from pyrite.detectors import EnergyBins
from pyrite.montecarlo.runner import case_driver, electron_blocks

try:  # pragma: no cover - depends on the machine, not the branch
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device"),
]


def _inputs():
    beam = pr.Beam(energy_keV=30.0, transverse=pr.beams.Spot(), longitudinal=pr.beams.PointBunch())
    target = pr.geometry.Slab(
        "hopg", thickness_ang=10_000.0, tilt_deg=30.0, footprint=pr.geometry.Footprint(5.0, 5.0)
    )
    numerics = replace(
        pr.Numerics(
            sampling=FixedSampling(cxr_histories=2048, brem_histories=512),
            seed=11,
            radiation=RadiationNumerics(
                energy_bins=EnergyBins(
                    cxr=np.linspace(1_000.0, 3_000.0, 41), brem=np.linspace(1_000.0, 30_000.0, 59)
                )
            ),
        ),
        execution=KernelTuning(transport_core="cuda"),
    )
    return beam, target, pr.Detector(), numerics


def _run(monkeypatch, resident):
    """One ``simulate``; record the row type the spectrum phase receives."""
    seen = []
    spectrum = case_driver._spectrum_with_recovery

    def recording(case, transport, *args, **kwargs):
        seen.append(type(transport["segs"]["r_mid"]))
        return spectrum(case, transport, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(case_driver, "_spectrum_with_recovery", recording)
        if not resident:
            patch.setattr(api, "_resident_rows", lambda case, core: {})
        beam, target, detector, numerics = _inputs()
        result = pr.simulate(beam, target, detector, numerics=numerics)
    return result, seen


def test_simulate_resident_rows_equal_host_rows(monkeypatch):
    # Equal electron blocking: resident rows occupy headroom, and a different
    # incoherent block count regroups the float32 block sum (#192, #905).
    pinned = 64 * 1024 * 2**20
    monkeypatch.setattr(case_driver, "device_headroom_bytes", lambda: pinned)
    monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: pinned)

    resident, resident_rows = _run(monkeypatch, resident=True)
    host, host_rows = _run(monkeypatch, resident=False)

    assert resident_rows == [cupy.ndarray]
    assert host_rows == [np.ndarray]
    assert resident.provenance["identity_digest"] == host.provenance["identity_digest"]
    for family in ("brem", "characteristic"):
        reference, candidate = getattr(host, family), getattr(resident, family)
        assert (reference is None) == (candidate is None), family
        if reference is not None:
            np.testing.assert_array_equal(candidate.density, reference.density, err_msg=family)
    reference, candidate = host.cxr.incoherent, resident.cxr.incoherent
    np.testing.assert_array_equal(candidate.photon_energy_eV, reference.photon_energy_eV)
    np.testing.assert_array_equal(candidate.density, reference.density)
    assert np.count_nonzero(reference.density) > 0
