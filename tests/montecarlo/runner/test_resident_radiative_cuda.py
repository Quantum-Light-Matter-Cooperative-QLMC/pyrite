"""Resident CUDA segments for a coupled-radiative MeV scene (#905).

``scene_trajectories`` (formerly ``pyrite.phases.simulate_transport``) keeps a ``bremslib-soft-hard`` scene's segment rows on
the device; hard-photon completion downloads only the photon rows. The rows
and the scored ``Result`` must equal the host-segment path bit for bit. These
tests need a CUDA device and run through ``pyrite remote``.

Validation: gpu-transport-core
"""

from dataclasses import replace

import numpy as np
import pytest

from pyrite import Scene, score_spectra
from pyrite.beams import Beam, PointBunch, PointSpot
from pyrite.campaign.trajectories import scene_trajectories as simulate_transport
from pyrite.config import (
    CxrReflections,
    FixedSampling,
    KernelTuning,
    Numerics,
    RadiationNumerics,
    TransportKernelTuning,
)
from pyrite.detectors import Detector, EnergyBins
from pyrite.geometry import Footprint, Slab
from pyrite.montecarlo import runner
from pyrite.units import ureg

try:  # pragma: no cover - depends on the machine, not the branch
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

pytestmark = [
    pytest.mark.hardware,
    pytest.mark.skipif(not _HAS_CUDA, reason="no CUDA device"),
]


def _scene(electrons=1024):
    """The #905 benchmark scene (W 1 MeV / 10 um) at a test electron count."""
    numerics = replace(
        Numerics(
            sampling=FixedSampling(cxr_histories=electrons, brem_histories=electrons // 4),
            seed=7,
            radiation=RadiationNumerics(
                energy_bins=EnergyBins().with_cxr_energies(np.linspace(750, 1_000, 51) * ureg.eV),
                cxr_reflections=CxrReflections(n_families=1),
            ),
        ),
        execution=KernelTuning(
            transport_core="cuda", transport=TransportKernelTuning(kernel_threads=32)
        ),
    )
    return Scene(
        Beam(kinetic_energy=1 * ureg.MeV, transverse=PointSpot(), longitudinal=PointBunch()),
        Slab(
            "tungsten",
            thickness=10 * ureg.um,
            tilt=45 * ureg.degree,
            footprint=Footprint(5 * ureg.mm, 5 * ureg.mm),
        ),
        Detector(observation_angle=90 * ureg.degree),
        numerics=numerics,
    )


def _host(value):
    return cupy.asnumpy(value) if isinstance(value, cupy.ndarray) else value


def _assert_identical(reference, candidate, path=""):
    assert reference.keys() == candidate.keys(), path
    for key, expected in reference.items():
        name = f"{path}.{key}"
        expected, actual = _host(expected), _host(candidate[key])
        if isinstance(expected, np.ndarray):
            assert actual.dtype == expected.dtype, name
            assert actual.shape == expected.shape, name
            assert np.array_equal(
                np.ascontiguousarray(expected).view(np.uint8),
                np.ascontiguousarray(actual).view(np.uint8),
            ), name
        elif isinstance(expected, dict):
            _assert_identical(expected, actual, name)
        elif isinstance(expected, (list, tuple)):
            assert len(actual) == len(expected), name
            _assert_identical(dict(enumerate(expected)), dict(enumerate(actual)), name)
        else:
            assert actual == expected, name


@pytest.fixture(scope="module")
def transports():
    scene = _scene()
    resident = simulate_transport(scene)
    original = runner._transport_case

    def host_transport(case, **kwargs):
        return original(case, **{**kwargs, "keep_segments_on_device": False})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "_transport_case", host_transport)
        host = simulate_transport(scene)
    return resident, host


def test_radiative_segments_stay_resident(transports):
    resident, host = transports
    segs = resident._transport["segs"]
    assert segs["radiative"]["model"] == "bremslib-soft-hard"
    for key in ("r_mid", "E_end_keV", "hard_radiative_k_eV", "hard_radiative_Z"):
        assert isinstance(segs[key], cupy.ndarray), key
    # Mixed residency: completed photon kinematics stay on the host.
    for key in ("hard_radiative_direction", "hard_radiative_target_momentum_eV_c"):
        assert isinstance(segs[key], np.ndarray), key
    assert isinstance(host._transport["segs"]["r_mid"], np.ndarray)
    assert np.count_nonzero(cupy.asnumpy(segs["hard_radiative_k_eV"]) > 0.0) > 0


def test_resident_rows_equal_host_rows(transports):
    resident, host = transports
    _assert_identical(host._transport["segs"], resident._transport["segs"], "segs")


@pytest.mark.parametrize("headroom_mib", [64 * 1024, 384])
def test_resident_result_equals_host_result(transports, monkeypatch, headroom_mib):
    """Equal at equal electron blocking, single- and multi-block.

    The incoherent sum's electron-block count follows device headroom
    (#192), and resident rows occupy headroom; a different block count
    regroups the float32 block sum. Pin the headroom so both paths block
    alike: residency itself must change nothing.
    """
    from pyrite.montecarlo.runner import case_driver, electron_blocks

    counts = []
    count = case_driver.electron_block_count
    monkeypatch.setattr(
        case_driver, "electron_block_count", lambda *a: counts.append(count(*a)) or counts[-1]
    )
    pinned = headroom_mib * 2**20
    monkeypatch.setattr(case_driver, "device_headroom_bytes", lambda: pinned)
    monkeypatch.setattr(electron_blocks, "device_headroom_bytes", lambda: pinned)
    resident, host = transports
    expected, actual = score_spectra(host), score_spectra(resident)
    assert counts and len(set(counts)) == 1, counts
    assert (counts[0] > 1) == (headroom_mib < 1024), counts
    assert actual.provenance["identity_digest"] == expected.provenance["identity_digest"]
    for family in ("brem", "characteristic"):
        reference, candidate = getattr(expected, family), getattr(actual, family)
        assert (reference is None) == (candidate is None), family
        if reference is not None:
            np.testing.assert_array_equal(candidate.density, reference.density, err_msg=family)
    reference, candidate = expected.cxr.incoherent, actual.cxr.incoherent
    np.testing.assert_array_equal(candidate.photon_energy_eV, reference.photon_energy_eV)
    np.testing.assert_array_equal(candidate.density, reference.density)


@pytest.mark.slow
def test_retained_device_cut_equals_retransport(monkeypatch):
    """Recover a realized prefix after a continuum freeze, including bunch times."""
    from pyrite._precision import Precision
    from pyrite.montecarlo.runner import block_transport
    from pyrite.montecarlo.runner.adaptive import without_wall_clock
    from tests.montecarlo.runner.test_adaptive_stopping import _RULE_ONLY, _case

    # Only transport 120 histories. The default reserve for subsequent
    # spectrum staging can by itself request streaming on a 2 GiB card.
    monkeypatch.setenv("PYRITE_STREAMED_ADAPTIVE", "off")
    policy = Precision(
        target_rse=1.0,
        min_histories=80,
        max_histories=120,
        observables=("cxr", "brem"),
        brem_target_rse=1.0,
        brem_min_histories=40,
        brem_max_histories=120,
        **_RULE_ONLY,
    )
    case = dict(
        _case(energy_spread_frac=0.001, bunch_length_fs=5.0),
        seed=8,
        E_cut_lines_keV=29.0,
        E_cut_brem_keV=1.0,
        Ne=120,
        Ne_brem=120,
        adaptive_precision=policy.to_dict(),
    )
    recovered = []
    original = block_transport._retained_device_prefix

    def prefix(*args):
        block = original(*args)
        if block is not None:
            assert isinstance(block["electron_id"], cupy.ndarray)
            recovered.append(block["Ne"])
        return block

    def run():
        out = runner._transport_case(case, transport_core="cuda", keep_segments_on_device=True)
        assert not out.get("_recovery_events")
        return out["segs"], without_wall_clock(out["adaptive_sampling"])

    monkeypatch.setattr(block_transport, "_retained_device_prefix", prefix)
    trimmed, actual = run()
    assert recovered and recovered[-1] == 40
    monkeypatch.setattr(block_transport, "_retained_device_prefix", lambda *a: None)
    replayed, reference = run()
    _assert_identical(replayed, trimmed)
    _assert_identical(reference, actual)
