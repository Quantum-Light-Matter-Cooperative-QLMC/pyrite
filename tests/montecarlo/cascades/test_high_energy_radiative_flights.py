"""Bank selection in complete histories through the ordinary transport cores."""

import math
from dataclasses import replace

import numpy as np
import pytest

from pyrite._seltzer_berger_table import SeltzerBergerTable
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport.api import _simulate_trajectories
from pyrite.montecarlo.transport.events import EVENT_HARD_RADIATIVE, EVENT_SUBSTEP
from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
from pyrite.montecarlo.transport.radiative_moments import MomentPolicy
from pyrite.validation.high_energy_radiative import prepare_electron_layer
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.helpers.runner import interpreted_cpu

try:  # pragma: no cover - depends on the machine
    import cupy

    _HAS_CUDA = cupy.cuda.runtime.getDeviceCount() > 0
except Exception:
    _HAS_CUDA = False

COMPOSITION = [("Si", 0.04)]
CUTOFF_EV = 1e4
SEED = 42


@pytest.fixture(scope="module")
def banks():
    # Fixed spectra with different shapes so using the wrong bank changes both
    # the hard optical depth and the energy quantile for a given stream draw.
    raw = synthetic_bremslib_arrays(np.array([1.0, 10.0, 100.0]))
    anchor = prepare_bremslib_table(raw, atomic_number=14)
    anchor = replace(anchor, scaled_sdcs_mb=np.full_like(anchor.scaled_sdcs_mb, 20_000.0))
    values = np.broadcast_to(
        np.array([120.0, 12_000.0, 36_000.0])[None, :, None], (14, 3, 2)
    ).copy()
    source = SeltzerBergerTable(np.array([100.0, 1000.0]), np.array([0.0, 0.25, 1.0]), values)
    tables = {"Si": anchor}
    radiation_length = 1e9
    layer = prepare_electron_layer(
        COMPOSITION, tables, source, 90e6, [1e8, 1.05e8, 1e9], radiation_length
    )
    return tables, layer, source, radiation_length


def _run(banks, core, energy_keV, **overrides):
    tables, layer, _, _ = banks
    options = dict(
        E0_keV=energy_keV,
        Ne=1,
        thickness_ang=5e6,
        composition=COMPOSITION,
        E_cut_keV=90_000.0,
        seed=SEED,
        elastic_model="sr",
        transport_core=core,
        transport_precision="fp64",
        radiative_model="bremslib-soft-hard",
        radiative_cutoff_eV=CUTOFF_EV,
        radiative_moments="exact",
        bremslib_tables=tables,
        _electron_radiative_layers=(layer,),
    )
    return _simulate_trajectories(**(options | overrides))


@pytest.mark.parametrize(
    "core",
    [
        "lockstep",
        "per-electron",
        pytest.param(
            "cuda", marks=[pytest.mark.hardware, pytest.mark.skipif(not _HAS_CUDA, reason="no GPU")]
        ),
    ],
)
@pytest.mark.parametrize("energy_keV", [100_000.0, 100_000.01, 105_000.0])
@pytest.mark.parametrize("mode", ["exact", "table"])
def test_flight_selects_bank_and_keeps_the_radiative_clock(banks, core, energy_keV, mode):
    from pyrite.montecarlo.transport._jit_radiative import radiative_stream_keys
    from pyrite.montecarlo.transport.kinematics import _stream_uniform_scalar

    policy = MomentPolicy(held_out_count=101) if mode == "table" else None
    tables, layer, source, radiation_length = banks
    if mode == "table" and core != "cuda" and interpreted_cpu():
        # Electrons only lose energy. Prepare moments up to the largest launch
        # energy, keeping the original source knots and both 100 MeV limits.
        layer = replace(layer, maximum_eV=105e6)
        banks = tables, layer, source, radiation_length
    result = _run(banks, core, energy_keV, radiative_moments=mode, _radiative_moment_policy=policy)
    start, end = result["E_start_keV"], result["E_end_keV"]
    kinds = result["event_kind"]
    hard = np.flatnonzero(result["hard_radiative_k_eV"] > 0)
    event = hard[0]
    assert kinds[event] == EVENT_HARD_RADIATIVE
    assert (end[event] > 1e5) == (energy_keV == 105_000.0)
    if energy_keV == 100_000.01:
        switch = np.flatnonzero((start > 1e5) & (end == 1e5))
        assert len(switch) == 1 and switch[0] < event
        row = switch[0]
        assert kinds[row] == EVENT_SUBSTEP
        assert result["flight_id"][row] == result["flight_id"][row + 1]
        assert start[row + 1] == 1e5

    def partition(energy):
        return build_radiative_partition(
            tables["Si"],
            float(energy * 1e3),
            CUTOFF_EV,
            plasma_energy_eV=layer.lower[-1][0],
            seltzer_berger=source,
            radiation_length_ang=radiation_length if energy > 1e5 else None,
        )

    first_flight = result["flight_id"][: event + 1] == result["flight_id"][event]
    spent = sum(
        length * COMPOSITION[0][1] * 1e16 * partition(energy).hard_rate_cs_cm2
        for length, energy in zip(
            result["L_ang"][: event + 1][first_flight],
            start[: event + 1][first_flight],
            strict=True,
        )
    )
    key = radiative_stream_keys(SEED, 1)[0]
    assert spent == pytest.approx(-math.log(_stream_uniform_scalar(key, np.uint64(0))), rel=0.005)
    expected = partition(end[event]).sample_photon_energy(_stream_uniform_scalar(key, np.uint64(2)))
    assert result["hard_radiative_k_eV"][event] == pytest.approx(expected, rel=0.005)
    assert result["hard_radiative_Z"][event] == 14
    assert np.isfinite(result["hard_radiative_direction"][event]).all()


def test_candidate_coverage_and_species_are_checked(banks):
    with pytest.raises(ValueError, match="composition and energies"):
        _run(banks, "lockstep", 1e6 + 1)
    with pytest.raises(ValueError, match="primary electron"):
        _run(banks, "lockstep", 105_000, positron_transport=True)
