"""Automatic CPU core falls back to per-electron beyond lockstep's fixed rows.

On a CPU backend ``transport_core="auto"`` resolves to lockstep, whose
``Ne * max_steps`` row reservation can be refused, and which has no electron
blocks. Only the unpinned automatic choice falls back; explicit pins refuse.
"""

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo.transport import host_pass
from pyrite.montecarlo.transport.host_memory import (
    LOCKSTEP_RESERVATION_PHASE,
    HostMemoryResourceError,
)

pytestmark = pytest.mark.skipif(BACKEND.name != "cpu", reason="auto resolves to CUDA on a device")


def _case():
    sweep = Sweep(
        material="hopg",
        thickness_ang=1e4,
        beam=BeamSpec(energy_keV=30.0),
        tilt_deg=30.0,
        n_electrons=6,
        n_electrons_brem=6,
    )
    return build_cases(sweep)[0]


@pytest.fixture
def refuse_lockstep_rows(monkeypatch):
    real = host_pass._row_buffers

    def row_buffers(p, c, sec_on):
        if c.transport_core == "lockstep":
            raise HostMemoryResourceError(LOCKSTEP_RESERVATION_PHASE, 0, 0)
        return real(p, c, sec_on)

    monkeypatch.setattr(host_pass, "_row_buffers", row_buffers)


@pytest.mark.parametrize("env_core", ["", "auto"])
def test_auto_reruns_a_refused_lockstep_reservation_per_electron(
    refuse_lockstep_rows, monkeypatch, env_core
):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", env_core)
    case = _case()
    got = runner._transport_case(case)
    ref = runner._transport_case(case, transport_core="per-electron")
    np.testing.assert_array_equal(got["segs"]["L_ang"], ref["segs"]["L_ang"])
    np.testing.assert_array_equal(got["segs"]["electron_id"], ref["segs"]["electron_id"])
    assert got["_recovery_events"][-1]["mitigation"] == "per-electron core"


def test_pinned_lockstep_still_refuses(refuse_lockstep_rows, monkeypatch):
    case = _case()
    with pytest.raises(HostMemoryResourceError):
        runner._transport_case(case, transport_core="lockstep")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    with pytest.raises(HostMemoryResourceError):
        runner._transport_case(case)


@pytest.mark.parametrize("env_core", ["", "auto"])
def test_auto_electron_blocks_use_the_per_electron_core(monkeypatch, env_core):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", env_core)
    case = _case()
    got = runner._transport_case(case, block_electrons=4)
    ref = runner._transport_case(case, transport_core="per-electron", block_electrons=4)
    np.testing.assert_array_equal(got["segs"]["L_ang"], ref["segs"]["L_ang"])
    with pytest.raises(ValueError, match="'lockstep' resolved to 'lockstep'"):
        runner._transport_case(case, transport_core="lockstep", block_electrons=4)
