"""Fixed lockstep histories do not depend on allocation success or outer batching."""

import numpy as np
import pytest

from pyrite._backend import BACKEND
from pyrite.campaign.sweep import BeamSpec, Sweep, build_cases
from pyrite.montecarlo import runner
from pyrite.montecarlo._lockstep import LOCKSTEP_BLOCK_SIZE
from pyrite.montecarlo.runner.block_transport import block_transport_core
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
def test_auto_refuses_when_one_lockstep_block_cannot_fit(
    refuse_lockstep_rows, monkeypatch, env_core
):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", env_core)
    with pytest.raises(HostMemoryResourceError) as exc:
        runner._transport_case(_case())
    assert exc.value.phase == LOCKSTEP_RESERVATION_PHASE


def test_pinned_lockstep_still_refuses(refuse_lockstep_rows, monkeypatch):
    case = _case()
    with pytest.raises(HostMemoryResourceError):
        runner._transport_case(case, transport_core="lockstep")
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    with pytest.raises(HostMemoryResourceError):
        runner._transport_case(case)


@pytest.mark.parametrize("env_core", ["", "auto", "lockstep"])
def test_auto_electron_blocks_use_the_lockstep_core(monkeypatch, env_core):
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", env_core)
    case = _case()
    got = runner._transport_case(case, block_electrons=LOCKSTEP_BLOCK_SIZE)
    ref = runner._transport_case(case, transport_core="lockstep")
    np.testing.assert_array_equal(got["segs"]["L_ang"], ref["segs"]["L_ang"])
    assert "_recovery_events" not in got
    with pytest.raises(ValueError, match="lockstep"):
        runner._transport_case(case, block_electrons=4)


@pytest.mark.parametrize(
    ("case", "monitor"), [({}, object()), ({"secondary_threshold_eV": 1000.0}, None)]
)
def test_only_unpinned_monitored_or_cascade_blocks_switch_cores(monkeypatch, case, monitor):
    monkeypatch.delenv("PYRITE_MC_TRANSPORT_CORE", raising=False)
    assert block_transport_core(case, "auto", "lockstep", 10, monitor) == "per-electron"
    with pytest.raises(ValueError, match="per-electron or CUDA"):
        block_transport_core(case, "lockstep", "lockstep", 10, monitor)
    monkeypatch.setenv("PYRITE_MC_TRANSPORT_CORE", "lockstep")
    with pytest.raises(ValueError, match="per-electron or CUDA"):
        block_transport_core(case, "auto", "lockstep", 10, monitor)
