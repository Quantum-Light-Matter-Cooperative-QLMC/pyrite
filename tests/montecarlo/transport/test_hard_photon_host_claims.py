"""Known row storage for deferred hard-photon completion."""

import numpy as np
import pytest

from pyrite.montecarlo.transport._host_reservations import (
    HostReservationLedger,
    ReservationInvariantError,
)
from pyrite.montecarlo.transport._scorer_host_claims import (
    ScorerHostClaims,
    admit_hard_photon_host_rows,
)
from pyrite.montecarlo.transport.host_memory import HostMemoryResourceError


def test_completion_claim_retained_through_scoring_scope():
    energies = np.zeros(3)
    size = 3 * (48 + 1 + np.dtype(np.intp).itemsize)
    ledger = HostReservationLedger(size * 2, size, headroom=lambda: size * 2)
    claims = ScorerHostClaims(ledger.scorer)
    with claims.activate():
        admit_hard_photon_host_rows(energies, None)
        assert ledger.snapshot().claimed_bytes == size
    assert ledger.snapshot().claimed_bytes == size
    claims.finish(lambda: None)
    assert ledger.snapshot().claimed_bytes == 0
    ledger.close()


def test_completion_refused_before_materialization():
    size = 3 * (48 + 1 + np.dtype(np.intp).itemsize)
    ledger = HostReservationLedger(size * 2, size - 1, headroom=lambda: size * 2)
    claims = ScorerHostClaims(ledger.scorer)
    with claims.activate():
        with pytest.raises(HostMemoryResourceError, match="hard photon completion host rows"):
            admit_hard_photon_host_rows(np.zeros(3), None)
    assert ledger.snapshot().claimed_bytes == 0
    claims.finish(lambda: None)
    ledger.close()


@pytest.mark.parametrize("energies,keys", [(object(), None), (np.zeros(2), object())])
def test_unqualified_completion_inputs_refused(energies, keys):
    ledger = HostReservationLedger(1024, 512, headroom=lambda: 1024)
    claims = ScorerHostClaims(ledger.scorer)
    with claims.activate():
        with pytest.raises(ReservationInvariantError, match="host rows without lineage"):
            admit_hard_photon_host_rows(energies, keys)
    claims.finish(lambda: None)
    ledger.close()
    # Untracked completion does not add a restriction.
    admit_hard_photon_host_rows(energies, keys)
