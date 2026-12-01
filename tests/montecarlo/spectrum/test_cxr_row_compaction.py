"""Row compaction ahead of CXR amplitudes equals late line rejection (#1569).

Validation: absorption-pruning-escape-bound
"""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _escape_pruning as pruning
from pyrite.montecarlo.spectrum.cxr import _row_compaction as compaction
from tests.montecarlo.spectrum.test_absorption_pruning_policy import _base_case


def _score(threshold, compact):
    from pyrite.montecarlo import runner

    case = {**_base_case(), "Ne": 4, "Ne_brem": 4}
    transport = runner._transport_case(case, transport_core="per-electron")
    with pruning.escape_pruning_override(threshold, route="cxr-incoherent") as policy:
        if compact:
            with compaction.row_compaction_override():
                out = runner._spectrum_case(case, transport)
        else:
            out = runner._spectrum_case(case, transport)
    return out, policy


@pytest.mark.parametrize("threshold", [1e-8, 0.5, 0.99])
def test_compaction_is_bit_identical_to_late_rejection(threshold):
    before = dict(compaction.STATS)
    late, late_policy = _score(threshold, compact=False)
    early, early_policy = _score(threshold, compact=True)
    np.testing.assert_array_equal(early["spec"], late["spec"])
    np.testing.assert_array_equal(early["spec_characteristic"], late["spec_characteristic"])
    assert early_policy.counts["cxr"]["kept"] == late_policy.counts["cxr"]["kept"]
    assert early_policy.counts["cxr"]["items"] <= late_policy.counts["cxr"]["items"]
    assert compaction.STATS["blocks"] > before["blocks"]
    if threshold == 0.99:
        assert compaction.STATS["kept_rows"] - before["kept_rows"] < (
            compaction.STATS["rows"] - before["rows"]
        )


def test_unit_cuts_follow_original_rows():
    from types import SimpleNamespace

    bt = SimpleNamespace(N_g=2, seg_block=2)
    rows = np.array([0, 3, 4])  # units 0, 1, 2
    gm_idx = np.array([0, 1, 2, 5])  # compacted rows 0, 0, 1, 2
    assert compaction.unit_cuts(bt, gm_idx, rows) == [(0, 2), (2, 3), (3, 4)]
    assert compaction.unit_cuts(bt, np.array([], dtype=int), rows) == []
