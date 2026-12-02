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


def test_history_route_blocks_are_not_compacted():
    from types import SimpleNamespace

    blk = SimpleNamespace(sb=slice(0, 4))
    bt = SimpleNamespace(ES=np.zeros((4, 2, 3)))
    with compaction.row_compaction_override():
        assert compaction.compact_block(None, bt, blk) == (blk, None, None)


def test_layered_compaction_preserves_edge_audit():
    from pyrite.montecarlo import mc_cxr_spectrum
    from tests.montecarlo.spectrum.test_layered_batched_route import (
        HKLS,
        LAYERS,
        TILTED_N_HAT,
        _segments,
    )

    # The axis spans the Si K edge and the escape path crosses multiple layers.
    grid = np.arange(500.0, 4000.0, 2.0)
    segments = _segments()

    def score(audit):
        return mc_cxr_spectrum(
            segments,
            grid,
            crystal="hopg",
            hkl_list=HKLS,
            B_ang2=0.8,
            layers=LAYERS,
            n_hat=TILTED_N_HAT,
            truncation_audit=audit,
        )

    reference_audit = {"start_eV": grid[0], "stop_eV": grid[-1], "n_electrons": 4}
    compact_audit = reference_audit.copy()
    # An out-of-axis resonance can overflow the intermediate tail estimate.
    # The audit clips that estimate to the full line mass.
    with np.errstate(over="ignore"):
        score(reference_audit)
    with pruning.escape_pruning_override(0.99, route="cxr-incoherent"):
        late = score(None)
        before = compaction.STATS.copy()
        with compaction.row_compaction_override():
            compact = score(None)
            with np.errstate(over="ignore"):
                score(compact_audit)
        dropped = (
            compaction.STATS["rows"]
            - before["rows"]
            - (compaction.STATS["kept_rows"] - before["kept_rows"])
        )
    assert dropped > 0
    np.testing.assert_array_equal(compact, late)
    assert reference_audit["line_mass"] > 0
    assert compact_audit.keys() == reference_audit.keys()
    for key in reference_audit:
        np.testing.assert_array_equal(compact_audit[key], reference_audit[key])
