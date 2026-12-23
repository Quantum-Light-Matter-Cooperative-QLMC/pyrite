"""Family accounting for the private #2117 shared cone screen."""

import numpy as np
import pytest

from checks.detector_cone_screen_2117 import decode, families


def test_union_with_rejections_shared_and_disjoint_copies():
    parent = np.array([0, 0, 0, 0, 2, 2])
    proposals, masks = decode(parent, np.array([4, 13, 14, 15, 8, 10]), 3)
    block = {
        "elec_id": np.array([128, 129, 129, 130]),
        "cone_split": {
            "electron_start": 128,
            "killed": np.zeros(3, dtype=bool),
            "parent": parent[masks != 0],
            "weight": masks[masks != 0].astype(float),
            "copies": {"elec_id": np.array([0, 1, 1, 2, 2, 2, 3])},
        },
    }
    np.testing.assert_array_equal(
        families(block, proposals, True),
        [
            [[4, 2, 1, 4], [0, 0, 2, 0], [0, 0, 1, 0]],
            [[3, 2, 1, 5], [0, 0, 2, 0], [2, 1, 1, 1]],
        ],
    )


def test_all_rejected_and_invalid_ladder():
    parent = np.array([0])
    with pytest.raises(ValueError, match="invalid shared"):
        decode(parent, np.array([-1.0]), 1)
    proposals, masks = decode(parent, np.array([12.0]), 1)
    assert masks.tolist() == [0]
    block = dict(
        elec_id=np.array([0]),
        cone_split=dict(
            electron_start=0, killed=[False], parent=parent[:0], weight=masks[:0], copies=None
        ),
    )
    assert families(block, proposals, True).tolist() == [[[1, 0, 1, 0]]] * 2
