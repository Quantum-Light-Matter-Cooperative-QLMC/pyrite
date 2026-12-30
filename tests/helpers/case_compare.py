"""Helpers for comparing case dictionaries whose grids are exact arrays (#278)."""

import pickle
from dataclasses import replace

import numpy as np


def first_geometry(sweep):
    """Keep every beam energy and layer, dropping poses after the first."""
    from pyrite.campaign.sweep import target_replace

    target = sweep.target
    return replace(
        sweep,
        target=target_replace(
            target,
            thickness_ang=np.atleast_1d(target.thickness)[0],
            tilt_deg=np.atleast_1d(target.tilt_deg)[0],
            tilt_azim_deg=np.atleast_1d(target.tilt_azim_deg)[0],
        ),
    )


def first_case(sweep, *args, **kwargs):
    """Build the first case with its original grid, name and seed."""
    from pyrite.campaign.sweep import build_cases

    return build_cases(first_geometry(sweep), *args, **kwargs)[0]


def assert_same_case(actual, expected):
    """Compare two case dictionaries key by key; array values compare elementwise."""
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(actual[key], value, err_msg=key)
        else:
            assert actual[key] == value, key


def assert_same_sweep_keys(pairs):
    """Compare every typed key input, exercising the full hash once per energy.

    These are two builds of the same sweep in one process. Comparing binary
    mappings preserves array bytes, scalar types and signed zeros, without
    converting the same dense grids to decimal JSON at every orientation.
    """
    from pyrite.campaign.profiles import case_content_key

    checked = set()
    for left, right in pairs:
        a = pickle.dumps(left.to_dict(), protocol=5)
        b = pickle.dumps(right.to_dict(), protocol=5)
        assert a == b, left["name"]
        energy = left["E0_keV"]
        if energy not in checked:
            assert case_content_key(left) == case_content_key(right)
            checked.add(energy)
    assert checked, "expected at least one shared case"
