"""Dielectric escape pruning retains pre-pruning source validation."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _escape_pruning as pruning


def test_stage_checks_all_pieces_before_pruning():
    energy = np.array([30.0, 40.0, 90.0])
    owner = np.array([0, 2, 2])
    composition = [("W", 0.05)]
    tables = {"W": object()}

    def stage(comp, supplied, energies, *, strict):
        assert comp is composition
        assert supplied is tables
        assert strict
        np.testing.assert_array_equal(energies, [30.0, 90.0, 90.0])
        raise ValueError("coverage failure")

    with pytest.raises(ValueError, match="coverage failure"):
        pruning.stage_brem_before_pruning(stage, "bremslib", composition, tables, energy, owner, 1)
    assert pruning.stage_brem_before_pruning(
        stage, "eedl", composition, tables, energy, owner, 0
    ) == ({}, {})


def test_dielectric_filter_keeps_penetrating_photons():
    owner = np.arange(2)
    fraction = np.ones(2)
    path = np.array([[100.0], [0.0]])
    with pruning.escape_pruning_override(1e-8) as policy:
        soft = pruning.prune_brem_pieces(
            owner, fraction, path, path, np.ones(2), [], None, xp=np, plasma_eV=30
        )
        hard = pruning.prune_brem_pieces(
            owner, fraction, path, path, np.full(2, 0.001), [], None, xp=np, plasma_eV=30
        )
    np.testing.assert_array_equal(soft[0], [1])
    np.testing.assert_array_equal(hard[0], owner)
    assert policy.dielectric_brem_calls == 2
    assert policy.counts["brem"]["kept_pairs"] == 6
    assert not policy.bypasses


def test_dielectric_all_opaque_block():
    path = np.full((2, 1), 100.0)
    with pruning.escape_pruning_override(1e-8) as policy:
        result = pruning.prune_brem_pieces(
            np.arange(2), np.ones(2), path, path, np.ones(2), [], None, xp=np, plasma_eV=30
        )
    assert all(value.size == 0 for value in result)
    assert policy.counts["brem"]["kept_pairs"] == 0
