"""Versioned opt-in qualification scope and fail-closed route admission."""

import json

import numpy as np
import pytest

from pyrite.montecarlo.spectrum import _escape_pruning as pruning
from pyrite.montecarlo.spectrum._escape_pruning_policy import (
    EscapePruningPolicy,
    qualification_scope,
)


def test_serialization_and_disabled_reference_scope():
    policy = EscapePruningPolicy(1e-8, photon_block=2, characteristic_group=4)
    restored = EscapePruningPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    options = dict(route="bremslib", purpose="final-spectrum", affine_escape=True)
    grid = np.arange(10)
    assert pruning.brem_block_size(grid, None, None) is None
    with qualification_scope(restored, **options):
        assert pruning.brem_block_size(grid, None, None) == 2
        with qualification_scope(None, **options):
            assert pruning.brem_block_size(grid, None, None) is None
        assert pruning.brem_block_size(grid, None, None) == 2
    assert pruning.brem_block_size(grid, None, None) is None


def test_qualification_only_activates_the_requested_scoring_route():
    policy = EscapePruningPolicy(1e-8, photon_block=2)
    grid = np.arange(10)
    with policy.final_scope(
        route="bremslib", purpose="final-spectrum", affine_escape=True
    ) as audit:
        assert pruning.brem_block_size(grid, None, None) == 2
        assert pruning.brem_block_size(grid, None, None, model="eedl") is None

    assert audit.bypasses == {"eedl:outside_policy_route": 1}

    with policy.final_scope(route="characteristic", purpose="final-spectrum", affine_escape=True):
        assert pruning.brem_block_size(grid, None, None) is None


@pytest.mark.parametrize("route", ["cxr-coherent", "grouped-flight", "temporal", "unknown"])
def test_unsupported_route(route):
    with pytest.raises(ValueError, match="admitted final-spectrum"):
        EscapePruningPolicy(1e-8).final_scope(
            route=route, purpose="final-spectrum", affine_escape=True
        )


@pytest.mark.parametrize("purpose", ["monitor", "selection", "grid", "roulette-screen"])
def test_nonfinal_purpose(purpose):
    with pytest.raises(ValueError, match="admitted final-spectrum"):
        EscapePruningPolicy(1e-8).final_scope(
            route="cxr-incoherent", purpose=purpose, affine_escape=True
        )


def test_nonaffine():
    with pytest.raises(ValueError, match="affine escape"):
        EscapePruningPolicy(1e-8).final_scope(
            route="characteristic", purpose="final-spectrum", affine_escape=False
        )


def test_bad_model():
    with pytest.raises(ValueError, match="unknown escape pruning model"):
        EscapePruningPolicy.from_dict({"model": "v999", "threshold": 1e-8})


def test_admission_is_serialized_and_reaches_the_scope():
    policy = EscapePruningPolicy(1e-8, photon_block=2, admission=True)
    restored = EscapePruningPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy and restored.admission is True
    # Records written before admission existed restore as raw trials.
    legacy = {"model": policy.model, "threshold": 1e-8, "photon_block": 2}
    assert EscapePruningPolicy.from_dict(legacy).admission is False
    with policy.final_scope(route="bremslib", purpose="final-spectrum", affine_escape=True) as s:
        assert s.admission is True
    with pytest.raises(TypeError, match="admission"):
        EscapePruningPolicy(1e-8, admission=1)
