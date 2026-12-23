"""Validation: cherenkov-tr-component-accounting."""

import pytest

from pyrite.montecarlo.spectrum._cherenkov_accounting import (
    _joint_energy_bound_eV,
    _require_joint_ownership,
)

_CASE = dict(
    transition_radiation="none",
    radiative_model="uncoupled",
    band_eV=(1.5, 3.0),
    other_bands_eV={"brem": (100, 1000)},
)
_PASSAGE = dict(
    downstream_eV=0.5,
    upstream_eV=0.125,
    remainder_bound_eV=0.375,
    soft_loss_eV=100,
    min_kinetic_eV=3000,
    max_photon_eV=3,
)


@pytest.mark.parametrize("mode", ["history", "bunch", "two-beam"])
def test_planar_stack_refused_even_with_disjoint_grids(mode):
    with pytest.raises(ValueError, match="transition radiation"):
        _require_joint_ownership(**(_CASE | dict(transition_radiation=mode)))


def test_unresolved_or_overlapping_emission_refused():
    _require_joint_ownership(**_CASE)
    for model in ("auto", "bremslib-soft-hard"):
        with pytest.raises(ValueError, match="uncoupled"):
            _require_joint_ownership(**(_CASE | dict(radiative_model=model)))
    for band in ((1, 4), (3, 10), (0.5, 1.5), (4, float("nan"))):
        with pytest.raises(ValueError, match="brem"):
            _require_joint_ownership(**(_CASE | dict(other_bands_eV={"brem": band})))


def test_full_passage_bound_and_missing_channels():
    assert _joint_energy_bound_eV(**_PASSAGE) == 1
    zero = dict.fromkeys(("upstream_eV", "downstream_eV", "remainder_bound_eV", "soft_loss_eV"), 0)
    assert _joint_energy_bound_eV(**(_PASSAGE | zero)) == 0
    with pytest.raises(ValueError, match="unobserved"):
        _joint_energy_bound_eV(**(_PASSAGE | dict(remainder_bound_eV=None)))
    for key in ("downstream_eV", "upstream_eV", "remainder_bound_eV"):
        with pytest.raises(ValueError, match="feedback"):
            _joint_energy_bound_eV(**(_PASSAGE | {key: 1.01}))
        with pytest.raises(ValueError, match="nonnegative"):
            _joint_energy_bound_eV(**(_PASSAGE | {key: -1}))
    with pytest.raises(ValueError, match="recoil"):
        _joint_energy_bound_eV(**(_PASSAGE | dict(min_kinetic_eV=2999)))
