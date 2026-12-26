"""Validation: cherenkov-tr-component-accounting."""

from dataclasses import replace

import numpy as np
import pytest

from pyrite.materials.crystal import HC_EV_ANG, M_E_EV
from pyrite.materials.optical_media import fused_silica_cherenkov_medium
from pyrite.montecarlo.spectrum._cherenkov_accounting import (
    _joint_energy_bound_eV,
    _joint_face_energy,
    _lossless_film_bound_eV,
    _require_joint_ownership,
)
from pyrite.montecarlo.spectrum._cherenkov_guided import _guided_spectrum
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import _silica_pass
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows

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


def _lossless_silica():
    # An explicit study approximation. Never silently drop extinction
    # from the supplied medium in the feedback gate.
    silica = fused_silica_cherenkov_medium((1.5, 3.0))
    response = replace(
        silica.response,
        medium="lossless silica control",
        segments=tuple((x, eps.real.astype(complex)) for x, eps in silica.response.segments),
    )
    return replace(silica, response=response, absorption_basis="assumed-lossless")


def test_film_bounds_every_native_crossing():
    medium, segments = _silica_pass(0.001, 6, seed=11)
    lossless = _lossless_silica()
    for primary in range(6):
        mask = segments["electron_id"] == primary
        path = {
            key: value[mask]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == mask.shape
        }
        with pytest.raises(ValueError, match="explicit lossless"):
            _lossless_film_bound_eV(path, medium, thickness_mm=0.001)
        bound = _lossless_film_bound_eV(path, lossless, thickness_mm=0.001)
        loss = np.sum(path["E_start_keV"] - path["E_end_keV"]) * 1000
        assert 0 < bound <= 0.01 * loss
        if primary == 3:
            grid = np.linspace(*lossless.band_eV, 9)
            faces = _joint_face_energy(
                path, lossless, grid, thickness_mm=0.001, subdivisions=2, n_cos=16, n_phi=16
            )
            guided = np.array(
                [
                    _guided_spectrum(
                        path,
                        index=np.sqrt(lossless.response.epsilon(e)).real,
                        energy_eV=e,
                        thickness_mm=0.001,
                        subdivisions=2,
                        n_phi=16,
                    )
                    for e in grid
                ]
            )
            assert np.all(guided > 0)
            assert sum(faces) + np.trapezoid(grid * guided.sum(axis=1), grid) < bound


def test_film_screen_refuses_small_loss_and_recoil():
    medium = _lossless_silica()
    for kinetic, reason in ((230.0, "feedback"), (2.0, "recoil")):
        path = _rows(
            [kinetic],
            [kinetic],
            1e4,
            t_start_ang=np.zeros(1),
            event_kind=np.array([EVENT_EXIT_BOTTOM]),
        )
        with pytest.raises(ValueError, match=reason):
            _lossless_film_bound_eV(path, medium, thickness_mm=0.001)


def test_inclined_feedback_envelope():
    # Independent Simpson integral in cherenkov-film-feedback, speeds
    # 4/5 and 3/5. Only FP64 rounding of a quadratic remains.
    length = HC_EV_ANG / (2 * np.pi)
    direction = np.array([[0.6, 0.0, 0.8]])
    path = _rows(
        [M_E_EV / 1500],
        [M_E_EV / 4000],
        length,
        v_hat=direction,
        r_mid=direction * length / 2,
        t_start_ang=np.zeros(1),
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
    )

    def bound(n, upper=3.0):
        medium = replace(_medium(n), band_eV=(1.5, upper), absorption_basis="assumed-lossless")
        return _lossless_film_bound_eV(path, medium, thickness_mm=length * 0.8e-7)

    assert bound(1.25) == pytest.approx(1.663047043105779, rel=1e-13)
    assert 0 < bound(1.25, 1.5 + 1e-9) < 1e-8
    assert bound(1) < bound(np.nextafter(1.0, 2.0))
    with pytest.raises(ValueError, match="guided envelope"):
        bound(2.25)
