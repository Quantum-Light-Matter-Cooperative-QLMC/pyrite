"""Continuum energy screen for the nondispersive disk.

Validation: cherenkov-disk-feedback
"""

from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from math import factorial, pi

import numpy as np
import pytest

from pyrite.materials.crystal import HC_EV_ANG
from pyrite.montecarlo.spectrum._cherenkov_disk_feedback import (
    _lossless_disk_bound_eV,
    _screened_disk_passages,
)
from pyrite.montecarlo.transport.events import EVENT_EXIT_BOTTOM
from tests.montecarlo.spectrum.test_cherenkov_accounting import _lossless_silica
from tests.montecarlo.spectrum.test_cherenkov_slab import _medium
from tests.montecarlo.spectrum.test_cherenkov_slab_tracks import _silica_pass
from tests.montecarlo.spectrum.test_cherenkov_tracks import _rows


def _constant_disk(n=1.46):
    base = _medium(n)
    source = f"Synthetic constant n={n}, kappa=0"
    response = replace(
        base.response,
        source=source,
        source_sha256=sha256(source.encode()).hexdigest(),
        dataset_id="constant-disk-control",
        license="synthetic",
        reference="cherenkov-disk-feedback",
        source_units="eV, dimensionless index",
        temperature_K=None,
        uncertainty="exact model input",
    )
    return replace(base, response=response, band_eV=(1.5, 3.0), absorption_basis="assumed-lossless")


def _path(*, energy=230.0, loss=0.5, transverse=0.0, offset=0.0):
    axial = np.sqrt(1 - transverse**2)
    direction = np.array([[transverse, 0.0, axial]])
    length = 1e4 / axial
    return _rows(
        [energy],
        [energy - loss],
        length,
        v_hat=direction,
        r_mid=direction * length / 2 + [offset, 0, 0],
        t_start_ang=np.zeros(1),
        event_kind=np.array([EVENT_EXIT_BOTTOM]),
    )


def _screen(path, medium, *, radius=0.002, depth=0.001):
    return _lossless_disk_bound_eV(path, medium, thickness_mm=depth, radius_mm=radius)


def test_constant_disk_on_six_transported_paths():
    _, segments = _silica_pass(0.001, 6, seed=11)
    medium = _constant_disk()
    for primary in range(6):
        mask = segments["electron_id"] == primary
        path = {
            key: value[mask][::-1]
            for key, value in segments.items()
            if getattr(value, "shape", ())[:1] == mask.shape
        }
        loss = np.sum(path["E_start_keV"] - path["E_end_keV"]) * 1000
        assert _screen(path, medium) == 4.60 < 0.01 * loss


def test_only_explicit_nondispersive_control():
    path = _path()
    for index in (1.45, 1.47):
        assert _screen(path, _constant_disk(index)) == 4.60
    for medium in (_medium(1.46, 1e-10), _lossless_silica(), _constant_disk(1.48)):
        with pytest.raises(ValueError, match="constant lossless"):
            _screen(path, replace(medium, band_eV=(1.5, 3.0)))
    with pytest.raises(ValueError, match="band"):
        _screen(path, replace(_constant_disk(), band_eV=(1.49, 3.0)))


def test_disk_packet_support_and_energy_refusals():
    medium = _constant_disk()
    # The midpoint is inside the allowed cylinder but the exit is outside it.
    with pytest.raises(ValueError, match="clearance"):
        _screen(_path(transverse=0.06, offset=300), medium)
    for radius in (0.00191, np.nan, np.inf):
        with pytest.raises(ValueError, match=r"radius|clearance"):
            _screen(_path(), medium, radius=radius)
    with pytest.raises(ValueError, match="thickness"):
        _screen(_path(), medium, depth=0.002)
    with pytest.raises(ValueError, match="direction"):
        _screen(_path(transverse=0.071), medium)
    for energy in (220, 240):
        with pytest.raises(ValueError, match="speed"):
            _screen(_path(energy=energy), medium)
    with pytest.raises(ValueError, match="feedback"):
        _screen(_path(loss=0.45), medium)


def _sinc_hundredths(i):
    # Reduce sin(pi*x) to |x| <= 1/2. Exact rationals, except for replacing
    # pi by 3.14159265 and terminating sinc at degree 12. Each contributes
    # < 1e-8 by the integral of cos and the alternating series remainder.
    if i == 0:
        return Fraction(1)
    periods, rem = divmod(i + 50, 100)
    r = rem - 50
    angle = Fraction(314159265 * r, 10**10)
    series = sum((-(angle**2)) ** j / factorial(2 * j + 1) for j in range(7))
    return Fraction((-1 if periods % 2 else 1) * r, i) * series


@pytest.mark.parametrize(
    ("duration", "coefficients", "left", "right"),
    [(2, (-34, 60, 111, 108, 91), 241, 485), (0.78, (110, 110), 94, 189)],
)
def test_packet_filter_majorizes_every_in_band_frequency(duration, coefficients, left, right):
    # x = kT/(2 pi). The two endpoint checks include the whole energy band.
    assert left / 100 < 1.5 * duration * 1e4 / HC_EV_ANG
    assert right / 100 > 3 * duration * 1e4 / HC_EV_ANG
    assert sum((-1) ** j * a for j, a in enumerate(coefficients, 1)) == 0
    # Linear interpolation error <= max |F''| * step² / 8. Reserve 1e-6
    # for the sum of sinc remainders at the nodes.
    assert 2 * pi**2 / 3 * sum(map(abs, coefficients)) / 100 * 0.01**2 / 8 < 0.001
    for i in range(left, right + 1):
        value = sum(
            a * (_sinc_hundredths(i - j * 100) + _sinc_hundredths(i + j * 100))
            for j, a in enumerate(coefficients, 1)
        )
        assert value / 100 > Fraction(101, 100)

    a = np.array(coefficients) / 100
    h = np.arange(1, len(a) + 1) * 2 * pi / duration
    # Parseval for g, its derivative and its compact primitive.
    if duration == 2:
        assert 2 * pi / duration * (a @ a) < 11.631
        assert 2 * pi / duration * np.sum((h * a) ** 2) < 1612.62
    assert 2 * pi / duration * np.sum((a / h) ** 2) < (0.14277 if duration == 2 else 0.18777)


def _screen_population(segments, count):
    return _screened_disk_passages(
        segments, _constant_disk(), n_incident=count, thickness_mm=0.001, radius_mm=0.002
    )


def test_batch_screen_preserves_complete_histories_before_scoring():
    _, segments = _silica_pass(0.001, 6, seed=29)
    count = len(segments["electron_id"])
    shuffled = {
        key: value[::-1] if getattr(value, "shape", ())[:1] == (count,) else value
        for key, value in segments.items()
    }
    paths = _screen_population(shuffled, 6)
    assert len(paths) == 6
    for primary, path in enumerate(paths):
        assert np.all(path["electron_id"] == primary)
        expected = segments["t_start_ang"][segments["electron_id"] == primary]
        np.testing.assert_array_equal(np.sort(path["t_start_ang"]), np.sort(expected))
    for bad in (5, 7, True, 6.5):
        with pytest.raises(ValueError, match="incident"):
            _screen_population(segments, bad)
    # Reordering or concatenating captures cannot hide unsupported rows.
    malformed = dict(shuffled, E_end_keV=shuffled["E_end_keV"][:-1])
    with pytest.raises(ValueError, match="E_end_keV"):
        _screen_population(malformed, 6)
    missing = dict(shuffled, electron_id=shuffled["electron_id"] % 5)
    with pytest.raises(ValueError, match="incident"):
        _screen_population(missing, 6)
    with pytest.raises(ValueError, match="grooved"):
        _screen_population(dict(shuffled, vacuum_elec_id=np.array([1])), 6)


def test_batch_refuses_low_loss_even_when_average_would_pass():
    # Mean continuous loss 500 eV would hide the 400 eV crossing.
    first, last = _path(loss=0.6), _path(loss=0.4)
    batch = {name: np.concatenate([first[name], last[name]]) for name in first}
    batch["electron_id"][1] = 1
    with pytest.raises(ValueError, match=r"electron_id=1: .*feedback"):
        _screen_population(batch, 2)


def test_screen_refuses_population_with_unsupported_deflections(record_property):
    _, segments = _silica_pass(0.001, 256, seed=29)
    assert segments["n_transmitted"] == 256
    outside = np.linalg.norm(segments["v_hat"][:, :2], axis=1) > 0.07
    refused = np.unique(segments["electron_id"][outside])
    record_property("outside_direction_limit", len(refused))
    assert 0 < len(refused) < 256
    with pytest.raises(ValueError, match=rf"electron_id={refused[0]}: .*direction"):
        _screen_population(segments, 256)
