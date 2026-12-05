"""Backend selection for the host-side radiative-moment and dielectric kernels.

Under ``PYRITE_KERNEL_BACKEND=rust`` the host callers in
``radiative_moments.py`` and ``hard_radiative.py`` must route to the
``pyrite._native`` radiative twins; under ``numba`` they must keep calling the
Numba kernels, with bit-identical results either way.
"""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _native
from pyrite.montecarlo.spectrum.brem_bremslib import prepare_bremslib_table
from pyrite.montecarlo.transport.hard_radiative import build_radiative_partition
from pyrite.montecarlo.transport.radiative_moments import prepare_radiative_moments
from tests.helpers.bremslib import synthetic_bremslib_arrays
from tests.helpers.native_parity import assert_same_bits


def _table(t1_MeV, z):
    return prepare_bremslib_table(
        synthetic_bremslib_arrays(t1_MeV=np.asarray(t1_MeV, dtype=float)),
        atomic_number=z,
        key=f"synthetic/{z}",
        digest="0" * 64,
    )


TABLE = _table([1.0e-2, 5.0e-2, 2.0e-1, 1.0, 3.0], 29)
TABLES = {"Cu": TABLE}
COMPOSITIONS = [[("Cu", 0.0849)]]


def _partition():
    partition = build_radiative_partition(TABLE, 6.0e4, 2.5e3, plasma_energy_eV=31.05)
    return (
        partition.photon_grid_eV,
        partition.scaled_sdcs_mb,
        partition.hard_cell_cs_cm2,
        partition.soft_stopping_cs_eV_cm2,
        partition.hard_rate_cs_cm2,
        partition.hard_stopping_cs_eV_cm2,
        partition.total_stopping_cs_eV_cm2,
    )


def _sample_photon_energy():
    partition = build_radiative_partition(TABLE, 6.0e4, 2.5e3, plasma_energy_eV=31.05)
    return tuple(partition.sample_photon_energy(u) for u in (0.0, 0.25, 0.5, 0.9, 0.999))


def _prepare():
    prepared = prepare_radiative_moments(
        COMPOSITIONS, TABLES, 2.0e4, 3.0e5, 5.0e3, dielectric=False
    )
    return (*prepared.moments, prepared.digest, *prepared.max_error_fraction)


def _evaluate():
    prepared = prepare_radiative_moments(
        COMPOSITIONS, TABLES, 2.0e4, 3.0e5, 5.0e3, dielectric=False
    )
    return tuple(
        prepared.evaluate(0, energy)
        for energy in (2.0e4, 6.0e4, 1.2345e5, 3.0e5, np.nextafter(3.0e5, 0.0))
    )


def _assert_same(actual, expected):
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected, strict=True):
        if isinstance(a, str):
            assert a == e
        else:
            assert_same_bits(a, e)


@pytest.mark.parametrize(
    ("twins", "call"),
    [
        (
            ("radiative_dielectric_scale_ev", "radiative_dielectric_cell_moments"),
            _partition,
        ),
        (
            ("radiative_dielectric_scale_ev", "radiative_dielectric_cell_moments"),
            _sample_photon_energy,
        ),
        (("radiative_exact_layer",), _prepare),
        (("radiative_exact_layer", "radiative_interpolate_moments"), _evaluate),
    ],
)
def test_radiative_host_selector(monkeypatch, twins, call):
    spies = {twin: Mock(wraps=getattr(_native, twin)) for twin in twins}
    for twin, spy in spies.items():
        monkeypatch.setattr(_native, twin, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    for spy in spies.values():
        spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    for spy in spies.values():
        spy.assert_called()
    _assert_same(actual, expected)
