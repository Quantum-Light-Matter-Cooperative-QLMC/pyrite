"""``ExactMuTable`` under ``rust`` is the bit-exact ``spectrum_host_exact_mu``.

Validation: narrow-beam-total-attenuation
"""

import numpy as np
import pytest

from pyrite import _native
from pyrite.materials.photon_cross_sections import EPDL_E_MAX_EV, EPDL_E_MIN_EV
from pyrite.montecarlo.spectrum.cxr import _escape_mu
from pyrite.montecarlo.spectrum.cxr._escape_mu import exact_mu_table

MOS2 = [("Mo", 0.0213), ("S", 0.0426)]
GRAPHITE = [("C", 0.1136)]
SILICON = [("Si", 0.0499)]


def _energies(table):
    """Random and log-spaced energies, every knot and its two float neighbours,
    the EPDL band edges, and the non-finite and signed-zero inputs."""
    rng = np.random.default_rng(1194)
    knots = np.asarray(table.knots)
    near = (np.nextafter(knots, -np.inf), knots, np.nextafter(knots, np.inf))
    special = [0.0, -0.0, -1.0, 0.5, EPDL_E_MIN_EV, EPDL_E_MAX_EV, 2.0e11]
    special += [np.nextafter(EPDL_E_MIN_EV, 0.0), np.nextafter(EPDL_E_MAX_EV, np.inf)]
    special += [np.inf, -np.inf, np.nan]
    return np.concatenate(
        [rng.uniform(1.0, 2.0e5, 50_000), np.geomspace(1.0, 1.0e11, 5_000), *near, special]
    )


def _bits(array):
    return np.ascontiguousarray(array, dtype=np.float64).view(np.uint64)


def _both(monkeypatch, table, energy):
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    want = table(energy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    got = table(energy)
    assert got.shape == want.shape and got.dtype == want.dtype
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("composition", [MOS2, SILICON, GRAPHITE])
def test_native_exact_mu_is_bit_identical(monkeypatch, composition):
    table = exact_mu_table(composition)
    energy = _energies(table)
    _both(monkeypatch, table, energy)
    block = energy[:12_000].reshape(30, 400)
    for view in (
        block,
        np.asfortranarray(block),
        energy[::3],
        energy[:9_000].reshape(3, 50, 60)[:, ::2],
        energy.astype(np.float32),
        np.float64(2_000.0) * np.ones(()),
    ):
        _both(monkeypatch, table, view)


def test_native_exact_mu_bits_do_not_depend_on_threads():
    table = exact_mu_table(MOS2)
    energy = _energies(table)
    args = (table.knots, table.value, table.slope, energy, EPDL_E_MIN_EV, EPDL_E_MAX_EV)
    one = _native.spectrum_host_exact_mu(*args, threads=1)
    for threads in (2, 7):
        np.testing.assert_array_equal(
            _bits(_native.spectrum_host_exact_mu(*args, threads=threads)), _bits(one)
        )


def test_numba_and_float32_real_keep_the_array_code(monkeypatch):
    table = exact_mu_table(SILICON)
    energy = np.geomspace(10.0, 1.0e5, 1_000)

    def refuse(*args, **kwargs):
        raise AssertionError("the native exact mu must not run here")

    monkeypatch.setattr(_native, "spectrum_host_exact_mu", refuse)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    table(energy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    monkeypatch.setattr(_escape_mu, "REAL", np.float32)
    assert table(energy).dtype == np.float32


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("knots", np.arange(8.0)[::2]),
        ("value", np.ones(3)),
        ("knots", np.ones(1)),
        ("energy", np.ones((2, 2))),
    ],
)
def test_exact_mu_binding_validation(name, bad):
    args = {
        "knots": np.array([1.0, 2.0, 3.0, 4.0]),
        "value": np.ones(4),
        "slope": np.zeros(4),
        "energy": np.ones(5),
        "e_min": 1.0,
        "e_max": 10.0,
    }
    if name == "knots" and bad.size == 1:
        args.update(value=np.ones(1), slope=np.zeros(1))
    args[name] = bad
    with pytest.raises((ValueError, TypeError)):
        _native.spectrum_host_exact_mu(**args)
