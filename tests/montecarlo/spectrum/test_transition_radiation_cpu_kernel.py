"""Fused Numba TR history sums against the chunked NumPy reference route (#1881).

``history_field_sums`` sends NumPy callers to
``transition_radiation_cpu_kernel``; with ``_USE_JIT_TRANSITION`` off it runs
the chunked ``crossing_amplitudes`` route, the independent reference.

Validation: tr-crossing-superposition, tr-coherent-bunch
"""

from dataclasses import replace

import numba
import numpy as np
import pytest

import pyrite.montecarlo.spectrum.transition_radiation_crossings as crossings_module
from pyrite.montecarlo.spectrum import transition_radiation_cpu_kernel as cpu_kernel
from pyrite.montecarlo.spectrum.transition_radiation import composition_dielectric
from pyrite.montecarlo.spectrum.transition_radiation_crossings import (
    _take,
    boundary_crossings,
    crossing_amplitudes,
    history_field_sums,
)
from tests.montecarlo.spectrum.test_transition_radiation_crossings import _BILAYER, _run

pytestmark = pytest.mark.skipif(numba.config.DISABLE_JIT, reason="requires the compiled TR kernel")


@pytest.fixture(scope="module")
def bilayer_crossings():
    return boundary_crossings(_run(_BILAYER), _BILAYER)


def _directions(sign):
    theta = np.linspace(0.05, 1.2, 3)
    n = np.stack([np.sin(theta), 0.2 * np.ones_like(theta), sign * np.cos(theta)], -1)
    return (n / np.linalg.norm(n, axis=-1, keepdims=True))[None]


def _sums(crossings, energy, n, eps, coherence, *, fused, monkeypatch, **kw):
    monkeypatch.setattr(crossings_module, "_USE_JIT_TRANSITION", fused)
    return history_field_sums(crossings, energy, n, eps, coherence=coherence, **kw)


@pytest.mark.parametrize("coherence", ["history", "crossing", "bunch"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_fused_sums_match_the_numpy_reference(bilayer_crossings, monkeypatch, coherence, sign):
    crossings = bilayer_crossings
    assert np.any(np.bincount(crossings.electron_id) > 2)  # multi-crossing histories
    energy = np.geomspace(100.0, 3000.0, 12)[:, None]
    n = _directions(sign)
    eps = [composition_dielectric(comp, energy) for _, _, comp in _BILAYER]
    args = (crossings, energy, n, eps, coherence)
    calls = []
    kernel = cpu_kernel.history_sums

    def record(*args, **kwargs):
        calls.append(kwargs["sum_field"])
        return kernel(*args, **kwargs)

    monkeypatch.setattr(cpu_kernel, "history_sums", record)
    power, field = history_field_sums(*args[:-1], coherence=coherence)
    ref_power, ref_field = _sums(*args, fused=False, monkeypatch=monkeypatch, max_elements=500)
    assert calls == [coherence == "bunch"]
    assert power.shape == ref_power.shape == (12, 3) and field.shape == (12, 3, 3)
    np.testing.assert_allclose(power, ref_power, rtol=1e-11)
    scale = np.max(np.abs(ref_field))
    np.testing.assert_allclose(field, ref_field, rtol=1e-10, atol=1e-12 * scale)


def test_fused_sums_reject_out_of_range_interfaces(bilayer_crossings):
    crossings = _take(bilayer_crossings, np.array([0]))
    crossings = replace(crossings, interface=np.array([len(_BILAYER) + 1]))
    with pytest.raises(ValueError, match="interface must index"):
        history_field_sums(crossings, 800.0, [0.0, 0.0, 1.0], [0.99, 0.98])


def test_fused_sums_preserve_destructive_interference(bilayer_crossings, monkeypatch):
    crossings = _take(bilayer_crossings, np.array([0, 0]))
    # Two coincident copies of one crossing with nearly opposite charges.
    residual_charge = 2.0**-30
    crossings = replace(crossings, charge=np.array([1.0, -1.0 + residual_charge]))
    energy = np.array([[800.0]])
    direction = np.array([[[0.36, 0.48, 0.8]]])
    eps = [composition_dielectric(comp, energy) for _, _, comp in _BILAYER]
    power, field = _sums(
        crossings, energy, direction, eps, "bunch", fused=True, monkeypatch=monkeypatch
    )
    ref_power, ref_field = _sums(
        crossings, energy, direction, eps, "bunch", fused=False, monkeypatch=monkeypatch
    )
    single = crossing_amplitudes(_take(crossings, np.array([0])), energy, direction, eps)
    expected_field = single.reshape(1, 1, 3) * residual_charge
    # Cancellation of a 2^-30 residual amplifies double rounding by 2^30.
    np.testing.assert_allclose(field, expected_field, rtol=5e-7)
    np.testing.assert_allclose(power, np.sum(np.abs(expected_field) ** 2, axis=-1), rtol=1e-6)
    np.testing.assert_allclose(field, ref_field, rtol=5e-7)
    np.testing.assert_allclose(power, ref_power, rtol=1e-6)


@pytest.mark.skipif(numba.config.NUMBA_NUM_THREADS < 2, reason="requires multiple Numba threads")
def test_fused_sums_do_not_depend_on_the_thread_count(bilayer_crossings, monkeypatch):
    energy = np.geomspace(100.0, 3000.0, 7)[:, None]
    n = _directions(1.0)
    eps = [composition_dielectric(comp, energy) for _, _, comp in _BILAYER]
    threads = numba.get_num_threads()
    args = (bilayer_crossings, energy, n, eps, "bunch")
    try:
        numba.set_num_threads(1)
        ref_power, ref_field = _sums(*args, fused=True, monkeypatch=monkeypatch)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        power, field = _sums(*args, fused=True, monkeypatch=monkeypatch)
    finally:
        numba.set_num_threads(threads)
    np.testing.assert_array_equal(power, ref_power)
    np.testing.assert_array_equal(field, ref_field)
