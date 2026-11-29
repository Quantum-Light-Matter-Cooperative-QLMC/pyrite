"""Resolution windows, sustained VOV and ordered many-band parity."""

import numpy as np
import pytest

from pyrite._backend import BACKEND, _to_cpu, xp
from pyrite._precision import Precision, sampling_model
from pyrite._spectral_precision import resolution_bands
from pyrite.montecarlo.runner.adaptive import StoppingMonitor, without_wall_clock
from pyrite.montecarlo.spectrum.cxr._spectral_mass import accumulate_spectral_mass


def test_resolution_policy_roundtrip():
    policy = Precision(
        target_rse=0.1, max_histories=100, spectral_resolution_eV=10, spectral_range_eV=(500, 535)
    )
    assert len(policy.spectral_bands_eV or ()) == 4
    assert policy.spectral_bands_eV == resolution_bands((500, 535), 10)
    assert Precision.from_dict(policy.to_dict()) == policy
    with pytest.raises(ValueError, match="more than"):
        resolution_bands((50, 3000), 1)


def test_sustained_gate_late_outlier_and_resume():
    values = np.ones(120)
    values[40] = 100.0
    policy = Precision(
        target_rse=0.1,
        min_histories=20,
        max_histories=120,
        decision_growth=1.0,
        max_variance_of_variance=0.1,
        max_history_share=1.0,
        min_effective_histories=0.0,
        stability_checks=0,
        vov_consecutive_checks=3,
        tail_primary_count=3,
    )

    def measure(start, stop, block):
        return {"cxr": values[start:stop]}

    monitor = StoppingMonitor(policy, measure)
    monitor.on_block(0, 40, {})
    assert not monitor.should_stop(40)
    assert monitor.observable_status("cxr")["vov_pass_streak"] == 2
    resumed = StoppingMonitor(policy, measure)
    from copy import deepcopy

    resumed.restore_checkpoint(deepcopy(monitor.checkpoint_state()))
    for owner in (monitor, resumed):
        owner.on_block(40, 120, {})
        assert owner.should_stop(120)
        assert owner.stop_reason == "max_electrons"
        status = owner.observable_status("cxr")
        assert status["vov_pass_streak"] == 0
        assert status["top_primaries"][0]["primary_id"] == 40
    assert without_wall_clock(monitor.record()) == without_wall_clock(resumed.record())
    assert sampling_model(policy) != sampling_model(Precision(target_rse=0.1, max_histories=120))


def test_narrow_bands_delay_scalar_stop():
    policy = Precision(
        target_rse=0.1,
        min_histories=20,
        max_histories=100,
        decision_growth=1.0,
        min_effective_histories=0.0,
        stability_checks=0,
        max_variance_of_variance=1.0,
        max_history_share=1.0,
        spectral_bands_eV=((500, 510),),
    )

    def measure(start, stop, block):
        ids = np.arange(start, stop)
        return {"cxr": np.ones(stop - start), "cxr_band_00": (ids % 10 == 0).astype(float)}

    monitor = StoppingMonitor(policy, measure)
    monitor.on_block(0, 100, {})
    assert not monitor.should_stop(20)
    assert monitor.observable_status("cxr")["converged"]
    assert monitor.should_stop(100)
    assert monitor.stop_reason == "max_electrons"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_many_band_ordered_device_parity(monkeypatch, dtype):
    if BACKEND.name not in ("cuda", "rocm"):
        pytest.skip("many-band accelerator qualification")
    rng = np.random.default_rng(101)
    e = xp.asarray(rng.uniform(100, 3000, 3000), dtype=dtype)
    a = xp.asarray(rng.uniform(0.002, 2, 3000), dtype=dtype)
    w = xp.asarray(rng.uniform(0, 1, 3000), dtype=dtype)
    ids = xp.asarray(rng.integers(0, 63, 3000), dtype=np.int64)
    bands = resolution_bands((500, 1500), 10)

    def score():
        audit = {"spectral_bands_eV": bands, "n_electrons": 64}
        accumulate_spectral_mass(audit, e, a, w, ids)
        return _to_cpu(audit["electron_spectral_mass"])

    monkeypatch.setenv("PYRITE_HISTORY_MANY_BANDS", "0")
    expected = score()
    monkeypatch.setenv("PYRITE_HISTORY_MANY_BANDS", "1")
    actual = score()
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-14)
    np.testing.assert_array_equal(actual[:, -1], 0.0)
    np.testing.assert_array_equal(actual, score())
