"""Explicit CXR band scores and stopping; zeros are not convergence."""

import numpy as np
import pytest

from pyrite._backend import _to_cpu, xp
from pyrite._precision import Precision, sampling_model
from pyrite.montecarlo.runner.adaptive import StoppingMonitor
from pyrite.montecarlo.spectrum.cxr._band_mass import sincsq_band_mass
from pyrite.montecarlo.spectrum.cxr._spectral_mass import accumulate_spectral_mass


def _settings(**kwargs):
    return Precision(
        target_rse=0.1,
        min_histories=20,
        max_histories=100,
        stability_checks=0,
        min_effective_histories=0,
        max_history_share=1,
        max_variance_of_variance=1,
        **kwargs,
    )


def test_spectral_policy_roundtrip():
    old = _settings()
    assert "spectral_bands_eV" not in old.to_dict()
    policy = _settings(spectral_bands_eV=((100.0, 200.0), (400.0, 500.0)))
    assert Precision.from_dict(policy.to_dict()) == policy
    assert sampling_model(policy) != sampling_model(old)


def test_empty_band_cannot_converge():
    settings = _settings(spectral_bands_eV=((100.0, 200.0),))

    def measure(start, stop, block):
        return {"cxr": np.ones(stop - start), "cxr_band_00": np.zeros(stop - start)}

    monitor = StoppingMonitor(settings, measure)
    monitor.on_block(0, 100, {})
    assert monitor.should_stop(100)
    assert monitor.stop_reason == "max_electrons"
    assert monitor.record()["statistics"]["cxr"]["converged"]
    assert not monitor.record()["statistics"]["cxr_band_00"]["converged"]


def test_band_scores_per_primary_and_missing_primary():
    bands = ((50.0, 500.0), (500.0, 1000.0))
    e = xp.asarray([100.0, 700.0, 800.0])
    a = xp.asarray([0.1, 0.03, 0.02])
    w = xp.asarray([1.0, 2.0, 3.0])
    ids = xp.asarray([0, 2, 0], dtype=np.int64)
    audit = {"spectral_bands_eV": bands, "n_electrons": 4}
    accumulate_spectral_mass(audit, e, a, w, ids)
    scores = np.asarray(_to_cpu(audit["electron_spectral_mass"]))
    assert scores.shape == (2, 4)
    np.testing.assert_array_equal(scores[:, [1, 3]], 0.0)
    for row, (lo, hi) in zip(scores, bands, strict=True):
        for primary in (0, 2):
            keep = ids == primary
            expected = float(_to_cpu(sincsq_band_mass(a[keep], e[keep], w[keep], lo, hi)))
            assert row[primary] == pytest.approx(expected, rel=2e-6)
    accumulate_spectral_mass(audit, e, a, w, ids)
    np.testing.assert_allclose(_to_cpu(audit["electron_spectral_mass"]), 2 * scores)


def test_spectral_brem_policy_is_independent():
    policy = _settings(
        spectral_bands_eV=((100.0, 200.0),),
        observables=("cxr", "brem"),
        brem_target_rse=0.1,
        brem_max_histories=100,
    )
    assert policy.brem_policy().spectral_bands_eV is None


@pytest.mark.slow
def test_joint_history_spectral_monitor_integrates_actual_lines(monkeypatch):
    from pyrite.montecarlo.runner import cxr_grid
    from pyrite.montecarlo.runner.streamed_scoring import run_case_streamed
    from tests.montecarlo.runner.test_fiber_adaptive_1503 import _case, _precision

    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    monkeypatch.setattr(cxr_grid, "store_coordinates", lambda key, record: None)
    bands = ((500.0, 1000.0), (1000.0, 1500.0))
    case = _case(_precision(spectral_bands_eV=bands), history=True, joint=True, auto_grid=True)
    result = run_case_streamed(case, 7, transport_core="per-electron")
    stats = result["adaptive_sampling"]
    for i, band in enumerate(bands):
        status = stats["statistics"][f"cxr_band_{i:02d}"]
        assert status["band_eV"] == list(band)
        assert status["mean"] > 0.0
        assert status["n_electrons"] == stats["realized_electrons"]
    assert "cxr_band_00" in stats["statistics"]
    assert "brem" in stats["statistics"]
