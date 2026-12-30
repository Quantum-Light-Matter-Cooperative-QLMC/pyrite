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


def test_spectral_transport_chunk_bound_applies_after_row_admission():
    from pyrite.montecarlo.runner.stream_sizing import AdaptiveChunkPlan

    plan = AdaptiveChunkPlan.for_core("cuda", block_limit=100_000, monitor_limit=16_384)
    plan.observe(0, 1, {"electron_id": np.zeros(1, dtype=np.int64)})
    assert plan.next_stop(1_000, 65_536, 100_000_000) == 17_384


def test_monitor_omits_axis_totals_but_keeps_whole_and_band_scores(monkeypatch):
    from pyrite.montecarlo.spectrum._deferred_mass import settle_electron_mass
    from pyrite.montecarlo.spectrum.cxr import _kernels

    whole = {
        "mass_only": True,
        "start_eV": 500.0,
        "stop_eV": 900.0,
        "extension_stops_eV": (1000.0, 2000.0),
        "n_electrons": 4,
        "spectral_bands_eV": ((500.0, 700.0), (700.0, 900.0)),
    }
    monitor = dict(whole, _electron_only=True)
    lines = (
        xp.asarray([600.0, 700.0, 800.0]),
        xp.asarray([0.1, 0.03, 0.02]),
        xp.asarray([1.0, 2.0, 3.0]),
        xp.asarray([0, 2, 0], dtype=np.int64),
    )

    def accumulate(audit):
        _kernels._accumulate_edge_truncation(audit, *lines)
        _kernels._accumulate_edge_truncation(audit, *lines)
        settle_electron_mass(audit)

    accumulate(whole)
    monkeypatch.setattr(_kernels, "_edge_tail_sums", lambda *args: pytest.fail("unused tails"))
    accumulate(monitor)
    for key in ("line_mass", "mass_above", "mass_below", "mass_above_extension"):
        assert key in whole and key not in monitor
    for key in ("electron_mass", "electron_spectral_mass"):
        np.testing.assert_array_equal(_to_cpu(monitor[key]), _to_cpu(whole[key]))


@pytest.mark.parametrize("many_bands", [False, True])
def test_band_scores_per_primary_and_missing_primary(monkeypatch, many_bands):
    monkeypatch.setenv("PYRITE_HISTORY_MANY_BANDS", str(int(many_bands)))
    bands = (
        (50.0, 500.0),
        (500.0, 1000.0),
        (700.0, 1100.0),
        (1300.0, 1400.0),
        (1400.0, 1500.0),
        (1500.0, 1600.0),
        (1600.0, 1700.0),
        (1700.0, 1800.0),
        (1800.0, 1900.0),
    )
    e = xp.asarray([500.0, 700.0, 800.0])
    a = xp.asarray([0.1, 0.03, 0.02])
    w = xp.asarray([1.0, 2.0, 3.0])
    ids = xp.asarray([0, 2, 0], dtype=np.int64)
    audit = {"spectral_bands_eV": bands, "n_electrons": 4}
    accumulate_spectral_mass(audit, e, a, w, ids)
    scores = np.asarray(_to_cpu(audit["electron_spectral_mass"]))
    assert scores.shape == (len(bands), 4)
    np.testing.assert_array_equal(scores[:, [1, 3]], 0.0)
    for row, (lo, hi) in zip(scores, bands, strict=True):
        for primary in (0, 2):
            keep = ids == primary
            expected = float(_to_cpu(sincsq_band_mass(a[keep], e[keep], w[keep], lo, hi)))
            assert row[primary] == pytest.approx(expected, rel=2e-6)
    accumulate_spectral_mass(audit, e, a, w, ids)
    np.testing.assert_allclose(_to_cpu(audit["electron_spectral_mass"]), 2 * scores)


def test_detector_response_uncertainty_uses_primary_covariance():
    from pyrite.montecarlo.runner._spectral_measure import SpectralMeasurement

    true_bands = ((100.0, 200.0), (200.0, 300.0))
    measured_bands = ((50.0, 250.0),)
    response = ((0.5, 0.25),)
    policy = _settings(
        spectral_bands_eV=true_bands,
        spectral_measured_bands_eV=measured_bands,
        spectral_response=response,
    )
    primary = np.tile([0.0, 1.0, 4.0, 9.0], 25)
    masses = np.stack((primary, 2 * primary))
    spectral = SpectralMeasurement(true_bands, measured_bands, response)

    def measure(start, stop, block):
        values = {"cxr": np.ones(stop - start)}
        spectral.read({"electron_spectral_mass": masses[:, start:stop]}, values, stop - start)
        return values

    monitor = StoppingMonitor(policy, measure)
    monitor.on_block(0, primary.size, {})
    assert monitor.should_stop(primary.size)
    record = monitor.record()
    n = record["realized_electrons"]
    (row,) = record["spectral_uncertainty"]["measured_energy"]["bands"]
    assert row["band_eV"] == [50.0, 250.0]
    assert row["n_electrons"] == n
    assert row["mean"] == pytest.approx(primary[:n].mean())
    assert row["standard_error"] == pytest.approx(primary[:n].std(ddof=1) / np.sqrt(n))
    assert Precision.from_dict(record["precision"]) == policy
    assert sampling_model(policy) == "decision-points-spectral-response-v1"


def test_detector_response_rejects_overlapping_true_bands():
    with pytest.raises(ValueError, match="non-overlapping"):
        _settings(
            spectral_bands_eV=((100.0, 201.0), (200.0, 300.0)),
            spectral_measured_bands_eV=((50.0, 250.0),),
            spectral_response=((0.5, 0.25),),
        )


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
    from tests.helpers.runner import replay_thickness_ang
    from tests.montecarlo.runner.test_fiber_adaptive_1503 import _case, _precision

    monkeypatch.setattr(cxr_grid, "_cached_policy_grid", lambda key: None)
    monkeypatch.setattr(cxr_grid, "store_coordinates", lambda key, record: None)
    bands = ((500.0, 1000.0), (1000.0, 1500.0))
    # Keep both live bands on the automatic grid, with independent brem stopping.
    case = _case(
        _precision(spectral_bands_eV=bands),
        history=True,
        joint=True,
        auto_grid=True,
        thickness_ang=replay_thickness_ang(5000.0, interpreted=500.0),
    )
    result = run_case_streamed(case, 7, transport_core="per-electron")
    stats = result["adaptive_sampling"]
    assert stats["stop_reason"] == "converged"
    assert stats["realized_electrons_brem"] < stats["realized_electrons"]
    for i, band in enumerate(bands):
        status = stats["statistics"][f"cxr_band_{i:02d}"]
        assert status["band_eV"] == list(band)
        assert status["mean"] > 0.0
        assert status["n_electrons"] == stats["realized_electrons"]
    brem = stats["statistics"]["brem"]
    assert brem["mean"] > 0.0
    assert brem["n_electrons"] == stats["realized_electrons_brem"]
