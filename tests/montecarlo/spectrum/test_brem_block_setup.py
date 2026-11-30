"""Sweep-local reuse never changes the underlying source population."""

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._brem_block_setup import (
    brem_block_scope,
    brem_setup_override,
    cached_brem_setup,
    prepare_brem_rows,
    timed_brem_setup,
)


def test_cache_is_opt_in_and_scoped():
    def evaluate(value):
        return value.copy()

    first = np.arange(3)
    second = np.arange(4)
    with brem_block_scope():
        assert cached_brem_setup("rows", evaluate, first) is not cached_brem_setup(
            "rows", evaluate, first
        )
    with brem_setup_override() as stats:
        with brem_block_scope():
            a = cached_brem_setup("rows", evaluate, first)
            assert cached_brem_setup("rows", evaluate, first) is a
            with brem_block_scope():
                np.testing.assert_array_equal(cached_brem_setup("rows", evaluate, second), second)
            assert cached_brem_setup("rows", evaluate, first) is a
        with brem_block_scope():
            np.testing.assert_array_equal(cached_brem_setup("rows", evaluate, second), second)
        assert cached_brem_setup("rows", evaluate, second) is not second
    assert stats.calls == {"rows": 4}
    assert stats.hits == {"rows": 2}


def test_failure_cannot_leave_cached_rows_for_retry():
    def fail():
        raise RuntimeError("retry")

    with brem_setup_override() as stats:
        with pytest.raises(RuntimeError, match="retry"), brem_block_scope():
            cached_brem_setup("rows", fail)
        with brem_block_scope():
            assert cached_brem_setup("rows", int, 2) == 2
    assert stats.calls == {"rows": 2}
    assert not stats.hits


def test_timing_control_has_no_cache():
    calls = []
    with brem_setup_override(reuse=False, synchronize=lambda: calls.append("sync")) as stats:
        with brem_block_scope():
            assert cached_brem_setup("coverage", int, 1) == 1
            assert cached_brem_setup("coverage", int, 2) == 2
            assert timed_brem_setup("screen", int, 3) == 3
    assert calls == ["sync"] * 6
    assert stats.calls == {"coverage": 2, "screen": 1}
    assert set(stats.seconds) == {"coverage", "screen"}
    assert not stats.hits


@pytest.mark.parametrize("representative", [False, True])
def test_prepare_rows_preserves_ids_and_energy(representative):
    rows = {
        "elec_id": np.array([0, 2, 1, 0]),
        "L_ang": np.arange(4, dtype=float),
        "E_keV": np.arange(4, dtype=float) + 10,
    }
    if representative:
        rows["E_repr_keV"] = rows["E_keV"] + 0.5
    ids, index, length, energy = prepare_brem_rows(rows, 2, xp=np, real=np.float64)
    np.testing.assert_array_equal(ids, rows["elec_id"])
    np.testing.assert_array_equal(index, [0, 2, 3])
    np.testing.assert_array_equal(length, rows["L_ang"][index])
    np.testing.assert_array_equal(energy, rows["E_keV"][index] + (0.5 if representative else 0))


def test_single_layer_optical_depth_matches_matrix_product():
    from pyrite.montecarlo.spectrum._escape_pruning import _piece_depth_lower

    rng = np.random.default_rng(19)
    start = rng.uniform(0, 100, size=(256, 1))
    end = rng.uniform(0, 100, size=(256, 1))
    minimum = np.array([0.17])
    np.testing.assert_array_equal(
        _piece_depth_lower(start, end, minimum, np), np.minimum(start @ minimum, end @ minimum)
    )


def test_actual_blocked_spectrum_reuses_geometry(monkeypatch):
    pytest.importorskip("endf_parserpy")
    pytest.importorskip("xraydb")
    from pyrite._backend import REAL, xp
    from pyrite.montecarlo.spectrum import brem
    from pyrite.montecarlo.spectrum._escape_pruning import escape_pruning_override

    def mu(_composition, energy):
        return xp.where(energy < 3000, REAL(1.0), REAL(0.001))

    monkeypatch.setattr(brem, "_mu_total_inv_ang", mu)
    segments = {
        "r_mid": np.array([[0.0, 0.0, 100.0], [0.0, 0.0, 1.0]]),
        "v_hat": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        "L_ang": np.ones(2),
        "E_keV": np.array([30.0, 30.0]),
        "elec_id": np.array([0, 1]),
        "layer": np.zeros(2, dtype=int),
        "Ne": 2,
        "thickness_ang": 200.0,
    }
    grid = np.array([1000.0, 2000.0, 4000.0, 5000.0])
    options = dict(
        composition=[("C", 0.1)],
        cross_section_model="bethe-heitler",
        n_hat=np.array([0.0, 0.0, -1.0]),
        photon_block=2,
    )
    reference = brem.mc_brem_spectrum(segments, grid, **options)
    with brem_setup_override() as stats:
        cached = brem.mc_brem_spectrum(segments, grid, **options)
    np.testing.assert_array_equal(cached, reference)
    assert stats.calls["geometry"] == stats.hits["geometry"] == 1
    with escape_pruning_override(1e-8) as unpruned_setup:
        uncached = brem.mc_brem_spectrum(segments, grid, **options)
    with escape_pruning_override(1e-8) as cached_setup, brem_setup_override() as stats:
        candidate = brem.mc_brem_spectrum(segments, grid, **options)
    np.testing.assert_array_equal(candidate, uncached)
    np.testing.assert_allclose(candidate, reference, rtol=1e-6, atol=0.0)
    assert cached_setup.counts == unpruned_setup.counts
    assert stats.hits["coverage"] == 1
