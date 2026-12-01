"""Exact-zero support is covered and selection-only."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyrite.montecarlo.spectrum._selection_zero_share import (
    selection_share_scope,
    zero_share_spectrum,
    zero_share_trial,
)


def _call(*, ddcs=None, covered=True, length=None, band=None, plasma=0.0, path=None, xp=np):
    energy = np.array([10.0, 20.0])
    length = np.ones(2) if length is None else length
    path = np.ones((2, 1)) if path is None else path
    grid = np.array([100.0, 1000.0])
    ddcs = np.zeros((4, 3, 4)) if ddcs is None else ddcs
    table = SimpleNamespace(
        scaled_ddcs_mb_sr=ddcs,
        minimum_incident_energy_keV=1.0,
        maximum_incident_energy_keV=100.0,
    )
    staged = {
        "C": SimpleNamespace(
            table=table,
            array_module=np,
            log_incident_energy=np.log([1.0, 5.0, 50.0, 100.0]),
        )
    }
    return zero_share_spectrum(
        [("C", 0.1)],
        staged,
        {"C": covered},
        rows=(energy, length, np.ones(2), path, path),
        photons=(grid, np.ones(2), []),
        options=("bremslib", plasma, band, None, 2, None),
        xp=xp,
    )


def test_gpu_selection_default_and_override(monkeypatch):
    gpu = SimpleNamespace(
        __name__="cupy",
        **{
            name: getattr(np, name)
            for name in ("stack", "all", "isfinite", "abs", "zeros", "float64")
        },
    )
    monkeypatch.delenv("PYRITE_BREM_ZERO_SHARE", raising=False)
    assert _call(xp=gpu) is None
    with selection_share_scope(True):
        np.testing.assert_array_equal(_call(xp=gpu), np.zeros(2))
        monkeypatch.setenv("PYRITE_BREM_ZERO_SHARE", "0")
        assert _call(xp=gpu) is None


def test_scope_and_exact_zero():
    assert _call() is None
    with zero_share_trial() as stats:
        assert _call() is None
        with selection_share_scope(True):
            np.testing.assert_array_equal(_call(), np.zeros(2))
        assert _call() is None
    assert stats == {
        "outside_share_scope": 2,
        "support:C:all_zero:nonzero=0": 1,
        "zero_support": 1,
    }


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"covered": False}, "uncovered:C"),
        ({"ddcs": np.ones((4, 3, 4))}, "nonzero_support"),
        ({"length": np.array([1.0, np.nan])}, "unsafe_arrays"),
        ({"band": np.ones(2)}, "unsupported_estimator"),
        ({"plasma": float("nan")}, "unsafe_plasma"),
        ({"path": -np.ones((2, 1))}, "unsafe_optical_depth"),
    ],
)
def test_refuse_without_changing_original_route(kwargs, reason):
    with zero_share_trial() as stats, selection_share_scope(True):
        assert _call(**kwargs) is None
    assert stats[reason] == 1
    assert "zero_support" not in stats


def test_incident_support_includes_both_bracket_nodes():
    ddcs = np.zeros((4, 3, 4))
    ddcs[0] = 1.0
    ddcs[3] = 1.0
    with zero_share_trial() as stats, selection_share_scope(True):
        np.testing.assert_array_equal(_call(ddcs=ddcs, plasma=20.0), np.zeros(2))
        ddcs[2, 0, 0] = np.finfo(float).tiny
        assert _call(ddcs=ddcs, plasma=20.0) is None
    assert stats["support:C:rows_1_2:nonzero=0"] == 1
    assert stats["support:C:rows_1_2:nonzero=1"] == 1
    assert stats["zero_support"] == 1
    assert stats["nonzero_support"] == 1


@pytest.mark.parametrize(
    ("model", "tabled_only", "expected"),
    [
        (None, True, "zero_support"),
        ("bremslib-soft-hard", True, "zero_support"),
        ("bremslib-soft-hard", False, "outside_share_scope"),
        ("unsupported", True, "outside_share_scope"),
    ],
)
def test_selection_block_admits_coupled_share_only(monkeypatch, model, tabled_only, expected):
    from pyrite.montecarlo.runner import emission, lattice_share

    def density(*args, **kwargs):
        result = _call(plasma=20.0 if model is not None else 0.0)
        return np.ones(2) if result is None else result

    monkeypatch.setattr(emission, "_layer_brem_from_segments", density)
    with zero_share_trial() as stats:
        value = lattice_share._block_yield(
            np.ones(2),
            np.ones(2),
            {"radiative_model": model},
            None,
            None,
            None,
            {},
            tabled_only,
            None,
            2,
            {"Ne": 2},
        )
    assert stats[expected] == 1
    assert value == (0.0 if expected == "zero_support" else 2.0)


def test_coupled_partition_validation_precedes_shortcut(monkeypatch):
    from pyrite.montecarlo.spectrum import brem_events

    table = SimpleNamespace(atomic_number=6, key="base", digest="digest")
    rows = {
        "radiative": {
            "model": "bremslib-soft-hard",
            "cutoff_eV": 100.0,
            "bremslib_tables": (("C", 6, "base", "digest"),),
        }
    }

    def score(*args, **kwargs):
        return _call(plasma=kwargs["dielectric_plasma_eV"])

    monkeypatch.setattr(brem_events, "mc_brem_spectrum", score)
    with zero_share_trial() as stats, selection_share_scope(True):
        with pytest.raises(ValueError, match="spectrum cutoff must match"):
            brem_events.mc_coupled_brem_spectrum(
                rows, np.ones(2), cutoff_eV=200.0, bremslib_tables={"C": table}
            )
        assert not stats
        np.testing.assert_array_equal(
            brem_events.mc_coupled_brem_spectrum(
                rows, np.ones(2), cutoff_eV=100.0, bremslib_tables={"C": table}
            ),
            np.zeros(2),
        )
    assert stats["zero_support"] == 1


def test_nonzero_support_refuses_before_geometry_checks(monkeypatch):
    from pyrite.montecarlo.spectrum import _selection_zero_share as shortcut

    def unexpected(*args, **kwargs):
        pytest.fail("nonzero share must not need geometry admission")

    monkeypatch.setattr(shortcut, "_domain_refusal", unexpected)
    with zero_share_trial() as stats, selection_share_scope(True):
        assert _call(ddcs=np.ones((4, 3, 4))) is None
    assert stats["nonzero_support"] == 1
