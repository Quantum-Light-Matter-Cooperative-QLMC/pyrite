"""Backend selection for the continuum numerical kernels."""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite import _continuum_grid as grid
from pyrite import _native
from pyrite.montecarlo.spectrum import cxr_seeds
from tests.helpers.native_parity import assert_same_bits

_BASELINE = np.array([20.0, 150.0, 300.0, 900.0])
_MARKS = [grid.RefinementMark(grid.EDGE_KIND, "edge", (290.0, 310.0), 280.0, 320.0, 5.0)]


def _assert_result(actual, expected):
    assert type(actual) is type(expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        assert actual.flags.c_contiguous == expected.flags.c_contiguous
        assert_same_bits(actual, expected)
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            _assert_result(a, e)
    elif isinstance(expected, (float, np.float64)):
        assert_same_bits(actual, expected)
    else:
        assert actual == expected


@pytest.mark.parametrize(
    ("twin", "call"),
    [
        ("exp_series", lambda: grid._exp_series(0.01)),
        (
            "deterministic_geometric_nodes",
            lambda: grid._deterministic_geometric_nodes(12.0, 800.0, 1.1),
        ),
        ("geometric_continuum_grid", lambda: grid.geometric_continuum_grid("hopg", 900, 27)),
        ("baseline_log_step", lambda: grid._baseline_log_step(_BASELINE)),
        ("join_overlapping_pairs", lambda: grid._join_overlapping_pairs(_MARKS, 20.0, 900.0)),
        ("split_mark_nodes", lambda: grid._split_mark_nodes(_MARKS, 20.0, 900.0)),
        (
            "strictly_inside_pairs",
            lambda: grid._strictly_inside_pairs(_BASELINE, np.array([[200.0, 400.0]])),
        ),
        ("refine_continuum_nodes", lambda: grid.refine_continuum_nodes(_BASELINE[::2], _MARKS)),
        (
            "refine_baseline",
            lambda: grid._refine_baseline(
                "hopg", _BASELINE, 0.15, endpoint_eV=350.0, path_elements=()
            ),
        ),
        (
            "refined_continuum_grid",
            lambda: grid.refined_continuum_grid(
                "hopg", 900, 27, endpoint_eV=800.0, return_summary=True
            ),
        ),
        (
            "automatic_continuum_grid",
            lambda: grid.automatic_continuum_grid("hopg", 800, log_step=0.01),
        ),
    ],
)
def test_continuum_selector(monkeypatch, twin, call):
    monkeypatch.setattr(
        cxr_seeds, "absorption_edge_brackets", lambda *a, **k: ([], {"skipped": []})
    )
    name = f"grids_{twin}"
    spy = Mock(wraps=getattr(_native, name))
    monkeypatch.setattr(_native, name, spy)
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "numba")
    expected = call()
    spy.assert_not_called()
    monkeypatch.setenv("PYRITE_KERNEL_BACKEND", "rust")
    actual = call()
    spy.assert_called_once()
    _assert_result(actual, expected)
