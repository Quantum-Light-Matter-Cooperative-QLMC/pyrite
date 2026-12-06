"""Qualify mark merging through the installed optional CPU extension."""

import os
from importlib import import_module
from importlib.machinery import ExtensionFileLoader
from pathlib import Path

import numpy as np
import pytest

from pyrite._continuum_grid import EDGE_KIND, RefinementMark, refine_continuum_nodes
from pyrite._energy_grid_encoding import encode_energy_grid
from pyrite._native_cpu import load_native_cpu


@pytest.fixture(scope="module")
def native_refine():
    forced = os.environ.get("PYRITE_FERRITE_CONTINUUM_GRID") == "1"
    if not forced:
        pytest.importorskip("_pyrite_ferrite")
    native = load_native_cpu(force=True)
    assert native is not None
    kernel = native.continuum_refine_nodes
    compiled = import_module(kernel.__module__)
    assert isinstance(compiled.__spec__.loader, ExtensionFileLoader)
    if forced:
        site = Path(os.environ["PYTHONPATH"]).resolve()
        assert Path(compiled.__file__).resolve().is_relative_to(site)
    return kernel


def _mark(label, anchors, spacing, *, window=(0.0, 0.0), centred=False):
    return RefinementMark(EDGE_KIND, label, anchors, *window, spacing, centred)


@pytest.mark.parametrize(
    ("baseline", "marks", "joined", "split"),
    [
        pytest.param(np.arange(8.0), [], 0, None, id="no-marks-uniform"),
        pytest.param(
            [100.0, 150.0, 200.0],
            [_mark("out", (80.0, 100.0), 20.0), _mark("out", (200.0, 220.0), 20.0)],
            0,
            None,
            id="outside-including-endpoints",
        ),
        pytest.param(
            np.linspace(2100.0, 2300.0, 41),
            [
                _mark("gold", (2207.633, 2212.367), 4.734, centred=True),
                _mark("platinum", (2203.194, 2208.806), 5.612, centred=True),
                _mark("shared", (2203.294, 2208.906), 5.612, centred=True),
                _mark("third", (2211.0, 2217.0), 6.0, centred=True),
            ],
            4,
            [],
            id="centred-chain-and-shared-feature",
        ),
        pytest.param(
            np.arange(0.0, 22.0),
            [
                _mark("z", (7.0, 13.0), 2.5),
                _mark("a", (5.0, 9.0), 2.75),
                _mark("middle", (11.0, 15.0), 2.125),
            ],
            0,
            ["z", "a", "middle"],
            id="non-centred-splits-in-input-order",
        ),
        pytest.param(
            np.arange(0.0, 22.0),
            [
                _mark("coarse", (5.0, 8.0), 3.0, window=(2.0, 14.0)),
                _mark("fine", (10.6, 11.4), 0.8),
                _mark("clipped", (-0.5, 0.5), 1.25, window=(-2.0, 2.0)),
                _mark("ceiling", (20.5, 21.5), 1.25),
            ],
            0,
            [],
            id="samples-inside-pair-and-clipped-marks",
        ),
        pytest.param(
            np.arange(44.0)[::2],
            [
                _mark("at-guard", (5.0,), 2.0),
                _mark("inside-guard", (9.0,), 2.5),
                _mark("finer-shared", (9.0,), 1.5),
                _mark("nextafter-inside", (float(np.nextafter(16.0, 18.0)),), 4.0),
            ],
            0,
            [],
            id="strict-replacement-and-finest-guard-strided",
        ),
        pytest.param(
            [-2.0, -0.0, 2.0, 9.0],
            [_mark("signed-zero", (0.0,), 0.0), _mark("sample", (3.0,), 0.17, window=(3.0, 4.0))],
            0,
            [],
            id="zero-spacing-and-nonbinary-sample-lattice",
        ),
    ],
)
def test_refinement_bytes_and_summary(native_refine, baseline, marks, joined, split):
    baseline = np.asarray(baseline, dtype=np.float64)
    expected, reference_summary = refine_continuum_nodes(baseline, marks)
    actual, summary = native_refine(baseline, marks)
    assert actual.dtype == expected.dtype == np.float64
    assert actual.flags.c_contiguous
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()
    assert actual[[0, -1]].tobytes() == baseline[[0, -1]].tobytes()
    assert list(summary) == list(reference_summary)
    assert summary == reference_summary
    if split is None:
        assert summary == {"baseline_nodes": baseline.size, "added_nodes": 0}
        assert not np.shares_memory(actual, baseline)
    else:
        assert summary["joined_anchor_pairs"] == joined
        assert summary["split_anchor_pairs"] == split

    encoded = encode_energy_grid(actual)
    reference = encode_energy_grid(expected)
    assert type(encoded) is type(reference)
    assert np.asarray(encoded).tobytes() == np.asarray(reference).tobytes()


@pytest.mark.parametrize(
    "baseline",
    [
        np.array(1.0),
        np.array([[1.0, 2.0]]),
        np.array([]),
        np.array([1.0]),
        np.array([1.0, 1.0]),
        np.array([2.0, 1.0]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ],
)
def test_invalid_baseline_reports_reference_error(native_refine, baseline):
    with pytest.raises(ValueError, match=r"^baseline ") as reference:
        refine_continuum_nodes(baseline, [])
    with pytest.raises(ValueError, match=r"^baseline ") as native:
        native_refine(baseline, [])
    assert str(native.value) == str(reference.value)
