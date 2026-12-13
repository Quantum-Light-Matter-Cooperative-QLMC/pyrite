"""CPU single-slab escape specialization. Validation: segment-escape-average"""

from unittest.mock import Mock

import numpy as np
import pytest

from pyrite.montecarlo.geometry import first_prism_exit
from pyrite.montecarlo.groove import blazed_groove_spec
from pyrite.montecarlo.spectrum import segment_escape as escape


@pytest.mark.parametrize("real", [np.float32, np.float64])
def test_cpu_box_piece_parity(monkeypatch, real):
    """The custom prism callback forces the original NumPy path as the control."""
    rng = np.random.default_rng(2037)
    mid = rng.uniform([-2.1, -2.1, -0.1], [2.1, 2.1, 4.1], size=(256, 3))
    velocity = rng.normal(size=mid.shape)
    velocity /= np.linalg.norm(velocity, axis=1, keepdims=True)
    length = rng.uniform(0, 3, size=len(mid))
    # Corner tie, zero length, grazing side exit, and cuts on either side
    # of the 1e-12 retained-piece threshold for n=(1,0,1).
    mid[:5] = [[0, 0, 2], [1, 0, 2], [2, 0, 2], [0, 0, 2.5 - 5e-13], [0, 0, 2.5 - 2e-12]]
    velocity[:5] = [[1, 0, -1], [1, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]]
    length[:5] = [1, 0, 1, 1, 1]
    segments = dict(
        r_mid=mid,
        v_hat=velocity,
        L_ang=length,
        crystal_width_ang=4.0,
        crystal_height_ang=4.0,
        thickness_ang=4.0,
    )
    monkeypatch.setattr(escape, "REAL", real)
    monkeypatch.setattr(escape, "_CPU_BOX_MIN_ROWS", 0)
    fused = Mock(wraps=escape.cpu_box_escape)
    monkeypatch.setattr(escape, "cpu_box_escape", fused)
    for direction in ((1, 1, 1), (1, 0, 1), (-0.5, 0.31, -0.9), (1e-13, 1, -0.51), (0, 0, -1)):
        ray = np.asarray(direction) / np.linalg.norm(direction)
        for index in (np.arange(255, -1, -1), np.array([], dtype=int)):
            reference = escape.segment_escape_paths(
                dict(segments, _cxr_prism_exit=first_prism_exit), index, ray
            )
            actual = escape.segment_escape_paths(segments, index, ray)
            for got, expected in zip(actual, reference, strict=True):
                assert got.shape == expected.shape
                assert got.dtype == expected.dtype
                assert got.tobytes() == expected.tobytes()
    assert fused.call_count == 10


def test_cpu_box_fallbacks(monkeypatch):
    monkeypatch.setattr(escape, "_CPU_BOX_MIN_ROWS", 0)
    fused = Mock(side_effect=AssertionError("unexpected CPU specialization"))
    monkeypatch.setattr(escape, "cpu_box_escape", fused)
    slab = dict(r_mid=[[0, 0, 200]], v_hat=[[1, 0, 0]], L_ang=[2], thickness_ang=1000)
    box = dict(slab, crystal_width_ang=100.0, crystal_height_ang=100.0)
    layers = [(0.0, 500.0, None), (500.0, 1000.0, None)]
    groove = blazed_groove_spec(100.0, np.pi / 2.0, np.pi / 4.0, np.pi)
    ray = np.array([np.cos(np.pi / 4), 0.0, -np.sin(np.pi / 4)])
    for data, kwargs in ((slab, {}), (box, {"layers": layers}), (box, {"groove": groove})):
        _, fraction, _, _ = escape.segment_escape_paths(data, np.arange(1), ray, **kwargs)
        assert fraction.sum() == pytest.approx(1.0)
