"""Concurrent host CXR line construction and background flushes are bitwise (#1970).

History-roll rows built on a thread pool and committed in order, with every
full host queue reduced in the background, must reproduce the sequential,
synchronous spectrum exactly.
"""

import numpy as np
import pytest

from pyrite.montecarlo import runner
from pyrite.montecarlo.spectrum.cxr import _bin_queue, _fiber_history
from pyrite.montecarlo.spectrum.cxr._bin_quadrature import bin_reduction_override
from tests.helpers.numba_layer import require_concurrent_numba_launches
from tests.helpers.runner import replay_thickness_ang

from ..runner.test_fiber_history_replay_1527 import SPECTRA, _case


@pytest.mark.parametrize("joint", [False, True])
def test_parallel_rows_and_background_flushes_match_sequential(monkeypatch, joint):
    require_concurrent_numba_launches()
    case = _case(8, 4, joint=joint, thickness_ang=replay_thickness_ang(5000.0, interpreted=500.0))
    tp = runner._transport_case(case, transport_core="per-electron")
    ordered = []
    real_map = _fiber_history._ordered_map

    def counted(build, items, commit, workers):
        ordered.append(workers)
        return real_map(build, items, commit, workers)

    monkeypatch.setattr(_fiber_history, "_ordered_map", counted)
    flushes = []
    real_reduce = _bin_queue._reduce_pending

    def background(*args):
        flushes.append(1)
        return real_reduce(*args)

    monkeypatch.setattr(_bin_queue, "_reduce_pending", background)

    def spectrum(concurrent):
        monkeypatch.setattr(_fiber_history, "history_row_workers", lambda: 3 if concurrent else 1)
        monkeypatch.setattr(_bin_queue, "_overlap_applies", lambda: concurrent)
        # A small queue forces several flushes per spectrum call.
        with bin_reduction_override("fourier", flush_lines=64):
            return runner._spectrum_case(case, tp)

    reference = spectrum(False)
    assert not ordered and not flushes
    actual = spectrum(True)
    assert ordered and set(ordered) == {3}
    assert len(flushes) >= 2
    assert np.max(reference["spec"]) > 0
    for key in SPECTRA:
        assert np.array_equal(actual[key], reference[key]), key
