"""CPU scheduling and monitor-only experiments on retained histories.

The admissible counts come from the existing policy. Keep the original
transport and all production decisions, including any subsequent replay.
"""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from pyrite.montecarlo.runner import block_transport
from pyrite.montecarlo.runner.adaptive import decision_points
from pyrite.montecarlo.runner.stream_sizing import HOST_MIN_CHUNK
from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused

_original_stop = block_transport._chunk_stop
_original_band = fused._band_rows


def first_decision(settings):
    """Earliest possible stop on the ordinary stability grid. Exclude pilots."""
    if settings.pilot_histories is not None:
        return None
    points = decision_points(
        settings.min_histories, settings.max_histories, settings.decision_growth
    )
    for i, count in enumerate(points):
        if i >= settings.stability_checks and count >= settings.min_effective_histories:
            return count
    return settings.max_histories


class Standard:
    """Apply the two structural overrides for the duration of one benchmark arm."""

    def __init__(self):
        self.requests = []
        self.windows = []

    def stop(self, plan, consume, start, point, limit, *, monitor=None, cap_brem_prefix=False):
        end = _original_stop(
            plan, consume, start, point, limit, monitor=monitor, cap_brem_prefix=cap_brem_prefix
        )
        if (
            start != 0
            or consume is not None
            or plan.block_limit is not None
            or plan.floor != HOST_MIN_CHUNK
            or not hasattr(monitor, "settings")
            or getattr(monitor, "replayed_transport", False)
        ):
            return end
        # Independent sampling can freeze the continuum first. This hint
        # must never expand the limit already enforced by the driver.
        active = getattr(monitor, "brem", monitor)
        target = first_decision(active.settings)
        if target is None:
            return end
        actual = min(end, target)
        self.requests.append((end, actual))
        return actual

    def band(self, rows, w, q, E, m, t, out, ordered, first):
        if not ordered or not np.isfinite(q).all():
            return _original_band(rows, w, q, E, m, t, out, ordered, first)
        if not q.size or (first < len(q) and q[first] != 0.0 and q[-1] != 0.0):
            return _original_band(rows, w, q, E, m, t, out, ordered, first)
        # Preserve interpolation endpoints and all interior zeros in order.
        indices = np.flatnonzero(q)
        if not len(indices):
            return None
        left = max(first, int(indices[0]))
        right = int(indices[-1]) + 1
        self.windows.append((w.shape[1], len(q), left, right))
        if left >= right:
            return None
        return _original_band(rows, w, q[:right], E[:right], m[:, :right], t, out, ordered, left)

    @contextmanager
    def active(self):
        with (
            patch.object(block_transport, "_chunk_stop", self.stop),
            patch.object(fused, "_band_rows", self.band),
        ):
            yield

    def work(self):
        return {"first_blocks": self.requests, "band_windows": self.windows}
