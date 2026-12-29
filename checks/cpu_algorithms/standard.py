"""Measure the two production work reductions against the earlier full spans.

Keep all transport, stopping and scoring in PyRITE. Only the baseline disables
the first-block and band limits. Observe the trial limits without reimplementing
the eligibility policy or changing any measurements.
"""

from contextlib import contextmanager
from unittest.mock import patch

from pyrite.montecarlo.runner import stream_sizing
from pyrite.montecarlo.spectrum import _brem_cpu_fused as fused


class Standard:
    def __init__(self):
        self.requests = []
        self.windows = []

    @contextmanager
    def scope(self, arm):
        first_stop = stream_sizing._first_stop
        band_window = fused._band_window

        def stop(settings, floor):
            if arm == "base":
                return floor
            actual = first_stop(settings, floor)
            self.requests.append((min(floor, settings.max_histories), actual))
            return actual

        def band(q, first):
            if arm == "base":
                return first, q.size
            left, right = band_window(q, first)
            self.windows.append((q.size, left, right))
            return left, right

        with (
            patch.object(stream_sizing, "_first_stop", stop),
            patch.object(fused, "_band_window", band),
        ):
            yield

    def work(self):
        return {"first_blocks": self.requests, "band_windows": self.windows}
