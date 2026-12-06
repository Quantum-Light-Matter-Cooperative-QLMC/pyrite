"""Forced CPU peak finder for qualification of the result-metrics call sites."""

import numpy as np
from scipy.signal import peak_widths

from .._native_cpu import load_native_cpu


class FerritePeaks:
    """Match the two SciPy calls made by metrics using the installed Ferrite wheel."""

    def __init__(self):
        native = load_native_cpu(force=True)
        assert native is not None
        if not all(
            callable(getattr(native, name, None))
            for name in ("results_find_peaks", "results_peak_width")
        ):
            raise RuntimeError(
                "Peak qualification requires a pyrite-ferrite wheel with peak kernels."
            )
        self._find = native.results_find_peaks
        self._width = native.results_peak_width
        self.fused = self._calibrate_width()

    def _calibrate_width(self):
        # Separate rounding gives a contour height of one subnormal unit.
        # Fused rounding gives two. Match the installed SciPy build once.
        tiny = np.finfo(np.float64).smallest_subnormal
        spec = np.array([0.0, 3 * tiny, 0.0])
        expected = peak_widths(spec, [1])
        for fused in (False, True):
            if np.array_equal(self._width(spec, 1, fused=fused), expected):
                return fused
        raise RuntimeError("Cannot reproduce peak contour rounding from the installed SciPy.")

    def find_peaks(self, spec, *, prominence, width, height=None):
        if width != 0:
            raise ValueError("Peak qualification requires a width floor of zero.")
        spec = np.require(spec, dtype=np.float64, requirements=("C", "A"))
        return self._find(spec, prominence, height, fused=self.fused)

    def peak_widths(self, spec, peaks, *, rel_height):
        if rel_height != 0.5:
            raise ValueError("Peak qualification requires a relative height of 0.5.")
        (peak,) = peaks
        spec = np.require(spec, dtype=np.float64, requirements=("C", "A"))
        return self._width(spec, peak, fused=self.fused)
