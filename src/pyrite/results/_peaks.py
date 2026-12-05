"""Backend dispatch for the peak-finding paths used by result metrics.

SciPy imports stay function-local: ``scipy.signal`` costs a quarter second to
import, which a routed call never needs.
"""

import numpy as np

from .._util.kernel_backend import native_rounding_verified

_WIDTH_SITE = "scipy_peak_width"


def find_peaks_props(spec, floor, *, filter_height):
    """Find peaks with the metrics' scalar height and prominence conditions."""
    height = floor if filter_height else None
    if type(floor) in (float, np.float64) and native_rounding_verified(_WIDTH_SITE):
        from pyrite import _native

        return _native.results_find_peaks(np.require(spec, requirements=("C", "A")), floor, height)
    from scipy.signal import find_peaks

    return find_peaks(spec, height=height, prominence=floor, width=0)


def peak_width_at(spec, index):
    """Measure a single half-prominence width, including argmax fallbacks."""
    if native_rounding_verified(_WIDTH_SITE):
        from pyrite import _native

        return _native.results_peak_width(np.require(spec, requirements=("C", "A")), index)
    from scipy.signal import peak_widths

    return peak_widths(spec, [index], rel_height=0.5)
