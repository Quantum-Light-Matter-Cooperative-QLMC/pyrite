"""Exact staged BremsLib interpolation shared by CuPy spectrum and band kernels."""

from functools import cache
from types import FunctionType

import numpy as np

from ..._bremslib_table import STAGED_RATIO_COUNT
from .._cupy_jit import jit

F32_ZERO = np.float32(0.0)
F32_ONE = np.float32(1.0)
U32_ZERO = np.uint32(0)
U32_ONE = np.uint32(1)
U32_TWO = np.uint32(2)
U32_LAST_INNER_NODE = np.uint32(STAGED_RATIO_COUNT - 2)
U32_RATIO_COUNT = np.uint32(STAGED_RATIO_COUNT)


@jit.rawkernel(device=True)
def _bremslib_scaled_scalar(reduced, top, line_id, values, nominal_ratio):
    """Interpolate one staged BremsLib row (``STAGED_RATIO_COUNT`` nodes) in ``k/T``.

    Validation: bremslib-angular-model
    """
    lower = U32_ZERO
    while lower < U32_LAST_INNER_NODE and reduced >= nominal_ratio[lower + U32_ONE]:
        lower += U32_ONE
    lower_reduced_energy = nominal_ratio[lower]
    if lower == U32_LAST_INNER_NODE:
        upper_reduced_energy = top
    else:
        upper_reduced_energy = nominal_ratio[lower + U32_ONE]
    fraction = (reduced - lower_reduced_energy) / (upper_reduced_energy - lower_reduced_energy)
    if fraction < F32_ZERO:
        fraction = F32_ZERO
    elif fraction > F32_ONE:
        fraction = F32_ONE
    offset = line_id * U32_RATIO_COUNT + lower
    lower_scaled_sdcs = values[offset]
    upper_scaled_sdcs = values[offset + U32_ONE]
    return lower_scaled_sdcs + fraction * (upper_scaled_sdcs - lower_scaled_sdcs)


# Exact 256-bucket bracket lookup on the packed source route, on HIP only
# (#2054: 1.06-1.10x scoring over the shared search on the Radeon 8060S;
# #1888: 0.85-1.01x on CUDA). ``_interval_lut`` declines grids where a bucket
# holds more than one interior knot.
_INTERVAL_LUT = False
_FIXED_STEPS = False
_LUT_BUCKETS = 256
_F32_LUT_SCALE = np.float32(_LUT_BUCKETS)
_U32_LUT_LAST = np.uint32(_LUT_BUCKETS - 1)


def _scaled_pair_body(
    reduced,
    lower_top,
    upper_top,
    line_id,
    lower_values,
    upper_values,
    nominal_ratio,
    incident_mix,
    interval_lut,
):
    """Blend incident rows with one exact bracket and shared ordinary fraction.

    Both rows use the same nominal knots. Only their last upper edges differ;
    keep those two tip fractions and the original interpolation order.
    Validation: bremslib-angular-model
    """
    if _INTERVAL_LUT:
        # Same comparison as the search; each bucket holds <= 1 interior knot.
        bucket = np.uint32(reduced * _F32_LUT_SCALE)
        if bucket > _U32_LUT_LAST:
            bucket = _U32_LUT_LAST
        lower = np.uint32(interval_lut[bucket])
        if lower < U32_LAST_INNER_NODE and reduced >= nominal_ratio[lower + U32_ONE]:
            lower += U32_ONE
    elif _FIXED_STEPS:
        # The ordinary spectrum has 16 interior knots. Search 0..15 in
        # four fixed steps, then check the final interval separately.
        # Equality goes to the right even where the FP32 cast merged knots.
        lower = U32_ZERO
        step = U32_LAST_INNER_NODE // U32_TWO
        while step > U32_ZERO:
            if reduced >= nominal_ratio[lower + step]:
                lower += step
            step = step // U32_TWO
        if reduced >= nominal_ratio[U32_LAST_INNER_NODE]:
            lower = U32_LAST_INNER_NODE
    else:
        lower = U32_ZERO
        last = U32_LAST_INNER_NODE
        while lower < last:
            middle = (lower + last) // U32_TWO
            if reduced >= nominal_ratio[middle + U32_ONE]:
                lower = middle + U32_ONE
            else:
                last = middle
    lower_reduced_energy = nominal_ratio[lower]
    upper_reduced_energy = nominal_ratio[lower + U32_ONE]
    if lower == U32_LAST_INNER_NODE:
        upper_reduced_energy = lower_top
    fraction = (reduced - lower_reduced_energy) / (upper_reduced_energy - lower_reduced_energy)
    if fraction < F32_ZERO:
        fraction = F32_ZERO
    elif fraction > F32_ONE:
        fraction = F32_ONE
    offset = line_id * U32_RATIO_COUNT + lower
    a = lower_values[offset] + fraction * (lower_values[offset + U32_ONE] - lower_values[offset])
    if lower == U32_LAST_INNER_NODE:
        fraction = (reduced - lower_reduced_energy) / (upper_top - lower_reduced_energy)
        if fraction < F32_ZERO:
            fraction = F32_ZERO
        elif fraction > F32_ONE:
            fraction = F32_ONE
    b = upper_values[offset] + fraction * (upper_values[offset + U32_ONE] - upper_values[offset])
    return a + incident_mix * (b - a)


@cache
def _scaled_pair(interval_lut=False, *, fixed_steps=False):
    """Device pair interpolator with or without the exact bucket lookup."""
    # The fixed search covers a power of two interior knots. If the
    # staged grid changes, retain the general binary search.
    power_of_two = (STAGED_RATIO_COUNT - 2).bit_count() == 1
    body = FunctionType(
        _scaled_pair_body.__code__,
        dict(
            _scaled_pair_body.__globals__,
            _INTERVAL_LUT=bool(interval_lut),
            _FIXED_STEPS=fixed_steps and power_of_two,
        ),
    )
    return jit.rawkernel(device=True)(body)
