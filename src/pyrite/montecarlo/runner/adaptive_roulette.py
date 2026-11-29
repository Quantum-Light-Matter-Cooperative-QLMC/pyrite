"""Conservative, draw-independent adaptive precision for line roulette.

Validation: line-scoring-roulette
"""

from math import hypot, sqrt

from ..._line_roulette import ADAPTIVE_ROULETTE_MODEL


def roulette_rse_bound(analog: float | None, ess: float, floor: float | None) -> float | None:
    """Bound the conditional roulette variance using p_i >= floor.

    For full-profile masses m_i, ESS = (sum m_i)**2 / sum m_i**2.
    The extra conditional relative variance is at most (1/floor - 1)/ESS.
    Adding the analog plug-in variance does not certify unseen tails or bins.
    """
    if floor is None or floor == 1.0 or analog is None:
        return analog
    if ess <= 0.0:
        return None
    return hypot(analog, sqrt((1.0 - floor) / floor / ess))


def roulette_status(name, floor, analog, bound, elapsed_s):
    """Add roulette-only provenance; FOM uses the same RSE as the stop."""
    if name != "cxr" or floor is None:
        return {}
    fom = None
    if bound and elapsed_s is not None and elapsed_s > 0.0:
        fom = 1.0 / (bound * bound * elapsed_s)
    return {
        "adaptive_roulette_model": ADAPTIVE_ROULETTE_MODEL,
        "roulette_probability_floor": floor,
        "relative_se_analog": analog,
        "figure_of_merit": fom,
    }
