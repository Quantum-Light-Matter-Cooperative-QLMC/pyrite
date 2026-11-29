"""Composition validation and mass-density conversion shared by catalog consumers."""

import math
from collections.abc import Mapping

from scipy.constants import Avogadro

from ._transport_data import TRANSPORT_ELEMENTS


def _supported(elements: Mapping[str, float]) -> None:
    unsupported = sorted(set(elements) - set(TRANSPORT_ELEMENTS))
    if unsupported:
        raise ValueError(
            f"unsupported transport elements: {', '.join(unsupported)}; "
            f"supported: {', '.join(sorted(TRANSPORT_ELEMENTS))}"
        )


def _density(composition: tuple[tuple[str, float], ...]) -> float:
    _supported(dict(composition))
    return math.fsum(n * TRANSPORT_ELEMENTS[e]["A"] for e, n in composition) / (Avogadro * 1e-24)
