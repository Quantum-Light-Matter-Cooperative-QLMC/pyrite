"""Relative errors for spectra on the same bin grid."""

import numpy as np
from numpy.typing import NDArray


def relative_l1(candidate: NDArray, reference: NDArray) -> float:
    """Sum absolute bin differences, divided by the reference absolute sum."""
    return float(np.sum(np.abs(candidate - reference)) / np.sum(np.abs(reference)))


def relative_max_bin(candidate: NDArray, reference: NDArray) -> float:
    """Largest absolute bin difference, divided by the largest reference bin magnitude."""
    return float(np.max(np.abs(candidate - reference)) / np.max(np.abs(reference)))
