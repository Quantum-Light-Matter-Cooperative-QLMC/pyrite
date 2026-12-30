"""Validation and relative errors for spectra on the same bin grid."""

import numpy as np
from numpy.typing import NDArray


def require_resolved_density(energy: NDArray, density: NDArray, name: str) -> None:
    """Require a live nonnegative reference spectrum on a valid energy grid.

    Only for comparisons that require nonnegative bins. A positive integral
    alone can hide unresolved negative bins in a sampled coherent spectrum.
    """
    if (
        energy.ndim != 1
        or energy.size < 2
        or not np.all(np.isfinite(energy))
        or np.any(np.diff(energy) <= 0)
    ):
        raise AssertionError(f"invalid {name} grid")
    if density.shape != energy.shape or not np.all(np.isfinite(density)):
        raise AssertionError(f"invalid {name} density")
    if np.any(density < 0) or not np.any(density > 0):
        raise AssertionError(f"unresolved {name} density")


def require_comparable_payloads(
    reference: str | None, candidate: str | None, rtol: float | None
) -> None:
    """Require a common input digest for a gated backend comparison.

    Two legacy files without a digest can still produce an ungated report.
    """
    if rtol is not None and (not np.isfinite(rtol) or rtol < 0):
        raise ValueError("a comparison tolerance must be finite and nonnegative")
    if reference != candidate or (rtol is not None and not reference):
        raise ValueError("backend comparison requires the same transport payload")


def reference_peak(candidate: NDArray, reference: NDArray, name: str) -> float:
    """Validate a signed or complex field pair before normalizing its errors."""
    if candidate.shape != reference.shape or not np.all(np.isfinite(candidate)):
        raise AssertionError(f"invalid {name} candidate")
    peak = float(np.max(np.abs(reference), initial=0.0))
    if not np.isfinite(peak) or peak <= 0:
        raise AssertionError(f"unresolved {name} reference")
    return peak


def relative_l1(candidate: NDArray, reference: NDArray) -> float:
    """Sum absolute bin differences, divided by the reference absolute sum."""
    return float(np.sum(np.abs(candidate - reference)) / np.sum(np.abs(reference)))


def relative_max_bin(candidate: NDArray, reference: NDArray) -> float:
    """Largest absolute bin difference, divided by the largest reference bin magnitude."""
    return float(np.max(np.abs(candidate - reference)) / np.max(np.abs(reference)))
