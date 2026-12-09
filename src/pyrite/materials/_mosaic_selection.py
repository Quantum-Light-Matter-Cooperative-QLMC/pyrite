"""Shared validation for explicit crystallite rocking-curve inputs."""

from math import isfinite
from numbers import Real


def validate_mosaic_selection(grade: object, fwhm_deg: object) -> None:
    if grade is not None and (not isinstance(grade, str) or not grade.strip()):
        raise ValueError("mosaic_grade must be a nonempty grade name")
    if grade is not None and fwhm_deg is not None:
        raise ValueError("mosaic_grade and mosaic_fwhm_deg are mutually exclusive")
    if fwhm_deg is not None and (
        isinstance(fwhm_deg, bool)
        or not isinstance(fwhm_deg, Real)
        or not isfinite(fwhm_deg)
        or fwhm_deg <= 0
    ):
        raise ValueError("mosaic_fwhm_deg must be finite and positive")
