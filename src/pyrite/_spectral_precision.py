"""Experimental explicit spectral-window precision policy."""

import math

MAX_SPECTRAL_BANDS = 256


def resolution_bands(energy_range, resolution_eV):
    """Tile a declared energy interval at no more than the detector FWHM.

    This monitors true-energy bin integrals, not a convolved detector response.
    The supplied resolution is explicit; never infer it from the solver grid.
    """
    if energy_range is None or len(energy_range) != 2:
        raise ValueError("spectral_range_eV requires two endpoints")
    lo, hi = energy_range
    if any(isinstance(x, bool) or not math.isfinite(x) for x in (lo, hi, resolution_eV)):
        raise ValueError("spectral resolution and range must be finite numbers")
    if not 0 < lo < hi or resolution_eV <= 0:
        raise ValueError("spectral resolution and increasing range must be positive")
    ratio = (hi - lo) / resolution_eV
    if not math.isfinite(ratio) or ratio > MAX_SPECTRAL_BANDS:
        raise ValueError(f"spectral resolution requires more than {MAX_SPECTRAL_BANDS} bands")
    count = max(1, math.ceil(ratio))
    edges = [lo + (hi - lo) * i / count for i in range(count)] + [hi]
    return normalize_spectral_bands(zip(edges[:-1], edges[1:], strict=True))


def normalize_spectral_bands(bands):
    if bands is None:
        return None
    result = tuple(tuple(band) for band in bands)
    if not 1 <= len(result) <= MAX_SPECTRAL_BANDS:
        raise ValueError(f"spectral_bands_eV requires 1 to {MAX_SPECTRAL_BANDS} bands")
    for band in result:
        if (
            len(band) != 2
            or any(isinstance(x, bool) or not math.isfinite(x) for x in band)
            or not 0.0 < band[0] < band[1]
        ):
            raise ValueError("spectral_bands_eV requires positive finite increasing endpoints")
    if len(set(result)) != len(result):
        raise ValueError("spectral_bands_eV must not repeat bands")
    return result


def validate_extra_guards(settings):
    for key, cap in (("vov_consecutive_checks", 100), ("tail_primary_count", 256)):
        value = getattr(settings, key)
        if value is not None and (type(value) is not int or not 1 <= value <= cap):
            raise ValueError(f"{key} must be an integer in [1, {cap}]")
        if value is not None and "cxr" not in settings.observables:
            raise ValueError(f"{key} requires the CXR observable")
    if settings.vov_consecutive_checks is not None and settings.pilot_histories is not None:
        raise ValueError("sustained VOV does not yet support pilot projection")


def spectral_names(bands):
    return tuple(f"cxr_band_{index:02d}" for index, _ in enumerate(bands or ()))


def validate_spectral_case(case):
    """First qualification envelope: ordinary joint history HOPG, scalar detector."""
    if (
        case.get("crystal") != "hopg"
        or (case.get("cxr_fiber") or {}).get("roll_sampling") != "history"
        or case.get("mosaic_mc_sampling") != "history"
        or case.get("secondary_threshold_eV") is not None
        or case.get("cone_split") is not None
        or case.get("line_roulette") is not None
        or case.get("reflection_selection") is not None
        or case.get("line_quadrature") != "bin-mean"
        or case.get("cxr_source") == "none"
    ):
        raise ValueError("spectral_bands_eV requires ordinary joint history HOPG bin-mean CXR")
