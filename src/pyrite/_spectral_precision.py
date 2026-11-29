"""Experimental explicit spectral-window precision policy."""

import math

MAX_SPECTRAL_BANDS = 32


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
