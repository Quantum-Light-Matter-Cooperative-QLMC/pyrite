"""Beam and detector row parsing for material-catalog profiles."""

import math
import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import cast

from .._units import normalize_unit_input
from ._catalog_decode import _Errors, _number, _table

# Beam *distribution* fields settable in a ``[profiles.NAME.beam]`` block. These
# mirror the non-energy fields of ``sweep.BeamSpec`` (energy stays the per-material
# ``ScanSpec.energy_keV`` scan grid -- decision 2); the isotropic aliases
# ``transverse_fwhm_mm`` / ``beam_fwhm_mm`` route onto BOTH transverse planes via
# ``sweep.beam_replace`` when the block is applied in ``config.material_sweep``.
# Kept as local literals here to avoid a ``materials -> sweep`` import cycle.
_BEAM_POSITIVE_KEYS = frozenset(
    {
        "transverse_fwhm_x_mm",
        "transverse_fwhm_y_mm",
        "transverse_fwhm_mm",
        "beam_fwhm_mm",
        "bunch_length_fs",
        "rep_rate_hz",
        "bunch_charge_pc",
        "energy_spread_frac",
    }
)
_BEAM_UNITS = {
    "transverse_fwhm_x_mm": ("mm", "length"),
    "transverse_fwhm_y_mm": ("mm", "length"),
    "transverse_fwhm_mm": ("mm", "length"),
    "beam_fwhm_mm": ("mm", "length"),
    "bunch_length_fs": ("fs", "time"),
    "rep_rate_hz": ("Hz", "frequency"),
    "bunch_charge_pc": ("pC", "charge"),
}
_BEAM_LONG_SHAPES = frozenset({"gaussian", "uniform"})
# Mirrors ``instrument.model.RECONSTRUCTIONS``; local for the same import-cycle reason.
_RECONSTRUCTIONS = ("nearest_tile", "bilinear_tile")
_GDF_KEYS = {
    "source",
    "gdf_path",
    "gdf_shape_only",
    "gdf_time_s",
    "gdf_time_tolerance_s",
    "gdf_screen_position_m",
    "gdf_screen_tolerance_m",
    "gdf_normalization",
    "gdf_z_origin_m",
}
_GDF_UNITS = {
    "gdf_time_s": ("s", "time"),
    "gdf_time_tolerance_s": ("s", "time"),
    "gdf_screen_position_m": ("m", "length"),
    "gdf_screen_tolerance_m": ("m", "length"),
    "gdf_z_origin_m": ("m", "length"),
}
_BEAM_KEYS = (
    _BEAM_POSITIVE_KEYS
    | _GDF_KEYS
    | {
        "long_shape",
        "long_offsets_fs",
        "longitudinal",
        "transverse",
        "bunch_front_tilt",
    }
)
_DETECTOR_KEYS = frozenset({"observation_angle_deg", "polar_acceptance_deg", "solid_angle_sr"})
#: ``kind = "point"`` selects :class:`~pyrite.detectors.PointDetector`: one
#: observation direction with zero angular acceptance (#624). It is the only
#: detector ``kind`` and excludes both acceptance fields.
DETECTOR_KIND_KEY = "kind"
POINT_DETECTOR_KIND = "point"
_POINT_EXCLUDED_KEYS = ("polar_acceptance_deg", "solid_angle_sr")
#: Accepted range per acceptance field, as ``(minimum, maximum, strictly_positive)``.
#: These mirror ``detectors.spec.Detector.__post_init__`` exactly, including its
#: message wording, so a catalog block and a hand-built ``Detector`` reject the
#: same values. ``campaign.config`` applies a parsed block onto the default
#: detector and would raise there too; the duplication buys a catalog-path error
#: at load time instead of a bare exception mid-sweep.
_DETECTOR_FIELD_BOUNDS: tuple[tuple[str, float, float, bool], ...] = (
    ("observation_angle_deg", 0.0, 180.0, False),
    ("polar_acceptance_deg", 0.0, 180.0, True),
    ("solid_angle_sr", 0.0, 4.0 * math.pi, True),
)
#: Upper-bound wording for the two strictly positive fields, quoted from
#: ``Detector.__post_init__`` so the two paths report a ceiling identically.
_DETECTOR_UPPER_BOUND_MESSAGES = {
    "polar_acceptance_deg": (
        "polar_acceptance_deg is a full polar span and must be <= 180 degrees"
    ),
    "solid_angle_sr": "solid_angle_sr must be <= 4*pi sr",
}
#: A profile that omits a detector, or overrides only acceptance fields, resolves
#: to the driver's response-free 90-degree scalar observation geometry.
_DEPRECATED_DETECTOR_KEYS = frozenset(
    {
        "response_model",
        "qe_curve",
        "pixel_pitch_um",
        "sensor_thickness_um",
        "distance_mm",
        "threshold_eV",
    }
)
_FILTER_KEYS = frozenset(
    {
        "name",
        "material",
        "thickness_mm",
        "size_mm",
        "distance_mm",
        "polar_deg",
        "azimuth_deg",
        "roll_deg",
        "offset_mm",
    }
)
_PHYSICAL_DETECTOR_KEYS = frozenset(
    {
        "distance_mm",
        "polar_deg",
        "azimuth_deg",
        "roll_deg",
        "offset_mm",
        "size_mm",
        "shape",
        "pitch_mm",
        "scorer",
        "response",
        "acquisition",
    }
)
_PIXEL_SCORER_KEYS = frozenset({"reconstruction", "angular_shape"})
_OBSERVATION_RESPONSE_KEYS = frozenset(
    {"kind", "thickness_um", "bias_v", "dE_mc", "dE_out", "n_mc", "seed", "numerics"}
)
_ALEXS_RESPONSE_KEYS = frozenset(
    {"kind", "sensor_format", "sensor_code", "readout_rate_hz", "gain_mode", "qe_curve"}
)
_ACQUISITION_KEYS = frozenset(
    {
        "reporting_bins",
        "exposure_s",
        "measured_edges_eV",
        "measured_min_eV",
        "measured_max_eV",
        "measured_bin_width_eV",
        "hit_threshold_eV",
        "mode",
        "seed",
    }
)
_LONGITUDINAL_KINDS = frozenset({"gaussian", "microtrain", "compressed"})
_LONGITUDINAL_KEYS = frozenset(
    {
        "kind",
        "envelope_rms_fs",
        "retained_coherence",
        "target_reflection",
        "spacing_periods",
        "modulation_depth",
        "timing_jitter_fs",
    }
)

# alpha_twiss is legitimately negative -- a diverging beam past its waist -- so
# the Twiss keys split into positive-magnitude and signed sets. Putting them all
# in a positive-only set would reject valid profiles.
_TRANSVERSE_POSITIVE_KEYS = frozenset(
    {
        "normalized_emittance_x_mm_mrad",
        "beta_twiss_x_m",
        "normalized_emittance_y_mm_mrad",
        "beta_twiss_y_m",
    }
)
_TRANSVERSE_SIGNED_KEYS = frozenset({"alpha_twiss_x", "alpha_twiss_y"})
_TRANSVERSE_KEYS = _TRANSVERSE_POSITIVE_KEYS | _TRANSVERSE_SIGNED_KEYS
_TRANSVERSE_REQUIRED_KEYS = ("normalized_emittance_x_mm_mrad", "beta_twiss_x_m")


def _parse_longitudinal_policy(raw: object, path: str, errors: _Errors) -> dict[str, object] | None:
    """Validate one declarative longitudinal distribution policy."""
    table = _table(raw, path, errors)
    if table is None:
        return None
    errors.keys(table, path, set(_LONGITUDINAL_KEYS))
    kind = table.get("kind")
    if not isinstance(kind, str) or kind not in _LONGITUDINAL_KINDS:
        errors.add(f"{path}.kind", f"must be one of {sorted(_LONGITUDINAL_KINDS)}")
        return None

    out: dict[str, object] = {"kind": kind}
    envelope = table.get("envelope_rms_fs")
    if kind in {"gaussian", "microtrain"}:
        number = _number(envelope)
        if number is None or number <= 0:
            errors.add(f"{path}.envelope_rms_fs", "must be a finite positive number")
        else:
            out["envelope_rms_fs"] = number
    elif envelope is not None:
        errors.add(f"{path}.envelope_rms_fs", "must be omitted for compressed")

    eta = table.get("retained_coherence", 0.9)
    eta_number = _number(eta)
    if eta_number is None or not 0 < eta_number <= 1:
        errors.add(f"{path}.retained_coherence", "must satisfy 0 < eta <= 1")
    elif "retained_coherence" in table:
        out["retained_coherence"] = eta_number

    spacing = table.get("spacing_periods", 1)
    if type(spacing) is not int or spacing < 1:
        errors.add(f"{path}.spacing_periods", "must be a positive integer")
    elif "spacing_periods" in table:
        out["spacing_periods"] = spacing

    modulation = table.get("modulation_depth", 1.0)
    modulation_number = _number(modulation)
    if modulation_number is None or not 0 <= modulation_number <= 1:
        errors.add(f"{path}.modulation_depth", "must satisfy 0 <= depth <= 1")
    elif "modulation_depth" in table:
        out["modulation_depth"] = modulation_number

    jitter = table.get("timing_jitter_fs", 0.0)
    jitter_number = _number(jitter)
    if jitter_number is None or jitter_number < 0:
        errors.add(f"{path}.timing_jitter_fs", "must be finite and non-negative")
    elif "timing_jitter_fs" in table:
        out["timing_jitter_fs"] = jitter_number

    reflection = table.get("target_reflection")
    if reflection is not None:
        valid = (
            isinstance(reflection, list)
            and len(reflection) == 3
            and all(type(item) is int for item in reflection)
            and any(reflection)
        )
        if not valid:
            errors.add(f"{path}.target_reflection", "must be a nonzero integer triple")
        else:
            out["target_reflection"] = tuple(reflection)

    targeted = (
        reflection is not None
        or eta_number != 0.9
        or spacing != 1
        or modulation_number != 1.0
        or jitter_number != 0.0
    )
    if kind == "gaussian" and targeted:
        errors.add(path, "gaussian does not accept target-line or modulation controls")
    return out


def _parse_transverse_policy(raw: object, path: str, errors: _Errors) -> dict[str, object] | None:
    """Validate one declarative transverse Courant-Snyder policy.

    The x-plane emittance and beta are required; the y-plane keys are optional
    and mirror x when omitted. ``alpha_twiss_*`` is signed and only has to be
    finite -- see :data:`_TRANSVERSE_SIGNED_KEYS`.
    """
    table = _table(raw, path, errors)
    if table is None:
        return None
    errors.keys(table, path, set(_TRANSVERSE_KEYS))
    out: dict[str, object] = {}
    for key, value in table.items():
        number = _number(value)
        if key in _TRANSVERSE_SIGNED_KEYS:
            if number is None:
                errors.add(f"{path}.{key}", "must be a finite number")
            else:
                out[key] = number
        elif key in _TRANSVERSE_POSITIVE_KEYS:
            if number is None or number <= 0:
                errors.add(f"{path}.{key}", "must be a finite positive number")
            else:
                out[key] = number
    missing = [key for key in _TRANSVERSE_REQUIRED_KEYS if key not in out]
    if missing:
        errors.add(path, f"missing required {', '.join(missing)}")
        return None
    return out


def _validate_beam_source(table: Mapping[str, object], path: str, errors: _Errors) -> None:
    """Check source selection and cross-field compatibility before decoding values."""
    source = table.get("source", "analytic")
    if not isinstance(source, str) or source not in {"analytic", "gpt_gdf"}:
        errors.add(path, "source must be analytic or gpt_gdf")
    if source == "analytic" and table.keys() & (_GDF_KEYS - {"source"}):
        errors.add(path, "GDF settings require source='gpt_gdf'")
    if "gdf_time_s" in table and "gdf_screen_position_m" in table:
        errors.add(path, "gdf_time_s and gdf_screen_position_m are mutually exclusive")
    if source != "gpt_gdf":
        return
    analytic = table.keys() & (_BEAM_KEYS - _GDF_KEYS - {"rep_rate_hz", "bunch_charge_pc"})
    if analytic:
        errors.add(
            path, f"gpt_gdf is incompatible with analytic fields: {', '.join(sorted(analytic))}"
        )
    for required in ("gdf_path", "gdf_z_origin_m"):
        if required not in table:
            errors.add(path, f"gpt_gdf requires {required}")


def _beam_number(
    value: object, path: str, errors: _Errors, unit_info: tuple[str, str] | None
) -> float | None:
    if unit_info is None:
        return _number(value)
    unit, expected = unit_info
    return _unit_number(value, path, errors, unit, expected=expected)


def _parse_gdf_beam_field(key: str, value: object, path: str, errors: _Errors) -> object:
    """Decode one GPT/GDF field, retaining partial valid values on invalid rows."""
    if key in {"source", "gdf_path", "gdf_normalization"}:
        if not isinstance(value, str) or not value.strip():
            errors.add(path, "must be a nonempty string")
            return None
        if key == "gdf_normalization" and value not in {"pyrite_current", "gdf_charge"}:
            errors.add(path, "must be pyrite_current or gdf_charge")
            return None
        return value
    if key == "gdf_shape_only":
        if not isinstance(value, bool):
            errors.add(path, "must be a boolean")
            return None
        return value
    number = _beam_number(value, path, errors, _GDF_UNITS.get(key))
    if number is None or (key not in {"gdf_z_origin_m", "gdf_screen_position_m"} and number < 0):
        if not errors.has(path):
            errors.add(
                path, "must be finite and non-negative (origin/screen coordinates may be signed)"
            )
        return None
    return number


def _parse_beam_front_tilt(raw: object, path: str, errors: _Errors) -> Mapping[str, object] | None:
    front = _table(raw, path, errors)
    if front is None:
        return None
    errors.keys(front, path, {"tilt_deg", "azimuth_deg"})
    tilt = _unit_number(
        front.get("tilt_deg"), f"{path}.tilt_deg", errors, "degree", expected="angle", kind="angle"
    )
    azimuth = _unit_number(
        front.get("azimuth_deg", 0.0),
        f"{path}.azimuth_deg",
        errors,
        "degree",
        expected="angle",
        kind="angle",
    )
    if tilt is None or not -90 < tilt < 90 or azimuth is None:
        if not errors.has(f"{path}.tilt_deg") and not errors.has(f"{path}.azimuth_deg"):
            errors.add(path, "requires finite -90 < tilt_deg < 90 and finite azimuth_deg")
        return None
    return MappingProxyType({"tilt_deg": tilt, "azimuth_deg": azimuth})


def _parse_beam_offsets(raw: object, path: str, errors: _Errors) -> tuple[float, ...] | None:
    offsets = (
        [
            _unit_number(item, f"{path}[{index}]", errors, "fs", expected="time")
            for index, item in enumerate(raw)
        ]
        if isinstance(raw, list)
        else None
    )
    if not offsets or any(item is None for item in offsets):
        if not errors.has(path):
            errors.add(path, "must be a non-empty array of finite times in fs")
        return None
    return tuple(cast(float, item) for item in offsets)


def _parse_beam_positive(key: str, value: object, path: str, errors: _Errors) -> float | None:
    unit_info = _BEAM_UNITS.get(key)
    number = _beam_number(value, path, errors, unit_info)
    if number is None or number <= 0:
        if not errors.has(path):
            unit = unit_info[0] if unit_info is not None else ""
            errors.add(path, f"must be a finite positive number {unit}".strip())
        return None
    return number


def _parse_beam_field(key: str, value: object, path: str, errors: _Errors) -> object:
    """Dispatch in input order; unknown keys have already been diagnosed."""
    if key in _GDF_KEYS:
        return _parse_gdf_beam_field(key, value, path, errors)
    if key == "bunch_front_tilt":
        return _parse_beam_front_tilt(value, path, errors)
    if key == "long_shape":
        if not isinstance(value, str) or value not in _BEAM_LONG_SHAPES:
            errors.add(path, f"must be one of {sorted(_BEAM_LONG_SHAPES)}")
            return None
        return value
    if key == "long_offsets_fs":
        return _parse_beam_offsets(value, path, errors)
    if key == "longitudinal":
        policy = _parse_longitudinal_policy(value, path, errors)
        return MappingProxyType(policy) if policy is not None else None
    if key == "transverse":
        transverse = _parse_transverse_policy(value, path, errors)
        return MappingProxyType(transverse) if transverse is not None else None
    if key in _BEAM_POSITIVE_KEYS:
        return _parse_beam_positive(key, value, path, errors)
    return None


def _parse_profile_beam(raw: object, path: str, errors: _Errors) -> dict[str, object] | None:
    """Structurally validate a ``[profiles.NAME.beam]`` distribution block.

    Distribution fields only (transverse size, bunch length/shape/offsets,
    rep-rate, charge, reserved divergence/spread) -- ``energy_keV`` is NOT
    accepted (it stays the per-material scan grid, decision 2). Positive
    magnitudes must be finite and ``> 0``; ``long_shape`` is one of
    :data:`_BEAM_LONG_SHAPES`; ``long_offsets_fs`` is an array of finite numbers
    (any sign) coerced to a tuple. Returns the cleaned mapping, or ``None`` when
    the block is empty or fully rejected.
    """
    table = _table(raw, path, errors)
    if table is None:
        return None
    if "gdf_repetition_rate_hz" in table:
        errors.add(
            f"{path}.gdf_repetition_rate_hz",
            "removed; replace gdf_repetition_rate_hz with rep_rate_hz",
        )
    errors.keys(table, path, set(_BEAM_KEYS) | {"gdf_repetition_rate_hz"})
    _validate_beam_source(table, path, errors)
    out: dict[str, object] = {}
    for key, value in table.items():
        parsed = _parse_beam_field(key, value, f"{path}.{key}", errors)
        if parsed is not None:
            out[key] = parsed
    return out or None


def _parse_beams(raw: object, errors: _Errors) -> dict[str, Mapping[str, object]]:
    """Parse ``[beams.NAME]`` named beam objects.

    Same distribution fields as an inline ``[profiles.NAME.beam]`` block, plus
    an optional ``label``, validated with the identical field parser
    (:func:`_parse_profile_beam`) so a named beam and its equivalent inline
    block decode to bit-identical payloads. ``label`` is display-only metadata
    and never joins the resolved payload a profile reference produces (decision
    3: only field *values* may affect ``parameter_sha256``, never the beam's
    name or label).
    """
    table = _table(raw, "beams", errors)
    if table is None:
        return {}
    out: dict[str, Mapping[str, object]] = {}
    for key, value in table.items():
        path = f"beams.{key}"
        row = _table(value, path, errors)
        if row is None:
            continue
        label = row.get("label")
        if label is not None and (not isinstance(label, str) or not label.strip()):
            errors.add(f"{path}.label", "must be a nonempty string")
            label = None
        fields = {k: v for k, v in row.items() if k != "label"}
        beam = _parse_profile_beam(fields, path, errors)
        if beam is None:
            errors.add(path, "must define at least one beam field")
            continue
        if label is not None:
            beam = {**beam, "label": label}
        out[key] = MappingProxyType(beam)
    return out


def _point_kind(table: Mapping[str, object], path: str, errors: _Errors) -> bool | None:
    """Whether ``table`` is a valid point detector; ``None`` after an error."""
    if DETECTOR_KIND_KEY not in table:
        return False
    if table[DETECTOR_KIND_KEY] != POINT_DETECTOR_KIND:
        errors.add(f"{path}.{DETECTOR_KIND_KEY}", f"must be {POINT_DETECTOR_KIND!r}")
        return None
    conflicts = [key for key in _POINT_EXCLUDED_KEYS if key in table]
    if conflicts:
        errors.add(
            path, "a point detector has no angular acceptance; remove " + ", ".join(conflicts)
        )
        return None
    return True


def _parse_profile_detector(raw: object, path: str, errors: _Errors) -> Mapping[str, object] | None:
    """Validate one portable ``[profiles.NAME.detector]`` block.

    Returns the validated acceptance fields, not a built ``Detector``: this
    module owns configuration parsing and stays below the detector forward
    models, so a driver -- ``campaign.config`` -- applies the result onto the
    default detector. This is the same shape ``_parse_physical_detector``
    already hands to ``instrument``.

    Fields are checked in ``Detector.__post_init__`` order and the first failure
    wins, so a block that was rejected before is rejected here with the same
    message.
    """
    table = _table(raw, path, errors)
    if table is None:
        return None
    errors.keys(table, path, set(_DETECTOR_KEYS | _DEPRECATED_DETECTOR_KEYS | {DETECTOR_KIND_KEY}))
    point = _point_kind(table, path, errors)
    if point is None:
        return None
    for key in sorted(table.keys() & _DEPRECATED_DETECTOR_KEYS):
        warnings.warn(
            f"{path}.{key} is deprecated and ignored; configure a Detector response object",
            DeprecationWarning,
            stacklevel=3,
        )
    spec: dict[str, object] = {}
    for key, minimum, maximum, strictly_positive in _DETECTOR_FIELD_BOUNDS:
        if key not in table:
            continue
        raw_value = table[key]
        if key == "solid_angle_sr":
            value = _unit_number(
                raw_value,
                f"{path}.{key}",
                errors,
                "steradian",
                expected="solid angle",
                kind="solid_angle",
            )
        else:
            value = _unit_number(
                raw_value,
                f"{path}.{key}",
                errors,
                "degree",
                expected="angle",
                kind="angle",
            )
        if value is None:
            if not errors.has(f"{path}.{key}"):
                errors.add(path, f"{key} must be a real number")
            return None
        if not math.isfinite(value):
            errors.add(path, f"{key} must be finite")
            return None
        # A strictly positive field is range-checked against its own upper bound
        # only after the shared ">= 0" test, matching _positive_optional().
        upper = maximum if not strictly_positive else None
        if value < minimum or (upper is not None and value > upper):
            bound = "" if upper is None else f" and <= {upper:g}"
            errors.add(path, f"{key} must be >= {minimum:g}{bound}")
            return None
        if strictly_positive:
            if value == 0.0:
                errors.add(path, f"{key} must be positive")
                return None
            if value > maximum:
                errors.add(path, _DETECTOR_UPPER_BOUND_MESSAGES[key])
                return None
        spec[key] = value
    if point:
        spec[DETECTOR_KIND_KEY] = POINT_DETECTOR_KIND
    return MappingProxyType(spec)


def _pair(
    raw: object,
    path: str,
    errors: _Errors,
    *,
    integer: bool = False,
    unit: str | None = None,
    expected: str = "length",
) -> tuple[int | float, int | float] | None:
    if not isinstance(raw, list) or len(raw) != 2:
        errors.add(path, "must be a two-item array")
        return None
    if integer:
        if any(type(item) is not int or item <= 0 for item in raw):
            errors.add(path, "must contain two positive integers")
            return None
        return cast(tuple[int, int], (raw[0], raw[1]))
    if unit is None:
        first = _number(raw[0])
        second = _number(raw[1])
    else:
        first = _unit_number(raw[0], f"{path}[0]", errors, unit, expected=expected)
        second = _unit_number(raw[1], f"{path}[1]", errors, unit, expected=expected)
    if first is None or second is None:
        if not errors.has(path):
            errors.add(path, "must contain two finite numbers")
        return None
    return first, second


def _unit_number(
    value: object,
    path: str,
    errors: _Errors,
    unit: str,
    *,
    expected: str,
    kind: str | None = None,
) -> float | None:
    """Resolve one TOML numeric or explicitly unit-bearing value."""
    try:
        normalized = normalize_unit_input(value, unit, field=path, expected=expected, kind=kind)
    except (ImportError, TypeError, ValueError) as exc:
        errors.add(path, str(exc))
        return None
    return _number(normalized)


def _parse_filter_dimensions(row, row_path, errors, cleaned):
    """Normalize positive physical thickness, distance and plate size."""
    for key in ("thickness_mm", "distance_mm"):
        value = _unit_number(
            row.get(key),
            f"{row_path}.{key}",
            errors,
            "mm",
            expected="length",
        )
        if value is None or value <= 0:
            if not errors.has(f"{row_path}.{key}"):
                errors.add(f"{row_path}.{key}", "must be a finite positive number in mm")
        else:
            cleaned[key] = value
    size = _pair(
        row.get("size_mm"),
        f"{row_path}.size_mm",
        errors,
        unit="mm",
        expected="length",
    )
    if size is not None:
        if any(float(item) <= 0 for item in size):
            errors.add(f"{row_path}.size_mm", "must contain positive numbers")
        else:
            cleaned["size_mm"] = size


def _parse_filter_pose(row, row_path, errors, cleaned):
    """Normalize the observation angles and signed in-plane offset."""
    for key, default in (("polar_deg", 90.0), ("azimuth_deg", 0.0), ("roll_deg", 0.0)):
        value = _unit_number(
            row.get(key, default),
            f"{row_path}.{key}",
            errors,
            "degree",
            expected="angle",
            kind="angle",
        )
        if value is None or (key == "polar_deg" and not 0 <= value <= 180):
            if not errors.has(f"{row_path}.{key}"):
                errors.add(
                    f"{row_path}.{key}",
                    "must be finite" if key != "polar_deg" else "must be between 0 and 180",
                )
        else:
            cleaned[key] = value
    offset = _pair(
        row.get("offset_mm", [0.0, 0.0]),
        f"{row_path}.offset_mm",
        errors,
        unit="mm",
        expected="length",
    )
    if offset is not None:
        cleaned["offset_mm"] = offset


def _parse_filter_rows(
    raw: object, path: str, errors: _Errors
) -> tuple[Mapping[str, object], ...] | None:
    if not isinstance(raw, list):
        errors.add(path, "must be an array of tables")
        return None
    rows: list[Mapping[str, object]] = []
    for index, item in enumerate(raw):
        row_path = f"{path}[{index}]"
        row = _table(item, row_path, errors)
        if row is None:
            continue
        errors.keys(row, row_path, set(_FILTER_KEYS))
        material = row.get("material")
        if not isinstance(material, str) or not material:
            errors.add(f"{row_path}.material", "must be a nonempty catalog key")
        name = row.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            errors.add(f"{row_path}.name", "must be a nonempty string")
        cleaned: dict[str, object] = {key: row[key] for key in ("name", "material") if key in row}
        _parse_filter_dimensions(row, row_path, errors, cleaned)
        _parse_filter_pose(row, row_path, errors, cleaned)
        rows.append(MappingProxyType(cleaned))
    return tuple(rows)


def _parse_pixel_scorer(
    raw: object,
    path: str,
    errors: _Errors,
    *,
    pixel_shape: tuple[int, int] | None,
) -> Mapping[str, object] | None:
    row = _table(raw, path, errors)
    if row is None:
        return None
    errors.keys(row, path, set(_PIXEL_SCORER_KEYS))
    reconstruction = row.get("reconstruction", "nearest_tile")
    if reconstruction not in _RECONSTRUCTIONS:
        errors.add(
            f"{path}.reconstruction", "must be one of " + ", ".join(map(repr, _RECONSTRUCTIONS))
        )
    angular_shape = _pair(
        row.get("angular_shape", [1, 1]),
        f"{path}.angular_shape",
        errors,
        integer=True,
    )
    if (
        angular_shape is not None
        and pixel_shape is not None
        and any(
            requested > available
            for requested, available in zip(angular_shape, pixel_shape, strict=True)
        )
    ):
        errors.add(f"{path}.angular_shape", "cannot exceed physical detector shape")
    if reconstruction not in _RECONSTRUCTIONS or angular_shape is None:
        return None
    return MappingProxyType(
        {
            "reconstruction": reconstruction,
            "angular_shape": cast(tuple[int, int], angular_shape),
        }
    )


def _parse_observation_response(
    raw: object,
    path: str,
    errors: _Errors,
) -> Mapping[str, object] | None:
    row = _table(raw, path, errors)
    if row is None:
        return None
    kind = row.get("kind")
    if kind == "alexs":
        return _parse_alexs_response(row, path, errors)
    errors.keys(row, path, set(_OBSERVATION_RESPONSE_KEYS))
    if kind not in {"ideal", "timepix3"}:
        errors.add(f"{path}.kind", "must be 'ideal', 'timepix3' or 'alexs'")
        return None
    extra = set(row) - {"kind"}
    if kind == "ideal" and extra:
        errors.add(path, "ideal response accepts only kind")
        return None
    cleaned: dict[str, object] = {"kind": kind}
    response_units = {
        "thickness_um": ("um", "length"),
        "bias_v": ("V", "voltage"),
        "dE_mc": ("eV", "energy"),
        "dE_out": ("eV", "energy"),
    }
    for key, (unit, expected) in response_units.items():
        if key not in row:
            continue
        value = _unit_number(row[key], f"{path}.{key}", errors, unit, expected=expected)
        if value is None or value <= 0.0:
            if not errors.has(f"{path}.{key}"):
                errors.add(f"{path}.{key}", f"must be a finite positive number in {unit}")
        else:
            cleaned[key] = value
    for key in ("n_mc", "seed"):
        if key not in row:
            continue
        value = row[key]
        minimum = 1 if key == "n_mc" else 0
        if type(value) is not int or value < minimum:
            relation = "positive" if key == "n_mc" else "nonnegative"
            errors.add(f"{path}.{key}", f"must be a {relation} integer")
        else:
            cleaned[key] = value
    nested = _parse_nested_timepix_numerics(row, path, errors)
    if nested is not None:
        cleaned["numerics"] = nested
    return MappingProxyType(cleaned)


def _parse_alexs_response(
    row: Mapping[str, object], path: str, errors: _Errors
) -> Mapping[str, object] | None:
    """Validate an ALEX-s CCD response declaration (parser half, issue #1080).

    ``qe_curve`` stays a curve name here; the catalog loader resolves it
    against the owning catalog's ``curves/`` directory.
    """
    errors.keys(row, path, set(_ALEXS_RESPONSE_KEYS))
    for key in ("sensor_format", "sensor_code", "readout_rate_hz", "gain_mode"):
        if key not in row:
            errors.add(f"{path}.{key}", "missing required key")
    cleaned: dict[str, object] = {"kind": "alexs"}
    if "sensor_format" in row:
        sensor_format = _pair(row["sensor_format"], f"{path}.sensor_format", errors, integer=True)
        if sensor_format is not None:
            cleaned["sensor_format"] = sensor_format
    for key in ("sensor_code", "gain_mode", "qe_curve"):
        if key not in row:
            continue
        value = row[key]
        if not isinstance(value, str) or not value.strip():
            errors.add(f"{path}.{key}", "must be a nonempty string")
        else:
            cleaned[key] = value.strip()
    if "readout_rate_hz" in row:
        rate = _unit_number(
            row["readout_rate_hz"], f"{path}.readout_rate_hz", errors, "Hz", expected="frequency"
        )
        if rate is None or rate <= 0:
            if not errors.has(f"{path}.readout_rate_hz"):
                errors.add(f"{path}.readout_rate_hz", "must be a finite positive number in Hz")
        else:
            cleaned["readout_rate_hz"] = rate
    return MappingProxyType(cleaned)


def _parse_nested_timepix_numerics(
    row: Mapping[str, object],
    path: str,
    errors: _Errors,
) -> Mapping[str, object] | None:
    """Validate optional response matrix settings using the existing decoder.

    The recursive call only receives the four numerical fields, so recursion
    ends after one level and physical response fields remain disallowed.
    """
    if "numerics" not in row:
        return None
    location = f"{path}.numerics"
    nested = _table(row["numerics"], location, errors)
    if nested is None:
        return None
    allowed = {"dE_mc", "dE_out", "n_mc", "seed"}
    errors.keys(nested, location, allowed)
    for key in sorted(allowed & row.keys() & nested.keys()):
        errors.add(f"{path}.{key}", "conflicts with response.numerics; choose one form")
    parsed = _parse_observation_response(
        {"kind": "timepix3", **{key: val for key, val in nested.items() if key in allowed}},
        location,
        errors,
    )
    if parsed is None:
        return None
    return MappingProxyType({key: val for key, val in parsed.items() if key != "kind"})


_ACQUISITION_UNIFORM_KEYS = ("measured_min_eV", "measured_max_eV", "measured_bin_width_eV")


def _parse_explicit_acquisition_edges(
    raw_edges: object, path: str, errors: _Errors
) -> tuple[float, ...] | None:
    """Decode finite, nonnegative, strictly increasing measured edges."""
    values = (
        [
            _unit_number(
                item,
                f"{path}.measured_edges_eV[{index}]",
                errors,
                "eV",
                expected="energy",
            )
            for index, item in enumerate(raw_edges)
        ]
        if isinstance(raw_edges, list)
        else []
    )
    if len(values) < 2 or any(value is None or value < 0.0 for value in values):
        errors.add(f"{path}.measured_edges_eV", "must contain at least two nonnegative numbers")
    elif any(
        cast(float, right) <= cast(float, left)
        for left, right in zip(values, values[1:], strict=False)
    ):
        errors.add(f"{path}.measured_edges_eV", "must be strictly increasing")
    else:
        return tuple(cast(float, value) for value in values)
    return None


def _parse_uniform_acquisition_edges(
    row: Mapping[str, object], path: str, errors: _Errors
) -> tuple[float, ...] | None:
    """Validate a complete uniform range and retain its exact upper endpoint."""
    minimum, maximum, width = (
        _unit_number(row[key], f"{path}.{key}", errors, "eV", expected="energy")
        for key in _ACQUISITION_UNIFORM_KEYS
    )
    if (
        minimum is None
        or maximum is None
        or width is None
        or minimum < 0.0
        or maximum <= minimum
        or width <= 0.0
    ):
        errors.add(path, "measured min/max/bin-width must define a finite positive range")
    else:
        quotient = (maximum - minimum) / width
        bins = round(quotient)
        if bins <= 0 or not math.isclose(quotient, bins, rel_tol=1.0e-12, abs_tol=1.0e-12):
            errors.add(
                f"{path}.measured_bin_width_eV",
                "energy range must be an integer multiple of bin width",
            )
        else:
            generated = tuple(minimum + index * width for index in range(bins + 1))
            return (*generated[:-1], maximum)
    return None


def _parse_acquisition_bins(
    row: Mapping[str, object], path: str, errors: _Errors, *, native: bool
) -> tuple[float, ...] | None:
    """Select one bin mode; report conflicts before decoding either range."""
    explicit = "measured_edges_eV" in row
    uniform_count = sum(key in row for key in _ACQUISITION_UNIFORM_KEYS)
    if "reporting_bins" in row and not native:
        errors.add(f"{path}.reporting_bins", "must be 'native'; omit for explicit bins")
    if native and (explicit or uniform_count):
        errors.add(path, "reporting_bins = 'native' conflicts with explicit measured bins")
    elif native:
        pass
    elif explicit and uniform_count:
        errors.add(path, "use measured_edges_eV or min/max/bin-width, not both")
    elif explicit:
        return _parse_explicit_acquisition_edges(row["measured_edges_eV"], path, errors)
    elif uniform_count == len(_ACQUISITION_UNIFORM_KEYS):
        return _parse_uniform_acquisition_edges(row, path, errors)
    else:
        errors.add(
            path,
            "requires reporting_bins = 'native', measured_edges_eV or all of measured min/max/bin-width",
        )

    return None


def _validate_acquisition_mode(mode: object, seed: object, path: str, errors: _Errors) -> None:
    """Accumulate mode and seed errors in catalog field order."""
    if mode not in {"expected", "poisson"}:
        errors.add(f"{path}.mode", "must be 'expected' or 'poisson'")
    if seed is not None and (type(seed) is not int or seed < 0):
        errors.add(f"{path}.seed", "must be a nonnegative integer")
    if mode == "poisson" and seed is None:
        errors.add(f"{path}.seed", "is required for poisson mode")
    if mode == "expected" and seed is not None:
        errors.add(f"{path}.seed", "is not accepted in expected mode")


def _parse_acquisition(
    raw: object,
    path: str,
    errors: _Errors,
) -> Mapping[str, object] | None:
    row = _table(raw, path, errors)
    if row is None:
        return None
    errors.keys(row, path, set(_ACQUISITION_KEYS))
    exposure = _unit_number(
        row.get("exposure_s"), f"{path}.exposure_s", errors, "s", expected="time"
    )
    if exposure is None or exposure <= 0.0:
        if not errors.has(f"{path}.exposure_s"):
            errors.add(f"{path}.exposure_s", "must be a finite positive number")

    native = row.get("reporting_bins") == "native"
    edges = _parse_acquisition_bins(row, path, errors, native=native)

    threshold = _unit_number(
        row.get("hit_threshold_eV", 0.0),
        f"{path}.hit_threshold_eV",
        errors,
        "eV",
        expected="energy",
    )
    if threshold is None or threshold < 0.0:
        if not errors.has(f"{path}.hit_threshold_eV"):
            errors.add(f"{path}.hit_threshold_eV", "must be a finite nonnegative number")
    mode = row.get("mode", "expected")
    seed = row.get("seed")
    _validate_acquisition_mode(mode, seed, path, errors)
    if (
        exposure is None
        or exposure <= 0.0
        or (edges is None and not native)
        or threshold is None
        or threshold < 0
    ):
        return None
    if mode not in {"expected", "poisson"}:
        return None
    return MappingProxyType(
        {
            "exposure_s": exposure,
            **({"reporting_bins": "native"} if native else {"measured_edges_eV": edges}),
            "hit_threshold_eV": threshold,
            "mode": mode,
            "seed": seed,
        }
    )


def _parse_detector_pose(row, path, errors) -> dict[str, object]:
    cleaned: dict[str, object] = {}
    distance = _unit_number(
        row.get("distance_mm"), f"{path}.distance_mm", errors, "mm", expected="length"
    )
    if distance is None or distance <= 0:
        if not errors.has(f"{path}.distance_mm"):
            errors.add(f"{path}.distance_mm", "must be a finite positive length in mm")
    else:
        cleaned["distance_mm"] = distance
    for key, default in (("polar_deg", 90.0), ("azimuth_deg", 0.0), ("roll_deg", 0.0)):
        value = _unit_number(
            row.get(key, default),
            f"{path}.{key}",
            errors,
            "degree",
            expected="angle",
            kind="angle",
        )
        if value is None or (key == "polar_deg" and not 0 <= value <= 180):
            if not errors.has(f"{path}.{key}"):
                errors.add(
                    f"{path}.{key}",
                    "must be finite" if key != "polar_deg" else "must be between 0 and 180",
                )
        else:
            cleaned[key] = value
    offset = _pair(
        row.get("offset_mm", [0.0, 0.0]),
        f"{path}.offset_mm",
        errors,
        unit="mm",
        expected="length",
    )
    if offset is not None:
        cleaned["offset_mm"] = offset
    return cleaned


def _parse_aperture_size(row, cleaned, path, errors) -> Mapping[str, object]:
    for key in sorted(row.keys() & {"shape", "pitch_mm", "scorer", "response", "acquisition"}):
        errors.add(f"{path}.{key}", "cannot be combined with an ideal aperture (size_mm)")
    size = _pair(row["size_mm"], f"{path}.size_mm", errors, unit="mm", expected="length")
    if size is not None:
        if any(float(item) <= 0 for item in size):
            errors.add(f"{path}.size_mm", "must contain positive lengths")
        cleaned["size_mm"] = size
    return MappingProxyType(cleaned)


def _parse_physical_detector(
    raw: object, path: str, errors: _Errors
) -> Mapping[str, object] | None:
    row = _table(raw, path, errors)
    if row is None:
        return None
    errors.keys(row, path, set(_PHYSICAL_DETECTOR_KEYS))
    cleaned = _parse_detector_pose(row, path, errors)
    if "size_mm" in row:
        return _parse_aperture_size(row, cleaned, path, errors)
    shape = _pair(row.get("shape", [256, 256]), f"{path}.shape", errors, integer=True)
    if shape is not None:
        cleaned["shape"] = shape
    pitch = _pair(
        row.get("pitch_mm", [0.055, 0.055]),
        f"{path}.pitch_mm",
        errors,
        unit="mm",
        expected="length",
    )
    if pitch is not None:
        if any(float(item) <= 0 for item in pitch):
            errors.add(f"{path}.pitch_mm", "must contain positive numbers")
        else:
            cleaned["pitch_mm"] = pitch
    pixel_shape = cast(tuple[int, int] | None, shape)
    if "scorer" in row:
        scorer = _parse_pixel_scorer(
            row["scorer"],
            f"{path}.scorer",
            errors,
            pixel_shape=pixel_shape,
        )
        if scorer is not None:
            cleaned["scorer"] = scorer
    if "response" in row:
        response = _parse_observation_response(row["response"], f"{path}.response", errors)
        if response is not None:
            cleaned["response"] = response
    if "acquisition" in row:
        acquisition = _parse_acquisition(row["acquisition"], f"{path}.acquisition", errors)
        if acquisition is not None:
            cleaned["acquisition"] = acquisition
    return MappingProxyType(cleaned)


def _parse_detector_entry(raw: object, path: str, errors: _Errors) -> Mapping[str, object] | None:
    """Validate one scalar or pixelated detector in a named collection."""
    row = _table(raw, path, errors)
    if row is None:
        return None
    pixel_keys = set(_PHYSICAL_DETECTOR_KEYS)
    scalar_keys = set(_DETECTOR_KEYS | _DEPRECATED_DETECTOR_KEYS | {DETECTOR_KIND_KEY})
    errors.keys(row, path, pixel_keys | scalar_keys)
    has_pixel = bool(row.keys() & (pixel_keys - {"distance_mm"}))
    has_scalar = bool(row.keys() & (scalar_keys - {"distance_mm"}))
    if has_pixel and has_scalar:
        errors.add(path, "pixel detector acceptance is derived from its geometry")
        return None
    if has_scalar:
        return _parse_profile_detector(row, path, errors)
    if has_pixel or "distance_mm" in row:
        return _parse_physical_detector(row, path, errors)
    errors.add(path, "must define scalar acceptance or pixel geometry")
    return None


def _parse_detectors(
    raw: object, errors: _Errors
) -> tuple[dict[str, Mapping[str, object]], dict[str, str]]:
    """Parse named ``[detectors.NAME]`` geometry objects.

    Named objects use the same decoder as legacy inline profile detector
    blocks. ``label`` is display-only and is never part of the resolved
    acceptance spec.
    """
    table = _table(raw, "detectors", errors)
    if table is None:
        return {}, {}
    detectors: dict[str, Mapping[str, object]] = {}
    labels: dict[str, str] = {}
    for key, value in table.items():
        path = f"detectors.{key}"
        row = _table(value, path, errors)
        if row is None:
            continue
        label = row.get("label")
        if label is not None:
            if not isinstance(label, str) or not label.strip():
                errors.add(f"{path}.label", "must be a nonempty string")
            else:
                labels[key] = label
        fields = {name: item for name, item in row.items() if name != "label"}
        if not fields:
            errors.add(path, "must define at least one detector geometry field")
            continue
        detector = _parse_detector_entry(fields, path, errors)
        if detector is not None:
            detectors[key] = detector
    return detectors, labels
