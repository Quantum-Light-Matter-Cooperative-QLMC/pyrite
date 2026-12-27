"""Detector catalog construction and patches shared by interactive and batch UIs."""

import re
from copy import deepcopy

import tomlkit

SCALAR_FIELDS = ("observation_angle_deg", "polar_acceptance_deg", "solid_angle_sr")
#: Scalar ``kind`` of an ideal point observer (``PointDetector``, #624).
POINT_DETECTOR_KIND = "point"
_ACCEPTANCE_FIELDS = ("polar_acceptance_deg", "solid_angle_sr")


def _patch_point(target, scalar):
    """Keep a point detector free of acceptance; ``kind`` removes stored acceptance."""
    if scalar.get("kind") == POINT_DETECTOR_KIND:
        for key in _ACCEPTANCE_FIELDS:
            target.pop(key, None)
    elif target.get("kind") == POINT_DETECTOR_KIND and any(
        key in scalar for key in _ACCEPTANCE_FIELDS
    ):
        raise ValueError(
            "this is a point detector with no angular acceptance; it accepts only "
            "--observation-angle"
        )


def patch_detector(target, scalar, pixel):
    """Apply already typed values; domain constructors validate the resulting draft."""
    geometry, scorer, response, acquisition = pixel
    if any(pixel):
        if scalar or any(key in target for key in (*SCALAR_FIELDS, "kind")):
            raise ValueError("pixel geometry cannot be combined with scalar acceptance")
        if "distance_mm" not in target and "distance_mm" not in geometry:
            raise ValueError("creating pixel geometry requires --distance-mm")
        merge_pixel_detector(
            target, geometry=geometry, scorer=scorer, response=response, acquisition=acquisition
        )
    elif scalar and "distance_mm" in target:
        raise ValueError("pixel detector acceptance is derived from its geometry")
    _patch_point(target, scalar)
    target.update(scalar)


def create_detector(document, name, *, source=None, label=None, scalar=None, pixel=None, kind=None):
    """Stage a named detector/clone without I/O; reject conflicting geometry kinds."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError(f"invalid detector name {name!r}; use letters, digits, '.', '_', '-'")
    rows = document.get("detectors", {})
    if any(key.casefold() == name.casefold() for key in rows):
        raise ValueError(f"detector {name!r} already exists; choose a new name")
    if source is not None and source not in rows:
        raise ValueError(f"unknown detector: {source}; use pyrite detector list")
    target = deepcopy(rows[source]) if source is not None else tomlkit.table()
    scalar = scalar or {}
    pixel = pixel or ({}, {}, {}, {})
    if not scalar and not any(pixel) and source is None:
        raise ValueError("provide at least one detector-geometry option")
    patch_detector(target, scalar, pixel)
    actual = "planar" if "distance_mm" in target else "scalar"
    if kind is not None and actual != kind:
        raise ValueError(
            f"--from {source} is {actual}; use detector create {actual} or create clone"
        )
    if label is not None:
        target["label"] = label
    if "detectors" not in document:
        document["detectors"] = tomlkit.table()
    document["detectors"][name] = target
    return target


_ACQUISITION_AXIS_KEYS = (
    "reporting_bins",
    "measured_edges_eV",
    "measured_min_eV",
    "measured_max_eV",
    "measured_bin_width_eV",
)

# Typed option -> (section, TOML key[, second key]). The terminal editor reads
# these same paths to populate a form without expanding defaults into the file.
PIXEL_FIELDS = {
    **{
        key: (None, key)
        for key in (
            "distance_mm",
            "polar_deg",
            "azimuth_deg",
            "roll_deg",
            "offset_mm",
            "shape",
            "pitch_mm",
        )
    },
    "reconstruction": ("scorer", "reconstruction"),
    "angular_shape": ("scorer", "angular_shape"),
    "response": ("response", "kind"),
    "timepix_thickness_um": ("response", "thickness_um"),
    "timepix_bias_v": ("response", "bias_v"),
    "timepix_input_bin_ev": ("response", "dE_mc"),
    "timepix_output_bin_ev": ("response", "dE_out"),
    "timepix_samples": ("response", "n_mc"),
    "timepix_seed": ("response", "seed"),
    "reporting_bins": ("acquisition", "reporting_bins"),
    "exposure_s": ("acquisition", "exposure_s"),
    "measured_edges_ev": ("acquisition", "measured_edges_eV"),
    "measured_range_ev": ("acquisition", "measured_min_eV", "measured_max_eV"),
    "measured_bin_width_ev": ("acquisition", "measured_bin_width_eV"),
    "hit_threshold_ev": ("acquisition", "hit_threshold_eV"),
    "realization": ("acquisition", "mode"),
    "realization_seed": ("acquisition", "seed"),
}


def _check_acquisition_options(values):
    edges = values.get("measured_edges_ev")
    interval = values.get("measured_range_ev")
    width = values.get("measured_bin_width_ev")
    uniform = interval is not None or width is not None
    if values.get("reporting_bins") is not None and (edges is not None or uniform):
        raise ValueError("--reporting-bins native conflicts with explicit measured bins")
    if edges is not None and uniform:
        raise ValueError(
            "use --measured-edges-ev or --measured-range-ev with --measured-bin-width-ev, not both"
        )
    if (interval is None) != (width is None):
        raise ValueError("--measured-range-ev and --measured-bin-width-ev go together")
    if edges is not None:
        if len(edges) < 2:
            raise ValueError("--measured-edges-ev needs at least two edges")
        if any(right <= left for left, right in zip(edges, edges[1:], strict=False)):
            raise ValueError("--measured-edges-ev must be strictly increasing")
    if values.get("realization") == "expected" and values.get("realization_seed") is not None:
        raise ValueError("--realization-seed applies only to --realization poisson")


def pixel_changes(values):
    """Translate supplied, typed pixel options into the four detector patch sections."""
    _check_acquisition_options(values)
    sections = {None: {}, "scorer": {}, "response": {}, "acquisition": {}}
    for key, (section, *names) in PIXEL_FIELDS.items():
        value = values.get(key)
        if value is not None:
            parts = (value,) if len(names) == 1 else value
            sections[section].update(zip(names, parts, strict=True))
    return sections[None], sections["scorer"], sections["response"], sections["acquisition"]


def _toml_value(value):
    if isinstance(value, dict):
        table = tomlkit.table()
        for key, item in value.items():
            table[key] = _toml_value(item)
        return table
    return list(value) if isinstance(value, tuple) else value


def merge_pixel_detector(table, *, geometry, scorer=None, response=None, acquisition=None):
    """Merge supplied pixel fields, replacing incompatible response/bin sections."""
    for key, value in geometry.items():
        table[key] = _toml_value(value)
    if scorer:
        section = table.setdefault("scorer", tomlkit.table())
        for key, value in scorer.items():
            section[key] = _toml_value(value)
    if response:
        current = table.get("response")
        kind = response.get("kind")
        parameters = {key: value for key, value in response.items() if key != "kind"}
        effective_kind = kind if kind is not None else (current or {}).get("kind")
        if parameters and effective_kind != "timepix3":
            raise ValueError("Timepix3 response options require --response timepix3")
        if kind is not None and (current is None or current.get("kind") != kind):
            table["response"] = _toml_value(dict(response))
        else:
            for key, value in parameters.items():
                current[key] = _toml_value(value)
    if acquisition:
        section = table.setdefault("acquisition", tomlkit.table())
        if any(key in acquisition for key in _ACQUISITION_AXIS_KEYS):
            for key in _ACQUISITION_AXIS_KEYS:
                section.pop(key, None)
        if acquisition.get("mode") == "expected":
            section.pop("seed", None)
        for key, value in acquisition.items():
            section[key] = _toml_value(value)
