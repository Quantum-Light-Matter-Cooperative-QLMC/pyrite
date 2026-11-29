"""Filter CLI parsing and filter/physical-detector TOML resolution."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, cast

import click
import tomlkit

from pyrite.cli._unit_params import unit_float, unit_pair

if TYPE_CHECKING:
    from pyrite.instrument import FilterPlate, PlanarDetector


def filter_cli_options(function):
    """Options that describe one finite filter plate."""
    for param_decls, kwargs in reversed(
        (
            (
                ("--offset-mm",),
                {
                    "type": unit_pair(float, "mm", "length"),
                    "metavar": "X Y",
                    "default": (0.0, 0.0),
                    "show_default": True,
                    "help": "Local x/y offset in mm.",
                },
            ),
            (
                ("--roll-deg",),
                {
                    "type": unit_float(float, "deg", "angle", "angle"),
                    "default": 0.0,
                    "show_default": True,
                    "help": "Local-roll angle in degrees.",
                },
            ),
            (
                ("--azimuth-deg",),
                {
                    "type": unit_float(float, "deg", "angle", "angle"),
                    "default": 0.0,
                    "show_default": True,
                    "help": "Observation azimuth in degrees.",
                },
            ),
            (
                ("--polar-deg",),
                {
                    "type": unit_float(float, "deg", "angle", "angle"),
                    "default": 90.0,
                    "show_default": True,
                    "help": "Observation polar angle in degrees [0, 180].",
                },
            ),
            (
                ("--distance-mm",),
                {
                    "type": unit_float(click.FloatRange(min=0.0, min_open=True), "mm", "length"),
                    "required": True,
                    "metavar": "MM",
                    "help": "Source-to-plate distance in mm.",
                },
            ),
            (
                ("--size-mm",),
                {
                    "type": unit_pair(float, "mm", "length"),
                    "required": True,
                    "metavar": "WIDTH HEIGHT",
                    "help": "Plate width and height in mm.",
                },
            ),
            (
                ("--thickness-mm",),
                {
                    "type": unit_float(click.FloatRange(min=0.0, min_open=True), "mm", "length"),
                    "required": True,
                    "metavar": "MM",
                    "help": "Plate thickness in mm.",
                },
            ),
            (
                ("--material", "material"),
                {"required": True, "metavar": "KEY", "help": "Catalog crystal or medium key."},
            ),
            (("--name",), {"help": "Optional display name; must be unique within the profile."}),
        )
    ):
        function = click.option(*param_decls, **cast(dict[str, Any], kwargs))(function)
    return function


def filter_from_row(row: Mapping[str, object]) -> FilterPlate:
    """Construct the validated public object from one TOML array row."""
    from pyrite.campaign.observation import filter_from_config

    return filter_from_config(row)


def physical_detector_from_row(row: Mapping[str, object]) -> PlanarDetector:
    """Construct a planar pixel detector from the profile TOML table."""
    from pyrite.campaign.observation import physical_detector_from_config

    return physical_detector_from_config(row)


def filter_row(**values):
    """Validate CLI values through ``FilterPlate`` and serialize one TOML row."""
    plate = filter_from_row(values)
    row = tomlkit.table()
    for key, value in values.items():
        if key == "name" and value is None:
            continue
        row[key] = value
    # Accessing the object makes this single validation source explicit and
    # prevents a future writer from skipping its dataclass checks.
    assert plate is not None
    return row
