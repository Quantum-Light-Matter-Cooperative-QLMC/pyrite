"""Profile grid parsers shared by Click and the terminal editor."""

from pyrite.cli._unit_params import unit_csv
from pyrite.console.output import (
    AZIMUTH_CSV_RANGE,
    ENERGY_CSV_RANGE,
    THICKNESS_CSV_RANGE,
    TILT_CSV_RANGE,
)

RANGE_OPTIONS = (
    (
        "thickness",
        "--thickness",
        unit_csv(THICKNESS_CSV_RANGE, "angstrom", "length"),
        "ANGSTROM,...",
    ),
    ("energy", "--energy", unit_csv(ENERGY_CSV_RANGE, "keV", "energy"), "KEV,..."),
    ("polar", "--polar", unit_csv(TILT_CSV_RANGE, "deg", "angle", "angle"), "DEG,..."),
    ("azimuth", "--azimuth", unit_csv(AZIMUTH_CSV_RANGE, "deg", "angle", "angle"), "DEG,..."),
)
