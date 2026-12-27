"""Shared pixel geometry, scoring, response and acquisition CLI fields."""

import math

import click

from pyrite.cli._unit_params import unit_csv, unit_float, unit_pair
from pyrite.console.output import (
    FINITE_FLOAT,
    MEASURED_EDGES_CSV,
    NONNEGATIVE_FLOAT,
    NONNEGATIVE_INT,
    POSITIVE_FLOAT,
    POSITIVE_INT,
)


def _pair_positive(ctx, param, value):
    if value is not None and not all(math.isfinite(item) and item > 0 for item in value):
        raise click.BadParameter("values must be finite and positive", ctx, param)
    return value


def pixel_cli_options(function):
    @click.option(
        "--distance-mm",
        type=unit_float(POSITIVE_FLOAT, "mm", "length"),
        metavar="MM",
        help="Source-to-detector distance in mm; required to create.",
    )
    @click.option(
        "--polar-deg",
        type=unit_float(click.FloatRange(0.0, 180.0), "deg", "angle", "angle"),
        metavar="DEG",
        help="Detector-centre polar angle from the beam axis in degrees [0, 180].",
    )
    @click.option(
        "--azimuth-deg",
        type=unit_float(FINITE_FLOAT, "deg", "angle", "angle"),
        metavar="DEG",
        help="Detector-centre azimuth in degrees.",
    )
    @click.option(
        "--roll-deg",
        type=unit_float(FINITE_FLOAT, "deg", "angle", "angle"),
        metavar="DEG",
        help="Detector roll about its normal in degrees.",
    )
    @click.option(
        "--offset-mm",
        type=unit_pair(FINITE_FLOAT, "mm", "length"),
        metavar="X Y",
        help="Detector-local x/y offset of the centre in mm.",
    )
    @click.option(
        "--shape",
        type=click.Tuple((POSITIVE_INT, POSITIVE_INT)),
        metavar="ROWS COLS",
        help="Pixel counts; a new table defaults to one 256 x 256 Timepix3 chip.",
    )
    @click.option(
        "--pitch-mm",
        type=unit_pair(float, "mm", "length"),
        callback=_pair_positive,
        metavar="Y X",
        help="Pixel pitch (y, x) in mm; a new table defaults to 0.055 0.055.",
    )
    @click.option(
        "--angular-shape",
        type=click.Tuple((POSITIVE_INT, POSITIVE_INT)),
        metavar="ROWS COLS",
        help="Representative directions evaluated per transport; at most --shape.",
    )
    @click.option(
        "--reconstruction",
        type=click.Choice(("nearest_tile", "bilinear_tile")),
        help="Pixel spectrum from its own tile, or blended from neighbouring tiles.",
    )
    @click.option(
        "--response",
        type=click.Choice(("ideal", "timepix3")),
        help="Detector response: unit-efficiency 'ideal' counter or uncalibrated 'timepix3'.",
    )
    @click.option(
        "--timepix-thickness-um",
        type=unit_float(POSITIVE_FLOAT, "um", "length"),
        metavar="UM",
        help="Timepix3 sensor thickness in micrometres.",
    )
    @click.option(
        "--timepix-bias-v",
        type=unit_float(POSITIVE_FLOAT, "V", "electric potential"),
        metavar="V",
        help="Timepix3 sensor bias in volts.",
    )
    @click.option(
        "--timepix-input-bin-ev",
        type=unit_float(POSITIVE_FLOAT, "eV", "energy"),
        metavar="EV",
        help="Timepix3 response-model incident-energy bin width in eV.",
    )
    @click.option(
        "--timepix-output-bin-ev",
        type=unit_float(POSITIVE_FLOAT, "eV", "energy"),
        metavar="EV",
        help="Timepix3 native measured-energy bin width in eV (not the reporting bins).",
    )
    @click.option(
        "--timepix-samples",
        type=POSITIVE_INT,
        metavar="N",
        help="Timepix3 response Monte Carlo photons per input bin.",
    )
    @click.option(
        "--timepix-seed", type=NONNEGATIVE_INT, metavar="N", help="Timepix3 response-matrix seed."
    )
    @click.option(
        "--exposure-s",
        type=unit_float(POSITIVE_FLOAT, "s", "time"),
        metavar="S",
        help="Exposure (integration) time in s.",
    )
    @click.option(
        "--reporting-bins",
        type=click.Choice(("native",)),
        help="Use the union of component native response bins; resolved per observation.",
    )
    @click.option(
        "--measured-edges-ev",
        type=unit_csv(MEASURED_EDGES_CSV, "eV", "energy"),
        metavar="EV,...",
        help="Explicit half-open reporting-bin edges in eV, strictly increasing.",
    )
    @click.option(
        "--measured-range-ev",
        type=unit_pair(NONNEGATIVE_FLOAT, "eV", "energy"),
        metavar="MIN MAX",
        help="Uniform reporting range in eV; use with --measured-bin-width-ev.",
    )
    @click.option(
        "--measured-bin-width-ev",
        type=unit_float(POSITIVE_FLOAT, "eV", "energy"),
        metavar="EV",
        help="Uniform reporting-bin width in eV; output binning, not detector resolution.",
    )
    @click.option(
        "--hit-threshold-ev",
        type=unit_float(NONNEGATIVE_FLOAT, "eV", "energy"),
        metavar="EV",
        help="Post-response measured-energy cut in eV; separate from the response's discriminator.",
    )
    @click.option(
        "--realization",
        type=click.Choice(("expected", "poisson")),
        help="Report expected counts, or a seeded Poisson realization.",
    )
    @click.option(
        "--realization-seed",
        type=NONNEGATIVE_INT,
        metavar="N",
        help="Seed of the Poisson realization.",
    )
    def decorated():
        pass

    function.__click_params__ = [
        *getattr(function, "__click_params__", []),
        *getattr(decorated, "__click_params__", []),
    ]
    return function


def pixel_changes(values):
    """Split CLI option values into pixel geometry/scorer/response/acquisition."""
    from pyrite.detectors import editing

    try:
        return editing.pixel_changes(values)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
