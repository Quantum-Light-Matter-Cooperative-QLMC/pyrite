"""Shared beam converters and typed patches for both terminal interfaces."""

import click
import tomlkit

from pyrite.cli._unit_params import unit_float
from pyrite.console.output import POSITIVE_FLOAT

BEAM_NUMBERS = {
    "transverse_fwhm_mm": unit_float(click.FloatRange(min=0.0, min_open=True), "mm", "length"),
    "rep_rate_hz": unit_float(POSITIVE_FLOAT, "Hz", "frequency"),
    "bunch_charge_pc": unit_float(click.FloatRange(min=0.0, min_open=True), "pC", "charge"),
    "energy_spread_frac": click.FloatRange(min=0.0, min_open=True),
}

ANALYTIC_FIELDS = {
    "transverse_fwhm_mm",
    "beam_fwhm_mm",
    "transverse_fwhm_x_mm",
    "transverse_fwhm_y_mm",
    "transverse",
    "longitudinal",
    "bunch_length_fs",
    "long_shape",
    "long_offsets_fs",
    "energy_spread_frac",
}


def write_beam_fields(table, updates):
    """Write ``updates`` directly onto ``table``, a beam-shaped TOML table --
    a ``[beams.NAME]`` row, or a hand-authored ``[profiles.NAME.beam]`` subtable
    that still decodes."""
    if not updates:
        return
    source = updates.get("source", table.get("source", "analytic"))
    if source == "gpt_gdf":
        if updates.keys() & ANALYTIC_FIELDS:
            raise click.UsageError("gpt_gdf is incompatible with analytic distribution options")
        if table.get("source", "analytic") != source:
            for key in ANALYTIC_FIELDS:
                table.pop(key, None)
        if "gdf_time_s" in updates:
            table.pop("gdf_screen_position_m", None)
        elif "gdf_screen_position_m" in updates:
            table.pop("gdf_time_s", None)
    elif updates.get("source") == "analytic":
        if any(key.startswith("gdf_") for key in updates):
            raise click.UsageError("GDF settings require --source gpt_gdf")
        for key in list(table):
            if key.startswith("gdf_"):
                table.pop(key)
    for key, value in updates.items():
        if key in ("longitudinal", "transverse"):
            policy = tomlkit.table()
            for policy_key, policy_value in value.items():
                policy[policy_key] = policy_value
            table[key] = policy
        else:
            table[key] = value
    # The two transverse spellings are mutually exclusive at decode, so writing
    # one has to retire the other -- otherwise the edit leaves behind a beam
    # that no longer loads.
    if "transverse" in updates:
        for legacy in ("transverse_fwhm_mm", "transverse_fwhm_x_mm", "transverse_fwhm_y_mm"):
            table.pop(legacy, None)
    elif "transverse_fwhm_mm" in updates:
        table.pop("transverse", None)
