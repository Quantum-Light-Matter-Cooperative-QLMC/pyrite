"""Edit common analytic beam settings without replacing structured beam policies."""

from copy import deepcopy

import tomlkit

from pyrite._catalog_layout import require_writable_object
from pyrite.campaign.configuration_editor import new_name
from pyrite.cli._beam_fields import BEAM_NUMBERS, write_beam_fields
from pyrite.cli._catalog_io import beams_table

from ._validation import convert_field

BEAM_LABELS = {
    "transverse_fwhm_mm": "Circular spot FWHM [mm]",
    "rep_rate_hz": "Repetition rate [Hz]",
    "bunch_charge_pc": "Bunch charge [pC]",
    "energy_spread_frac": "RMS energy spread [fraction]",
}


def beam_fields(row):
    if row.get("source", "analytic") != "analytic":
        raise ValueError("Particle-file beams are read-only here. Use pyrite beam set.")
    protected = {"transverse", "transverse_fwhm_x_mm", "transverse_fwhm_y_mm", "beam_fwhm_mm"}
    return {
        key: label
        for key, label in BEAM_LABELS.items()
        if key != "transverse_fwhm_mm" or not protected.intersection(row)
    }


def stage_beam(base, name, values, *, action, source):
    """Clone, create or patch one beam. Unit conversion matches pyrite beam."""
    base.require_current()
    draft = deepcopy(base)
    rows = beams_table(draft.document)
    if action == "edit":
        require_writable_object(draft.path, "beams", name)
        row = rows[name]
    else:
        new_name(rows, name)
        row = deepcopy(rows[source]) if action == "clone" else tomlkit.table()
    updates = {}
    for key, label in beam_fields(row).items():
        if key not in values or values[key].strip() == str(row.get(key, "")):
            continue
        updates[key] = convert_field(key, label, BEAM_NUMBERS[key], values[key].strip())
    if action == "new" and not updates:
        raise ValueError("Enter at least one beam parameter.")
    if "label" in values and values["label"] != row.get("label", ""):
        row["label"] = values["label"]
    write_beam_fields(row, updates)
    if action != "edit":
        rows[name] = row
    draft.validate()
    if not draft.diff():
        raise ValueError("No beam settings changed.")
    return draft
