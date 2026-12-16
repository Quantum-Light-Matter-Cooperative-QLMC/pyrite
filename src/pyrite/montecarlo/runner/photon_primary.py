"""Retain primary charged scene visits separately from target-only spectra."""

from dataclasses import replace

import numpy as np

from ..transport.photon_charged_escape import escaped_charged_rows
from ..transport.photon_coupling import ChargedStageResult, stage_seed
from ..transport.photon_feedback import _launch_cascade
from ..transport.photon_histories import ELECTRON
from ..transport.photon_reentry import _check_visit_balance, _cross_gap
from ..transport.secondaries import secondary_energy_balance
from .step_budget import retry_step_budget


def continue_primaries(result, scene, seed):
    """Return sample-frame continuum rows and per-original-history energy totals.

    PENELOPE-2024 §1.4.4, §7.1. Start with a single slab cascade and
    continue escaping electrons through disjoint convex regions. Vacuum
    preserves kinetic energy (eV) and direction, advancing position and ct
    (Å). A miss terminates without another material row. Replace each
    intermediate escape once. Validation: photon-primary-charged-reentry, general-scene-coupling
    """
    initial = secondary_energy_balance(result, per_history=True)
    incident = initial["incident_keV"] * 1e3
    n = len(incident)
    roots = dict(
        species=np.full(n, ELECTRON),
        time_ang=np.zeros(n),
        kinetic_eV=incident,
    )
    pending = _exits(result, roots, initial)
    previous = np.zeros(len(pending["parent"]), dtype=int)
    totals = {
        k: initial[k] * 1e3 for k in ("deposited_keV", "binding_reserved_keV", "radiated_keV")
    }
    escaped = np.zeros(n)
    parts = []
    for visit in range(1, scene.max_crossings + 2):
        if not len(previous):
            break
        chosen, distance = scene._next(pending, previous)
        miss = ~np.isfinite(distance)
        np.add.at(escaped, pending["parent"][miss], pending["kinetic_eV"][miss])
        if miss.all():
            break
        if visit > scene.max_crossings:
            raise RuntimeError("primary charged transport exceeded max_crossings")
        next_parts = []
        for index, body in enumerate(scene.regions):
            mask = (~miss) & (chosen == index)
            if not mask.any():
                continue
            rows = {k: v[mask] for k, v in pending.items()}
            _cross_gap(rows, distance[mask])
            local = body.local_rows(rows)
            cascade = retry_step_budget(_visit, body.stage.base, local, stage_seed(seed, visit))
            balance = secondary_energy_balance(cascade, per_history=True)
            for term, total in totals.items():
                np.add.at(total, rows["parent"], balance[term] * 1e3)
            parts.append(_segments(cascade, body, rows, index, visit))
            exits = body.world_rows(_exits(cascade, local, balance))
            exits["parent"] = rows["parent"][exits["parent"]]
            next_parts.append((index, exits))
        previous = np.concatenate([np.full(len(p["parent"]), i) for i, p in next_parts])
        pending = {k: np.concatenate([p[k] for _, p in next_parts]) for k in pending}
    if not np.allclose(incident, escaped + sum(totals.values()), rtol=2e-12, atol=1e-8):
        raise RuntimeError("primary scene failed per-history energy closure")
    return dict(
        incident_eV=incident,
        escaped_eV=escaped,
        deposited_eV=totals["deposited_keV"],
        binding_eV=totals["binding_reserved_keV"],
        radiated_eV=totals["radiated_keV"],
        segments={k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
        if parts
        else {},
    )


def _visit(stage, rows, seed, *, max_steps):
    stage = replace(stage, transport=dict(stage.transport, max_steps=max_steps))
    return _launch_cascade(stage, rows, seed)[0]


def _exits(result, rows, balance):
    exits = escaped_charged_rows(result, rows, use_lineage=True)
    values = [
        balance[k] * 1e3
        for k in ("escaped_keV", "deposited_keV", "binding_reserved_keV", "radiated_keV")
    ]
    _check_visit_balance(ChargedStageResult(*values, photons={}, escaped_particles=exits), rows)
    return exits


def _segments(result, body, rows, index, visit):
    from ..._photon_support import _sample_segments

    seg = _sample_segments(result, len(rows["parent"]), timed=True)
    local = seg["elec_id"]
    seg["elec_id"] = rows["parent"][local]
    seg["r_mid"] = seg["r_mid"] @ body.axes + body.origin
    seg["v_hat"] = seg["v_hat"] @ body.axes
    seg["layer"] = np.full(len(local), index)
    seg["visit"] = np.full(len(local), visit)
    seg["lineage_key"] = result["secondary_tracks"]["lineage_key"][result["track_id"]]
    seg["entry_key"] = rows["key"][local]
    for name in ("event_kind", "E_end_keV", "hard_W_keV", "hard_channel", "hard_radiative_k_eV"):
        if name in result:
            seg[name] = result[name]
    return seg


def validate_primary(case, selection, layers, boxes, backend, core):
    """Fail closed before table loading or primary transport."""
    if backend != "cpu" or core != "per-electron":
        raise ValueError("primary re-entry requires CPU per-electron transport")
    if len(layers) != 1 or not boxes or not layers[0][2]:
        raise ValueError("primary re-entry requires a single material slab and filter boxes")
    from .cutoffs import case_cutoffs

    cutoff = selection.electron_cutoff_eV
    if (
        case.get("Ne") != case["Ne_brem"]
        or case.get("energy_model") != "midpoint"
        or case.get("secondary_threshold_eV") != cutoff
        or case_cutoffs(case).prefix_min(1) != cutoff * 1e-3
    ):
        raise ValueError(
            "primary re-entry requires equal populations, midpoint and matching electron cutoffs"
        )


def combined_segments(segments, result):
    """Append visits once in sample coordinates, retaining original primary IDs.

    An empty continuation leaves the slab population unchanged.
    Validation: general-scene-coupling
    """
    if "primary_visits" not in result:
        raise ValueError("primary re-entry requires retained visits")
    extra = result["primary_visits"]["segments"]
    segments.setdefault("layer", np.zeros(len(segments["elec_id"]), dtype=int))
    if not extra:
        return segments
    return {k: np.concatenate([v, extra[k]]) for k, v in segments.items()}


def target_crystal_frame(case):
    """Nominal slab frame for every visit to region zero, before mosaic sampling.

    Use the same cut inputs as the line scorer. External filter poses describe
    their geometry only, even when the filter has the same material key.
    """

    def vector(name):
        value = case.get(name)
        return None if value is None else np.asarray(value).tolist()

    return dict(
        region=0,
        crystal=case["crystal"],
        beam_uvw=vector("beam_uvw"),
        surface_hkl=vector("surface_hkl"),
        azimuth_rad=float(case.get("azimuth_rad", 0.0)),
        recip_miscut_rad=vector("recip_miscut_rad"),
        tilt_deg=float(case["tilt_deg"]),
        tilt_azim_deg=float(case["tilt_azim_deg"]),
    )
