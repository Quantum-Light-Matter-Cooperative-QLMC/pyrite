"""Opt-in two-beam PXR/DTR/CBS scoring of the production transport rows.

The existing TR component remains separate. The line slot is a signed
correction to it, so their sum is the squared joint Maxwell field, including
interference. The transported charge-current accounting is independently
rederived; this experimental model has no published-spectrum anchor.

Validation: dtr-transported-current, line-tr-phase-reconciliation
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np

from ...materials.crystal import M_E_EV, U_g, chi_g
from ..spectrum.dtr_history import TransportedCurrent, two_beam_current_fields
from ..spectrum.dtr_isolation import reflection_isolation, reflection_vector
from ..spectrum.transition_radiation_crossings import (
    _charges,
    _host,
    _take,
    boundary_crossings,
    crossing_amplitudes,
)
from .transition_emission import case_layer_eps, case_layers


def validate_dtr_case(case) -> None:
    """Refuse unsupported two-beam configurations before starting transport."""
    radiators = case.get("layer_radiators")
    active = [case] if radiators is None else [r for r in radiators if r is not None]
    if len(active) != 1 or not active[0]["hkl_list"]:
        raise ValueError(
            "two-beam transition radiation requires one crystal layer and at least one reflection"
        )
    if case["Ne"] != case["Ne_brem"]:
        raise ValueError(
            "two-beam transition radiation requires equal line and continuum trial counts"
        )
    for key in (
        "line_grid_policy",
        "line_quadrature",
        "secondary_threshold_eV",
    ):
        if case.get(key) is not None:
            raise ValueError(f"two-beam transition radiation does not support {key}")
    if case.get("cxr_stokes"):
        raise ValueError("cxr_stokes is unavailable for the two-beam source")
    if case.get("mosaic_fwhm_rad") or case.get("mosaic_mc_fwhm_rad"):
        raise ValueError("two-beam transition radiation currently requires a perfect crystal")
    origin = np.asarray(case["transition_radiation"]["lattice_origin_ang"], float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)):
        raise ValueError("two-beam lattice_origin_ang requires three finite coordinates")


def _transport_current(segs, layers, crossings, count):
    """Time-parametrized finite currents and their exterior continuations."""
    electron = _host(segs["electron_id"]).astype(int)
    mask = electron < count
    length = _host(segs["L_ang"])[mask]
    direction = _host(segs["v_hat"])[mask]
    duration = _host(segs["t_end_ang"])[mask] - _host(segs["t_start_ang"])[mask]
    if np.any(duration <= 0):
        raise ValueError("two-beam scoring needs positive transport row durations")
    track = segs.get("track_id", segs["electron_id"])
    exterior = (crossings.layer_before == -1) | (crossings.layer_after == -1)
    boundary = _take(crossings, np.flatnonzero(exterior & (crossings.electron_id < count)))
    gamma = 1 + boundary.kinetic_energy_keV * 1e3 / M_E_EV
    return TransportedCurrent(
        position=_host(segs["r_mid"])[mask] - 0.5 * length[:, None] * direction,
        velocity=direction * (length / duration)[:, None],
        time=_host(segs["t0_ang"])[mask] + _host(segs["t_start_ang"])[mask],
        duration=duration,
        history=electron[mask],
        layer=_host(segs["layer"])[mask].astype(int),
        charge=_charges(segs, _host(track)[mask]),
        boundary_position=boundary.position_ang.copy(),
        boundary_velocity=boundary.direction * np.sqrt(1 - gamma**-2)[:, None],
        boundary_time=boundary.time_ang,
        boundary_history=boundary.electron_id,
        boundary_side=(boundary.interface == len(layers)).astype(int),
        boundary_charge=boundary.charge,
        histories=count,
    )


def _radiator(case):
    radiators = case.get("layer_radiators")
    if radiators is None:
        return 0, case
    return next((i, row) for i, row in enumerate(radiators) if row is not None)


def canonical_joint_rows(case):
    """Normalize the active radiator rows for the CXR fallback alone."""
    layer, radiator = _radiator(case)
    rows = sorted({tuple(hkl) for hkl in radiator["hkl_list"]})
    if list(radiator["hkl_list"]) == rows:
        return {}
    if case.get("layer_radiators") is None:
        return {"hkl_list": rows}
    radiators = list(case["layer_radiators"])
    radiators[layer] = {**radiator, "hkl_list": rows}
    return {"layer_radiators": radiators}


class PhotonReflectionIsolationWarning(UserWarning):
    """Independent two-beam scoring could not establish photon isolation."""


def isolation_decision(case, energy, directions, fallback):
    """Check the full scored support without starting a transport or field solve."""
    layer, radiator = _radiator(case)
    if len({tuple(hkl) for hkl in radiator["hkl_list"]}) < 2:
        return None
    energy = np.asarray(energy, dtype=float)
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    lo, hi, _ = case_layers(case)[layer]
    try:
        eps = case_layer_eps(case, energy)[layer]
    except ValueError:
        eps = None
    decision = reflection_isolation(case, radiator, energy, directions, hi - lo, eps)
    decision["fallback_transition"] = fallback
    decision["selected"] = "two-beam" if decision["status"] == "isolated" else "kinematic"
    return decision


def warn_isolation(case, decision):
    """Emit one warning for all problematic pairs in this case."""
    threshold = decision["threshold"]
    affected = []
    for pair in decision["pairs"]:
        if "reason" in pair:
            detail = pair["reason"]
        elif pair["separation"] < threshold:
            detail = f"separation={pair['separation']:.5g} < threshold={threshold:g}"
        else:
            continue
        affected.append(f"{tuple(pair['hkls'][0])}/{tuple(pair['hkls'][1])} ({detail})")
    fallback = decision["fallback_transition"]
    tr = "TR off" if fallback is None else f"{fallback['coherence']} planar TR"
    warnings.warn(
        f"photon reflection isolation: {case['name']} at {case['E0_keV']:g} keV, "
        f"{', '.join(affected)}. Scoring all lines kinematically with {tr}.",
        PhotonReflectionIsolationWarning,
        stacklevel=3,
    )


def dtr_scoring_case(case, energy, directions):
    """Recheck when a scorer supplies its own photon energy or angular support."""
    if (case.get("transition_radiation") or {}).get("model") != "two-beam":
        return case
    from ..case import transition_case_record

    original = case.get("photon_reflection_isolation")
    fallback = (
        transition_case_record("history") if original is None else original["fallback_transition"]
    )
    decision = isolation_decision(case, energy, directions, fallback)
    if decision is None:
        return case
    if decision["status"] == "isolated":
        return {**case, "photon_reflection_isolation": decision}
    warn_isolation(case, decision)
    effective = {**case, "photon_reflection_isolation": decision}
    if fallback is None:
        effective.pop("transition_radiation", None)
    else:
        effective["transition_radiation"] = fallback
    return effective


def _row_parameters(case, energy, hkl=None):
    """Resolve transfer harmonics in the production Maxwell phase convention.

    Validation: line-tr-phase-reconciliation
    """
    layer, radiator = _radiator(case)
    crystal = radiator["crystal"]
    hkl = tuple(radiator["hkl_list"][0]) if hkl is None else hkl
    g = reflection_vector(case, radiator, hkl)
    # Positive hkl is the production outgoing-transfer row. The Maxwell
    # convention uses the conjugated Friedel mate for its transfer harmonic.
    mate = tuple(-h for h in hkl)
    b = radiator["B_ang2"]
    return dict(
        crystal_layer=layer,
        reciprocal_vector_ang=g,
        chi_transfer=np.conj(chi_g(crystal, mate, energy, B_ang2=b, use_henke=True)),
        chi_reverse=np.conj(chi_g(crystal, hkl, energy, B_ang2=b, use_henke=True)),
        potential_transfer_over_m=np.conj(U_g(crystal, mate, float(energy[0]), B_ang2=b)) / M_E_EV,
        potential_reverse_over_m=np.conj(U_g(crystal, hkl, float(energy[0]), B_ang2=b)) / M_E_EV,
        lattice_origin_ang=np.asarray(case["transition_radiation"]["lattice_origin_ang"], float),
    )


def _emitting_frame(current, n, layers):
    if n[2] > 0:
        return n, layers, np.ones(3), 0.0
    flip, depth = np.array([1.0, -1.0, -1.0]), sum(d for _, d in layers)
    for value in (current.position, current.boundary_position):
        value *= flip
        value[:, 2] += depth
    current.velocity[:] *= flip
    current.boundary_velocity[:] *= flip
    current.layer[:] = len(layers) - 1 - current.layer
    current.boundary_side[:] = 1 - current.boundary_side
    return n * flip, layers[::-1], flip, depth


def _flip_row(params, stack_size, flip, depth):
    if flip[2] > 0:
        return params
    return {
        **params,
        "crystal_layer": stack_size - 1 - params["crystal_layer"],
        "reciprocal_vector_ang": params["reciprocal_vector_ang"] * flip,
        "lattice_origin_ang": params["lattice_origin_ang"] * flip + np.array([0.0, 0.0, depth]),
    }


def _power(fields, count, population=None):
    grouped = np.sum(np.abs(fields) ** 2, axis=(1, 2))
    if population is None:
        return grouped / count
    from ..spectrum.coherent_population import pair_scale, require_resolved_power

    flat = np.sum(np.abs(fields.sum(axis=1)) ** 2, axis=1)
    power = grouped + pair_scale(population, count) * (flat - grouped)
    require_resolved_power(
        power,
        incident_samples=count,
        physical_electrons=population,
        quantity="two-beam joint power",
    )
    return power / count


def case_dtr_spectrum(
    case: Any,
    segs: Any,
    energy_eV: Any,
    direction: Any,
    *,
    coherent: bool = False,
    count: int | None = None,
) -> np.ndarray:
    """Signed line correction; adding spec_transition gives the joint density.

    Per-history amplitudes include sampled position/time offsets. The
    coherent companion uses the same distinct-pair physical-population
    estimator as CTR; no analytic offset factor is applied a second time.
    Validation: dtr-transported-current, line-tr-phase-reconciliation
    """
    energy, n = np.asarray(energy_eV, float), np.asarray(direction, float)
    count = int(case["Ne"] if count is None else count)
    if n[2] == 0:
        raise ValueError("two-beam observation cannot graze the planar faces")
    layers = case_layers(case)
    crossings = boundary_crossings(segs, layers)
    if crossings.n_side_exits:
        raise ValueError("two-beam scoring does not support tracks exiting a side face")
    eps = case_layer_eps(case, energy)
    crossing = _take(crossings, np.flatnonzero(crossings.electron_id < count))
    tr = np.zeros((energy.size, count, 3), complex)
    amplitude = crossing_amplitudes(crossing, energy, n, eps)
    for i, history in enumerate(crossing.electron_id):
        tr[:, history] += amplitude[:, i]
    current = _transport_current(segs, layers, crossings, count)
    stack = [(e, row[1] - row[0]) for e, row in zip(eps, layers, strict=True)]
    population = None
    if coherent:
        from ..spectrum.coherent_population import physical_bunch_electrons

        population = physical_bunch_electrons(case)
        population = count if population is None else population
    scale = energy * n[2] ** 2 / (16 * np.pi**4)
    result = scale * _independent_corrections(case, energy, n, stack, current, tr, population)
    if not np.all(np.isfinite(result)):
        raise ValueError("two-beam scoring produced a nonfinite density")
    return result


def _independent_corrections(case, energy, n, stack, current, tr, population):
    """Add Q(T + delta_g) - Q(T) from the transported-current equation.

    All rows share the same baseline T and the same uncoupled current solve.
    This retains each row's interference with T. Omitting the sideband cross
    terms has absolute error bounded by twice the pairwise products of the
    correction field norms. For history power, project negative approximate
    totals to zero per history, which preserves additivity under streaming
    and cannot increase the absolute error against nonnegative joint power.

    Validation: photon-isolated-joint-field
    """
    _, radiator = _radiator(case)
    hkls = sorted({tuple(hkl) for hkl in radiator["hkl_list"]})
    n, stack, flip, depth = _emitting_frame(current, n, stack)
    count = current.histories
    if len(hkls) == 1:
        params = _flip_row(_row_parameters(case, energy), len(stack), flip, depth)
        coupled, bare = two_beam_current_fields(energy, n, stack, current, **params)
        joint = tr + (coupled - bare) * flip
        return _power(joint, count, population) - _power(tr, count, population)

    corrections = np.zeros(tr.shape[:2] if population is None else energy.shape)
    baseline = _history_power(tr) if population is None else _power(tr, count, population)
    bare = None
    for hkl in hkls:
        params = _flip_row(_row_parameters(case, energy, hkl), len(stack), flip, depth)
        coupled, row_bare = two_beam_current_fields(
            energy, n, stack, current, **params, solve_bare=bare is None
        )
        if row_bare is not None:
            bare = row_bare
        assert bare is not None
        delta = (coupled - bare) * flip
        if population is None:
            corrections += _history_power(delta) + 2 * np.real(np.sum(tr.conj() * delta, axis=2))
        else:
            corrections += _power(tr + delta, count, population) - baseline
    if population is None:
        return np.maximum(corrections, -baseline).mean(axis=1)
    return corrections


def _history_power(fields):
    return np.sum(np.abs(fields) ** 2, axis=2)
