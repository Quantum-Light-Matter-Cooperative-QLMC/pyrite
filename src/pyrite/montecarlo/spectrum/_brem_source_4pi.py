"""Continuous, angle-integrated BremsLib source scores (benchmark B).

Validation: bremslib-coupled-expected-spectrum, bremslib-radiative-partition
"""

import math
from time import perf_counter

import numpy as np

from ..._backend import BACKEND
from ...materials.attenuation import _normalize_composition
from .brem_bremslib import (
    _PHOTON_DIVISOR_MIN_EV,
    _evaluate,
    bremslib_segment_state,
    stage_bremslib_elements,
)
from .brem_events import _check_transport_partition, _scoring_plasma_eV

ESTIMATOR = "bremslib-4pi-sdcs-midpoint-log-gauss-v3"
_REST_EV = 510998.95
# Bound the largest evaluator packet independent of the caller's row tile.
_MAX_CELLS = 131072


def _edges_and_floor(bin_edges_eV, score_floor_eV):
    edges = np.asarray(bin_edges_eV, dtype=np.float64)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or edges[0] <= 0.0
        or np.any(np.diff(edges) <= 0.0)
    ):
        raise ValueError("source B needs positive finite increasing photon-bin edges")
    floor = float(edges[0] if score_floor_eV is None else score_floor_eV)
    if not math.isfinite(floor) or floor < _PHOTON_DIVISOR_MIN_EV:
        raise ValueError(
            f"source B needs a finite photon score floor >= {_PHOTON_DIVISOR_MIN_EV:g} eV"
        )
    return edges, floor


def _row_knots(staged, state):
    """Both bracketing incident rows' tip knots, plus every nominal SDCS knot."""
    energy = state.incident_energy_keV * 1e3
    nominal = np.broadcast_to(
        staged.nominal_reduced_energy[:-1], (energy.size, staged.nominal_reduced_energy.size - 1)
    )
    tops = staged.top_reduced_energy[state.lower_row]
    upper_tops = staged.top_reduced_energy[state.lower_row + 1]
    return energy[:, None] * np.column_stack((nominal, tops, upper_tops))


def _shared_points(edges, floor, cutoff):
    """Lowest scored energy and the panel bounds every row shares.

    The bounds are the bin edges, kc, the floor and unit steps in log(k) above
    the floor. The steps keep every panel at most 1 wide in log(k), so a panel
    needs one Gauss rule and a row's sum does not depend on which rows share
    its tile. kc is not a physical cut, only a partition-consistent point.
    """
    low = max(float(edges[0]), floor)
    steps = np.arange(1.0, math.log(float(edges[-1])) - math.log(low))
    return low, np.r_[edges, np.exp(math.log(low) + steps), cutoff, low]


def _row_panels(energy, knots, edges, low, shared):
    """Merge each row's interpolation knots with the shared bins once.

    Points are the knots, the shared bounds and k=T, clipped to the scored
    range [max(a_0, floor), min(a_B, T)]. Consecutive points bound panels
    that lie in exactly one bin and one interpolation cell. Empty panels have
    zero width and are evaluated at a harmless positive energy.
    """
    high = np.maximum(np.minimum(float(edges[-1]), energy), low)
    points = np.column_stack((knots, np.broadcast_to(shared, (energy.size, shared.size)), energy))
    bounds = np.sort(np.clip(points, low, high[:, None]), axis=1)
    left, right = bounds[:, :-1], bounds[:, 1:]
    # log1p retains narrow panels, including the last representable tip cells.
    with np.errstate(over="ignore"):
        width = np.log1p((right - left) / left)
    width = np.where(np.isfinite(width), width, np.log(right) - np.log(left))
    # Bin edges are panel bounds, so the left endpoint identifies the bin
    # even when a panel is one rounding step wide. Only zero-width panels
    # can start at or above the last edge.
    bins = np.searchsorted(edges, left, side="right") - 1
    return left, width, np.clip(bins, 0, edges.size - 2)


def _panel_moments(staged, state, left, width, plasma, rule):
    """Integrate SDCS and k*SDCS on every (row, panel) cell.

    With u=log(k), the infrared 1/k factor cancels the Jacobian. Panels are at
    most 1 wide in u; positive Gauss weights avoid primitive cancellation near
    tips and in the strongly suppressed low-energy regime. No angular factor.
    """
    energy = state.incident_energy_keV * 1e3
    x, w = rule
    nodes = left[:, :, None] * np.exp(width[:, :, None] * ((x + 1.0) / 2.0))
    # Roundoff at a clipped k=T endpoint must not suppress a valid node.
    nodes = np.minimum(nodes.reshape(energy.size, -1), energy[:, None])
    scaled = _evaluate(staged, state, nodes) * nodes
    if plasma:
        suppression = (1.0 + energy[:, None] / _REST_EV) * plasma
        scaled *= np.square(nodes / np.hypot(nodes, suppression))
    weights = width[:, :, None] * (w / 2.0)
    weighted = scaled.reshape(weights.shape) * weights
    return weighted.sum(axis=2), (weighted * nodes.reshape(weights.shape)).sum(axis=2)


def _host_rows(segments):
    # Require the actual pre-debit representative energy; do not substitute
    # a row-end energy or a post-event state on a captured coupled track.
    if segments.get("E_repr_keV") is None:
        raise ValueError("source B requires coupled E_repr_keV rows")
    ids, length, energy = (
        np.asarray(BACKEND.to_cpu(segments[key])) for key in ("elec_id", "L_ang", "E_repr_keV")
    )
    return ids, length.astype(np.float64, copy=False), energy.astype(np.float64, copy=False)


def _validate_rows(ids, length, energy, n):
    if (
        n < 1
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or length.shape != ids.shape
        or energy.shape != ids.shape
        or np.any((ids < 0) | (ids >= n))
        or np.any(~np.isfinite(length) | (length < 0.0))
        or np.any(~np.isfinite(energy) | (energy <= 0.0))
    ):
        raise ValueError("source B needs valid primary-only coupled track rows")


def _score_element(staged, ids, length, energy, density, bins, controls, scores, timing):
    edges, floor, cutoff = bins
    plasma, rule, chunk = controls
    nbins = edges.size - 1
    low, shared = _shared_points(edges, floor, cutoff)
    # Energy-matrix columns per Gauss node: nominal knots below k/T=1, two row
    # tip knots, the shared bounds and k=T bound the panels.
    points = staged.nominal_reduced_energy.size + 1 + shared.size + 1
    tile = min(chunk, max(1, _MAX_CELLS // (points * len(rule[0]))))
    for start in range(0, ids.size, tile):
        began = perf_counter()
        sl = slice(start, start + tile)
        state = bremslib_segment_state(staged, energy[sl])
        e_eV = energy[sl] * 1e3
        knots = _row_knots(staged, state)
        left, width, panel_bin = _row_panels(e_eV, knots, edges, low, shared)
        column = density * length[sl] * 1e16  # [atoms/cm²]
        timing["row_preparation_s"] += perf_counter() - began
        began = perf_counter()
        count, first = _panel_moments(staged, state, left, width, plasma, rule)
        timing["bin_integration_s"] += perf_counter() - began
        began = perf_counter()
        rows = e_eV.size
        flat = (np.arange(rows)[:, None] * nbins + panel_bin).ravel()
        for score, moment in zip(scores, (count, first), strict=True):
            binned = np.bincount(
                flat, weights=(moment * column[:, None]).ravel(), minlength=rows * nbins
            )
            np.add.at(score, ids[sl], binned.reshape(rows, nbins))
        timing["reduction_s"] += perf_counter() - began


def _check_scope(segments):
    """Refuse rows source B has no model for, instead of scoring them as analog.

    A cascade joins secondaries and positrons under their primary's ID, cone
    splitting keeps its weighted copies apart from truncated primaries, and
    channeling zones carry a local flux weight this scorer does not apply.
    """
    if not segments.get("radiative") or int(segments.get("n_layers", 1)) != 1:
        raise ValueError("source B needs single-layer coupled transport rows")
    if any(segments.get(key) is not None for key in ("secondary_tracks", "generation")):
        raise ValueError("source B needs primary-only rows, not a secondary cascade")
    if any(segments.get(key) is not None for key in ("cone_split", "_cone_split_copy")):
        raise ValueError("source B cannot score cone-split rows")
    if segments.get("channeling_flux") is not None:
        raise ValueError("source B does not apply channeling flux weights")


def score_source_4pi(
    segments,
    composition,
    tables,
    cutoff_eV,
    bin_edges_eV,
    *,
    score_floor_eV=None,
    order=8,
    chunk=1024,
    timing=None,
):
    """Return unnormalized (primary, bin) photon counts and photon-energy sums [eV].

    Single-layer, primary-only electron coupled tracks, with the emitting
    composition from the captured transport context. Layered, cascade,
    cone-split and channeling-weighted rows are refused. The photon score floor
    defaults to the first bin edge and must be at least 1e-30 eV. The existing
    coupled identity and dielectric checks apply; missing/out-of-range tables
    are never replaced by EEDL. This is an explicit FP64 CPU path, including
    for captured device tracks. Empty primaries remain zero. It is a midpoint
    track-length compensator approximation, not a conditional expectation of
    a complete realized track. No sampled hard photons are added, and there is no escape
    or angular weighting. Validation: bremslib-coupled-expected-spectrum.
    """
    edges, floor = _edges_and_floor(bin_edges_eV, score_floor_eV)
    cutoff = float(cutoff_eV)
    if not math.isfinite(cutoff) or cutoff <= 0.0 or order < 1 or chunk < 1:
        raise ValueError("source B needs positive cutoff, quadrature order and row tile")
    _check_scope(segments)
    _check_transport_partition(segments, cutoff, tables)
    comp = _normalize_composition(None, None, composition)
    if not comp or any(not math.isfinite(density) or density <= 0 for _, density in comp):
        raise ValueError("source B needs positive finite material number densities")
    plasma = _scoring_plasma_eV(segments, {"composition": comp})
    stats = dict.fromkeys(
        ("transfer_s", "row_preparation_s", "table_staging_s", "bin_integration_s", "reduction_s"),
        0.0,
    )
    began = perf_counter()
    ids, length, energy = _host_rows(segments)
    stats["transfer_s"] = perf_counter() - began
    began = perf_counter()
    n = int(segments["Ne"])
    _validate_rows(ids, length, energy, n)
    active = length > 0.0
    ids, length, energy = ids[active], length[active], energy[active]
    rule = np.polynomial.legendre.leggauss(order)
    scores = (np.zeros((n, edges.size - 1)), np.zeros((n, edges.size - 1)))
    stats["row_preparation_s"] = perf_counter() - began
    began = perf_counter()
    staged, _ = stage_bremslib_elements(comp, tables, energy, strict=True, array_module=np)
    stats["table_staging_s"] = perf_counter() - began
    for element, density in comp:
        _score_element(
            staged[element],
            ids,
            length,
            energy,
            density,
            (edges, floor, cutoff),
            (plasma, rule, chunk),
            scores,
            stats,
        )
    if any(np.any(~np.isfinite(score) | (score < 0.0)) for score in scores):
        raise ValueError("source B produced nonfinite or negative scores")
    if timing is not None:
        for key, value in stats.items():
            timing[key] = timing.get(key, 0.0) + value
    return dict(source_photons=scores[0], source_energy_eV=scores[1])
