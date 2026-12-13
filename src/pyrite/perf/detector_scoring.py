"""Per-primary cone-detector yields from the production coupled bremsstrahlung estimator.

Opt-in benchmark scoring for the #510 uncollided-detector arm. Every value is
the production expected-value estimator
:func:`pyrite.montecarlo.spectrum.brem_events.mc_coupled_brem_spectrum`
(BremsLib DDCS by track length along coupled tracks) in its per-electron band
mode, so the segments of one primary are summed before any moment is formed
and primaries without emission keep a zero score. Nothing here changes a
production default or physics model.

Two stages share one estimator call and differ only in the absorber:

``source``
    photons emitted at creation into the cone: the absorbing layer has zero
    number density, so the escape transmission is exactly one.
``escape``
    the same photons after uncollided (Beer--Lambert, EPDL2025 narrow-beam)
    escape through the slab and its finite footprint along the straight ray.

The cone integral uses :func:`pyrite.perf.comparison.converged_cone_scores`.
Photon energy is integrated per band with composite Gauss--Legendre panels
split at every EPDL2025 photoelectric edge of the slab, refined jointly with
the angular order, so convergence evidence covers both quadratures.
"""

import math
from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from .comparison import (
    DETECTOR_BANDS_KEV,
    DETECTOR_STAGES,
    cone_rule,
    cone_solid_angle,
    converged_cone_scores,
    detector_field,
)

AZIMUTH_CONVENTION = "detector axis in the x-z plane of incidence, +x azimuth"
# Energy refinement is cheap (more nodes per estimator call) and angular
# refinement is not (one call per direction), so energy gets more nodes per
# level: ENERGY_NODES_PER_ORDER * order Gauss nodes on panels no wider than
# MAX_PANEL_KEV.
ENERGY_NODES_PER_ORDER = 2
MAX_PANEL_KEV = 100.0


def detector_axis(center_deg: float) -> NDArray[np.float64]:
    """Unit axis at polar angle ``center_deg`` from the slab normal ``+z``, in x-z."""
    theta = math.radians(center_deg)
    return np.array([math.sin(theta), 0.0, math.cos(theta)])


def band_panels(
    low_keV: float, high_keV: float, edges_keV: Sequence[float]
) -> list[tuple[float, float]]:
    """Split ``[low, high]`` at every interior edge, so each panel is smooth in mu.

    Panels wider than :data:`MAX_PANEL_KEV` are further divided evenly.
    """
    cuts = sorted({low_keV, high_keV, *(e for e in edges_keV if low_keV < e < high_keV)})
    panels = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        pieces = max(1, math.ceil((b - a) / MAX_PANEL_KEV))
        bounds = np.linspace(a, b, pieces + 1)
        panels.extend(zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True))
    return panels


def band_rule(
    panels: Sequence[tuple[float, float]], order: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Composite Gauss-Legendre nodes and weights [eV] over the panels."""
    x, w = np.polynomial.legendre.leggauss(order)
    nodes, weights = [], []
    for a, b in panels:
        nodes.append(1e3 * (0.5 * (b - a) * x + 0.5 * (b + a)))
        weights.append(1e3 * 0.5 * (b - a) * w)
    return np.concatenate(nodes), np.concatenate(weights)


def absorption_edges_keV(composition: Sequence[tuple[str, float]]) -> list[float]:
    """EPDL2025 photoelectric edges [keV] of every element in the slab."""
    from pyrite.materials.photon_cross_sections import photoelectric_edges

    return sorted(
        {e / 1e3 for element, _ in composition for e, _jump in photoelectric_edges(element)}
    )


def _coupled_slab(segments: Mapping[str, Any], composition: Sequence[tuple[str, float]]):
    radiative = segments.get("radiative") or {}
    if radiative.get("model") != "bremslib-soft-hard" or int(segments.get("n_layers", 1)) != 1:
        raise ValueError("the detector arm needs coupled single-layer transport rows")
    comp = [(str(element), float(n)) for element, n in composition]
    thickness = float(segments["thickness_ang"])
    absorbers = {
        "source": [(0.0, thickness, [(element, 0.0) for element, _ in comp])],
        "escape": [(0.0, thickness, comp)],
    }
    return comp, absorbers, float(radiative["cutoff_eV"])


def spectral_bin_edges(bin_edges_eV: Sequence[float]) -> NDArray[np.float64]:
    """Validate explicit bin edges for the continuous spectral replay."""
    edges = np.asarray(bin_edges_eV, dtype=np.float64)
    if (
        edges.ndim != 1
        or edges.size < 2
        or not np.all(np.isfinite(edges))
        or edges[0] <= 0
        or np.any(edges[1:] <= edges[:-1])
    ):
        raise ValueError("spectral replay needs positive, finite, strictly increasing eV edges")
    return edges


def _spectral_bands(edges, energy_keV, score_floor_eV, absorption_edges):
    """Clip each output bin to the score floor and beam energy and split it into panels.

    Validation: forward-cone-row-endpoint
    """
    floor = edges[0] if score_floor_eV is None else score_floor_eV
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("spectral replay needs a positive finite score floor")
    # Clipping the panel while retaining its original index preserves nested bins.
    bins_keV: list[float] = (edges / 1e3).tolist()
    floor_keV = float(floor) / 1e3
    bands = []
    for col, (low, high) in enumerate(zip(bins_keV[:-1], bins_keV[1:], strict=True)):
        lo, hi = max(low, floor_keV), min(high, energy_keV)
        if lo < hi:
            bands.append((col, band_panels(lo, hi, absorption_edges)))
    return bands


def _spectral_rules(bands, order):
    return [(col, *band_rule(panels, order)) for col, panels in bands]


def _score_lab_cone(score, outputs, absorbers, directions, solid_angles, rules, photon_tile):
    from pyrite.montecarlo.spectrum._brem_block_setup import brem_block_scope, brem_setup_override

    with brem_setup_override():
        for ray, omega in zip(directions, solid_angles, strict=True):
            for stage, layers in absorbers.items():
                # Photon-independent setup is valid only for this ray and slab.
                with brem_block_scope():
                    for col, energies, weights in rules:
                        for start in range(0, energies.size, photon_tile):
                            tile = slice(start, start + photon_tile)
                            nodes = energies[tile]
                            for field, q in (
                                ("photons", weights[tile]),
                                ("energy_eV", weights[tile] * nodes),
                            ):
                                outputs[f"{stage}_{field}"][:, col] += omega * score(
                                    nodes,
                                    n_hat=ray,
                                    layers=layers,
                                    electron_band_weights=q,
                                )


def _admit_spectral_replay(source_frame, escape_tile, workload, escape_frame="lab"):
    """Select covered FP64 routes for each requested stage."""
    from pyrite._backend import BACKEND, REAL

    stages = {"C": ("source",), "D": ("escape",), "CD": ("source", "escape")}.get(workload)
    frames = ("lab", "electron-relative")
    if stages is None or source_frame not in frames or escape_frame not in frames:
        raise ValueError("unknown spectral replay workload or angular frame")
    cuda_batch = (
        BACKEND.name == "cuda"
        and ("source" not in stages or source_frame == "electron-relative")
        and ("escape" not in stages or escape_tile is not None or escape_frame != "lab")
    )
    if np.dtype(REAL) != np.dtype(np.float64) or (BACKEND.name != "cpu" and not cuda_batch):
        raise ValueError("spectral replay needs FP64 CPU or CUDA with the batched routes")
    return stages


def effective_photon_endpoint(
    rule: str | None,
    workload: str = "CD",
    source_frame: str = "lab",
    escape_frame: str = "lab",
) -> str:
    """Resolve the endpoint-bin photon rule for a replay request.

    ``None`` selects ``"row-clipped"`` when every requested stage uses the
    electron-relative frame, and ``"shared"`` otherwise: lab routes cannot clip.
    """
    stages = {"C": ("source",), "D": ("escape",), "CD": ("source", "escape")}.get(workload, ())
    frames = {"source": source_frame, "escape": escape_frame}
    relative = bool(stages) and all(frames[stage] == "electron-relative" for stage in stages)
    if rule is None:
        return "row-clipped" if relative else "shared"
    if rule not in ("shared", "row-clipped"):
        raise ValueError("photon endpoint rule must be 'shared' or 'row-clipped'")
    if rule == "row-clipped" and not relative:
        raise ValueError("row-clipped photon endpoints need electron-relative C and D routes")
    return rule


def _endpoint_panels(rule, bands, order):
    from ._endpoint_rule import endpoint_panels

    return endpoint_panels(bands, order) if rule == "row-clipped" and bands else None


def validate_escape_route(route, workload, frame):
    """Keep experimental D algorithms explicit in the replay rule."""
    if route not in ("legacy", "packed", "slab"):
        raise ValueError(f"unknown relative escape route: {route!r}")
    if route != "legacy" and ("D" not in workload or frame != "electron-relative"):
        raise ValueError("the escape route requires electron-relative D scoring")


def replay_cone_spectrum(
    segments: Mapping[str, Any],
    *,
    composition: Sequence[tuple[str, float]],
    energy_keV: float,
    center_deg: float,
    half_angle_deg: float,
    bin_edges_eV: Sequence[float],
    bremslib_tables: Mapping[str, Any],
    angular_order: int,
    energy_order: int,
    photon_tile: int,
    chunk: int,
    source_angular_frame: Literal["lab", "electron-relative"] = "lab",
    escape_angle_tile: int | None = None,
    score_floor_eV: float | None = None,
    workload: Literal["C", "D", "CD"] = "CD",
    escape_angular_frame: Literal["lab", "electron-relative"] = "lab",
    survival_order: int | None = None,
    photon_endpoint: Literal["shared", "row-clipped"] | None = None,
    escape_route: Literal["legacy", "packed", "slab"] = "legacy",
) -> dict[str, NDArray[np.float64]]:
    """Score C/D cone spectra on the same captured single-slab rows.

    The four (primary, bin) arrays hold photon counts and summed photon
    energies in eV. The reference reuses production point-direction physics
    and applies positive quadrature weights in eV and sr. Energy refinement
    controls Gauss nodes per panel independently of the number of rays.
    The optional electron-relative C route integrates azimuthal acceptance first.
    D uses the lab-frame quadrature to retain each ray's survival.
    An escape angle tile selects bounded D batching, with fused band scoring on CUDA.
    The electron-relative D route integrates the DDCS rings exactly and
    interpolates survival through ``survival_order`` (default ``angular_order``)
    nodes per ring region. CUDA keeps D scoring and primary reduction on device.
    ``photon_endpoint="row-clipped"`` integrates the bin containing each row's
    kinematic endpoint over ``[low, T]`` on that bin's clipped panels; it needs
    the electron-relative frame for every requested stage and is the default
    there (see :func:`effective_photon_endpoint`). ``"shared"`` keeps one
    node set per bin, whose error at an in-bin endpoint does not fall with
    ``energy_order``.
    """
    from pyrite._physics_fallback import collect_physics_fallbacks
    from pyrite.montecarlo.spectrum._escape_pruning import suspend_escape_pruning
    from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum

    from ._escape_cone import score_escape_cone
    from ._escape_relative import score_escape_relative
    from ._source_cone import score_source_cone

    validate_escape_route(escape_route, workload, escape_angular_frame)
    stages = _admit_spectral_replay(
        source_angular_frame, escape_angle_tile, workload, escape_angular_frame
    )
    endpoint_rule = effective_photon_endpoint(
        photon_endpoint, workload, source_angular_frame, escape_angular_frame
    )
    if min(angular_order, energy_order, photon_tile, chunk) < 1:
        raise ValueError("replay orders and tile sizes must be positive")
    if escape_angle_tile is not None and escape_angle_tile < 1:
        raise ValueError("escape angle tile size must be positive")
    if not math.isfinite(energy_keV) or energy_keV <= 0 or not math.isfinite(center_deg):
        raise ValueError("invalid incident energy or cone axis")
    if not 0.0 < half_angle_deg <= 180.0:
        raise ValueError("cone half-angle must lie in (0, 180] degrees")
    edges = spectral_bin_edges(bin_edges_eV)
    axis = detector_axis(center_deg)
    half_angle = math.radians(half_angle_deg)
    directions, solid_angles = cone_rule(axis, half_angle, angular_order, 2 * angular_order)
    comp, absorbers, cutoff_eV = _coupled_slab(segments, composition)
    absorbers = {stage: absorbers[stage] for stage in stages}
    scores = {
        f"{stage}_{field}": np.zeros((int(segments["Ne"]), edges.size - 1), dtype=np.float64)
        for stage in absorbers
        for field in ("photons", "energy_eV")
    }
    absorption_edges = absorption_edges_keV(comp)
    bands = _spectral_bands(edges, energy_keV, score_floor_eV, absorption_edges)
    rules = _spectral_rules(bands, energy_order)
    energy_bounds = (1e3 * bands[0][1][0][0], 1e3 * bands[-1][1][-1][1]) if bands else None
    endpoint = _endpoint_panels(endpoint_rule, bands, energy_order)
    point_score = partial(
        mc_coupled_brem_spectrum,
        segments,
        cutoff_eV=cutoff_eV,
        bremslib_tables=bremslib_tables,
        composition=comp,
        chunk=chunk,
    )
    with collect_physics_fallbacks(), suspend_escape_pruning():
        if "source" in absorbers and source_angular_frame == "electron-relative":
            score_source_cone(
                segments,
                comp,
                bremslib_tables,
                cutoff_eV,
                axis,
                half_angle,
                rules,
                scores,
                (angular_order, photon_tile, chunk),
                endpoint=endpoint,
            )
            absorbers.pop("source")
        if "escape" in absorbers and escape_angular_frame == "electron-relative":
            absorbers.pop("escape")
            score_escape_relative(
                segments,
                comp,
                bremslib_tables,
                cutoff_eV,
                axis,
                half_angle,
                rules,
                scores,
                (angular_order, survival_order or angular_order, photon_tile, chunk),
                endpoint=endpoint,
                escape_route=escape_route,
                energy_bounds_eV=energy_bounds,
            )
        if "escape" in absorbers and escape_angle_tile is not None:
            score_escape_cone(
                segments,
                comp,
                bremslib_tables,
                cutoff_eV,
                absorbers.pop("escape"),
                directions,
                solid_angles,
                rules,
                scores,
                (escape_angle_tile, photon_tile, chunk),
            )
        if absorbers:
            _score_lab_cone(
                point_score,
                scores,
                absorbers,
                directions,
                solid_angles,
                rules,
                photon_tile,
            )
    return scores


def cone_detector_scores(
    segments: Mapping[str, Any],
    *,
    composition: Sequence[tuple[str, float]],
    energy_keV: float,
    center_deg: float,
    half_angle_deg: float,
    bremslib_tables: Mapping[str, Any],
    rtol: float,
    start: int = 2,
    max_order: int = 32,
) -> dict[str, Any]:
    """Return per-primary cone yields [photons per incident primary] and evidence.

    ``segments`` is one coupled ``simulate_trajectories`` result
    (``radiative_model="bremslib-soft-hard"``) for a single-layer slab. The
    result maps every :func:`~pyrite.perf.comparison.detector_field` (bands
    and their 10 keV totals, both stages) to a ``(Ne,)`` array, plus an
    ``acceptance`` record of the converged quadrature.
    """
    from pyrite.montecarlo.spectrum.brem_events import mc_coupled_brem_spectrum

    comp, absorbers, cutoff_eV = _coupled_slab(segments, composition)
    edges = absorption_edges_keV(comp)
    bands = [
        (band, band_panels(low, min(high, energy_keV), edges) if low < energy_keV else None)
        for band, low, high in DETECTOR_BANDS_KEV
    ]
    n_primaries = int(segments["Ne"])

    def integrand(directions: NDArray[np.float64], order: int) -> NDArray[np.float64]:
        out = np.zeros((directions.shape[0], n_primaries, len(DETECTOR_STAGES) * len(bands)))
        n_energy = ENERGY_NODES_PER_ORDER * order
        rules = [None if p is None else band_rule(p, n_energy) for _b, p in bands]
        for i, n_hat in enumerate(directions):
            for s, stage in enumerate(DETECTOR_STAGES):
                for b, rule in enumerate(rules):
                    if rule is None:
                        continue
                    out[i, :, s * len(bands) + b] = mc_coupled_brem_spectrum(
                        segments,
                        rule[0],
                        cutoff_eV=cutoff_eV,
                        bremslib_tables=bremslib_tables,
                        composition=comp,
                        n_hat=n_hat,
                        layers=absorbers[stage],
                        electron_band_weights=rule[1],
                    )
        return out

    axis = detector_axis(center_deg)
    half_angle = math.radians(half_angle_deg)
    names = [detector_field(stage, band) for stage in DETECTOR_STAGES for band, _p in bands]
    exact_zero = [panels is None for _stage in DETECTOR_STAGES for _band, panels in bands]
    result = converged_cone_scores(
        integrand,
        axis,
        half_angle,
        rtol=rtol,
        exact_zero=exact_zero,
        start=start,
        max_order=max_order,
    )
    scores = {name: result["scores"][:, j] for j, name in enumerate(names)}
    for stage in DETECTOR_STAGES:
        scores[detector_field(stage, "ge10kev")] = sum(
            scores[detector_field(stage, band)] for band, _p in bands
        )
    acceptance = {
        "center_deg": float(center_deg),
        "half_angle_deg": float(half_angle_deg),
        "axis": axis.tolist(),
        "azimuth_convention": AZIMUTH_CONVENTION,
        "solid_angle_sr": cone_solid_angle(half_angle),
        "angular_rule": "Gauss-Legendre in cos(theta) x 2*order periodic azimuth",
        "energy_rule": f"composite Gauss-Legendre, {ENERGY_NODES_PER_ORDER}*order nodes per "
        f"panel, panels split at EPDL2025 photoelectric edges and at most {MAX_PANEL_KEV:g} keV "
        "wide; refined jointly with the angular order",
        "edges_keV": edges,
        "rtol": rtol,
        "order": result["order"],
        "converged": result["converged"],
        "fields": dict(zip(names, result["fields"], strict=False)),
        "estimator": "mc_coupled_brem_spectrum per-electron band weights (BremsLib DDCS)",
        "stages": {
            "source": "at creation into the cone, unit transmission",
            "escape": "uncollided straight-ray Beer-Lambert escape through slab and footprint",
        },
    }
    return {"scores": scores, "acceptance": acceptance}
