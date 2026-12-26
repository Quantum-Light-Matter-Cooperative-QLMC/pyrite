"""One coherent optical measurement per complete transport, on an independent grid.

Validation: cherenkov-tr-component-accounting
"""

from dataclasses import asdict

import numpy as np

from ..._cherenkov_config import OPTICAL_GRID_EV, Cherenkov, optical_inputs
from ..._energy_grid_encoding import decode_energy_grid
from ..._optical_payload import optical_content_sha256
from ..spectrum._cherenkov_accounting import _require_joint_ownership
from ..spectrum._cherenkov_disk_feedback import _screened_disk_passages
from ..spectrum._cherenkov_field import _crossing
from ..spectrum._cherenkov_plane import _joint_downstream_spectrum, _joint_window_spectrum
from ..spectrum.cherenkov_tracks import cherenkov_track_source
from ..spectrum.coherent_population import physical_bunch_electrons


def _support(case, key):
    grid = decode_energy_grid(case[key])
    if grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError(f"optical_joint requires resolved increasing {key}")
    return float(grid[0]), float(grid[-1])


def validate_optical_case(case):
    """Reject unsupported configurations before transport and at replay.

    Chi et al. Eq. (2) already contains both interfaces even below
    threshold. Keep ordinary X-ray production on disjoint grids.
    Validation: cherenkov-tr-component-accounting
    """
    record = case["cherenkov"]
    Cherenkov.from_record(record)
    medium, _ = optical_inputs(record)
    _require_joint_ownership(
        transition_radiation="none" if case.get("transition_radiation") is None else "enabled",
        radiative_model=case.get("radiative_model", "uncoupled"),
        band_eV=medium.band_eV,
        other_bands_eV={
            "characteristic": _support(case, "E_grid_line"),
            "bremsstrahlung": _support(case, "E_grid_brem"),
        },
    )
    if (
        case["crystal"] != medium.transport_medium
        or tuple(map(tuple, case["composition"])) != medium.transport_composition
        or case["thickness_ang"] != 10000
        or case["crystal_width_mm"] != 0.004
        or case["crystal_height_mm"] != 0.004
        or case["tilt_deg"] != 0
        or case["tilt_azim_deg"] != 0
    ):
        raise ValueError("expected a normal 1 µm sio2 slab with 4 × 4 µm transport envelope")
    if (
        case["E0_keV"] not in (175, 230)
        or case["Ne"] != case["Ne_brem"]
        or case.get("energy_model") != "midpoint"
        or case.get("cxr_source") != "none"
    ):
        raise ValueError(
            "cherenkov requires 175 or 230 keV, equal fixed counts, midpoint and CXR off"
        )
    for key in (
        "beam_fwhm_mm",
        "beam_fwhm_y_mm",
        "transverse_distribution",
        "gdf_source",
        "energy_spread_frac",
        "abs_layers",
        "layer_radiators",
        "groove_spacing_ang",
        "channeling",
        "photon_transport",
        "brem_file",
        "secondary_threshold_eV",
        "adaptive_precision",
        "entry_sampling",
        "cone_split",
        "transport_mode",
        "straggling",
        "inelastic_model",
        "line_grid_policy",
        "coherent_emission",
        "temporal_profile",
    ):
        if case.get(key) is not None:
            raise ValueError(
                f"unsupported cherenkov setting {key}, use a centered continuous-loss primary"
            )
    physical_bunch_electrons(case)


def _require_window_path(path, energy_keV):
    """Keep every passage within the matched, finite-disk aperture study.

    See cherenkov-bent-disk for the stress paths beyond both empirical
    cuts. The wider analytic energy screen alone cannot qualify a window.
    The norm on a straight transport row is maximal at an endpoint.

    Validation: cherenkov-bent-disk
    """
    rows, order, _ = _crossing(path, 0.001)
    first = order[0]
    if (
        np.linalg.norm(rows.start_ang[first]) > 1e-8
        or np.linalg.norm(rows.direction[first, :2]) > 1e-12
        or rows.kinetic_start_keV[first] != energy_keV
        or not np.allclose(
            rows.kinetic_start_keV[order[1:]], rows.kinetic_end_keV[order[:-1]], rtol=0, atol=1e-10
        )
    ):
        raise ValueError(
            "optical window requires centered, normal entry and continuous loss at the declared energy"
        )
    direction = rows.direction[:, :2]
    start = rows.start_ang[:, :2]
    end = start + rows.length_ang[:, None] * direction
    if np.any(np.linalg.norm(direction, axis=1) > 0.30) or np.any(
        np.linalg.norm(np.vstack((start, end)), axis=1) > 2000
    ):
        raise ValueError(
            "optical window requires transverse direction cosine ≤0.30 and radius ≤0.20 µm"
        )


def _host_rows(segments):
    from ..._backend import BACKEND

    keys = (
        "electron_id",
        "layer",
        "event_kind",
        "t_start_ang",
        "r_mid",
        "v_hat",
        "L_ang",
        "E_start_keV",
        "E_end_keV",
        "track_id",
        "generation",
        "channeling_zone",
        "vacuum_elec_id",
    )
    rows = {key: BACKEND.to_cpu(segments[key]) for key in keys if segments.get(key) is not None}
    for key in ("Ne", "secondary_tracks"):
        if key in segments:
            rows[key] = segments[key]
    return rows


def cached_optical(case, transport):
    """Score once for all scalar and directional views of this transport."""
    if case.get("cherenkov") is None:
        return None
    validate_optical_case(case)
    if "_optical" not in transport:
        transport["_optical"] = _score(case, _host_rows(transport["segs"]))
    score = transport["_optical"]
    if (
        score["digest"] != case["cherenkov"]["digest"]
        or score["n_incident"] != case["Ne"]
        or score["electrons_per_pulse"] != physical_bunch_electrons(case)
    ):
        raise ValueError("optical transport cached for different inputs")
    return score


def _score(case, rows):
    """Sum Chi et al. Eq. (2) intensities over independent primaries.

    The isolated pulse population multiplies accepted light once, after
    incident-primary normalization. Subthreshold internal yield is zero
    even when the finite slab radiates. Each path passes the total energy
    check before contributing. Neither projection adds energy to the field.

    Validation: cherenkov-tr-component-accounting
    """
    from ..._backend import BACKEND, xp

    record = case["cherenkov"]
    medium, detector = optical_inputs(record)
    count = int(case["Ne"])
    passages = _screened_disk_passages(
        rows, medium, n_incident=count, thickness_mm=0.001, radius_mm=0.002
    )
    for primary, path in enumerate(passages):
        try:
            _require_window_path(path, case["E0_keV"])
        except ValueError as exc:
            raise ValueError(f"electron_id={primary}: {exc}") from exc
    grid = OPTICAL_GRID_EV
    source = cherenkov_track_source(rows, medium, grid, n_incident=count)
    joint = xp.zeros(grid.size, dtype=xp.float64)
    collected = xp.zeros_like(joint)
    for path in passages:
        joint += _joint_downstream_spectrum(path, medium, grid, xp=xp)
        collected += _joint_window_spectrum(
            path, medium, grid, distance_um=record["distance_um"], xp=xp
        )
    collected /= count
    joint /= count
    population = physical_bunch_electrons(case)
    reading = detector.predict(
        xp.asarray(grid), collected * population, repetition_hz=case.get("rep_rate_hz")
    )
    escaped = BACKEND.to_cpu(joint)
    score = dict(
        digest=record["digest"],
        energy_eV=grid.copy(),
        n_incident=count,
        units="photons/(incident primary eV)",
        cherenkov_internal=source.photons_per_eV,
        optical_joint=escaped,
        optical_joint_domain="downstream hemisphere, infinite-film estimate",
        downstream_eV_per_primary=float(np.trapezoid(escaped * grid, grid)),
        electrons_per_pulse=population,
        collected=BACKEND.to_cpu(collected),
        optical_detected=asdict(reading),
    )
    score["content_sha256"] = optical_content_sha256(score)
    return score
