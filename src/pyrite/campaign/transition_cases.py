"""Per-case transition-radiation record (#103) and shell-ionization model (#92).

``Physics(transition_radiation="history" | "bunch")`` adds one
``transition_radiation`` record to every lowered case; ``Case`` validation then
refuses the per-case combinations the component does not support (grooved
faces, adaptive precision, temporal profiles, non-midpoint integration).
"""

from __future__ import annotations

from dataclasses import replace

from .._mixed_elastic_policy import mixed_case_keys
from .._numerics import Physics
from ..montecarlo.case import Case, transition_case_record


def resolve_shell_ionization(cases: list[Case], physics: Physics) -> list[Case]:
    """Record the opt-in Bote--Salvat ionization model (#92); EEDL leaves cases unchanged.

    Validation: bote-salvat-ionization-backend
    """
    if physics.shell_ionization_model == "eedl":
        return cases
    return [replace(case, shell_ionization_model=physics.shell_ionization_model) for case in cases]


def resolve_transport_mode(cases: list[Case], physics: Physics) -> list[Case]:
    """Record opt-in mixed elastic transport (#894); the default adds no keys.

    Validation: mixed-elastic-split
    """
    keys = mixed_case_keys(
        physics.transport_mode, physics.mixed_c1, physics.mixed_c2, physics.mixed_max_step_um
    )
    return [replace(case, **keys) for case in cases] if keys else cases


def resolve_transition_radiation(cases: list[Case], physics: Physics) -> list[Case]:
    """Attach the TR record to every case; ``"none"`` returns ``cases`` unchanged."""
    if physics.transition_radiation == "none":
        return cases
    record = transition_case_record(physics.transition_radiation)
    if physics.transition_radiation == "two-beam":
        record["lattice_origin_ang"] = list(
            physics.transition_lattice_origin_ang or (0.0, 0.0, 0.0)
        )
    return [replace(case, transition_radiation=record) for case in cases]


def resolve_dynamical_diffraction(case: Case) -> Case:
    """Use the joint field only where both central-ray Born tests trip.

    Source: kinematic-validity-envelope. Zero coupling leaves the requested
    case unchanged. A central ray cannot certify the full acceptance.

    Validation: photon-dynamical-selection
    """
    from .kinematic_validity import case_kinematic_validity, warn_kinematic_validity

    record = case.get("transition_radiation") or {}
    if record.get("model") == "two-beam" or case.get("cxr_source") == "none":
        return case
    if record.get("coherence") != "bunch" and _joint_geometry(case):
        reflections = case_kinematic_validity(case)["reflections"]
        if any(r.get("photon_mixing") and r.get("extinction_reachable") for r in reflections):
            try:
                return replace(case, transition_radiation=transition_case_record("two-beam"))
            except ValueError:
                # Case validation owns incompatible transport and scoring options.
                warn_kinematic_validity(case)
        return case
    warn_kinematic_validity(case)
    return case


def _joint_geometry(case: Case) -> bool:
    """Exclude lateral exits, grazing incidence and competing scoring routes."""
    import numpy as np

    from ..montecarlo.geometry import tilted_geometry

    if any(
        case.get(key) is not None
        for key in (
            "crystal_width_mm",
            "crystal_height_mm",
            "cxr_fiber",
            "photon_transport",
            "line_roulette",
            "cone_split",
        )
    ):
        return False
    _, direction = tilted_geometry(
        case["theta_obs_rad"], np.deg2rad(case["tilt_deg"]), np.deg2rad(case["tilt_azim_deg"])
    )
    return abs(direction[2]) >= 1e-12
