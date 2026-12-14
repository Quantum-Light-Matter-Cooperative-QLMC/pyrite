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


def resolve_dynamical_diffraction(case: Case, directions=None) -> Case:
    """Use the joint field when requested or when both Born tests trip.

    Source: kinematic-validity-envelope and photon-reflection-isolation.
    Automatic zero-coupling cases preserve the requested planar TR policy.
    A multi-reflection request additionally requires pairwise isolation.

    Validation: photon-dynamical-selection
    """
    from .kinematic_validity import case_kinematic_validity, warn_kinematic_validity

    record = case.get("transition_radiation")
    explicit = (record or {}).get("model") == "two-beam"
    if case.get("photon_reflection_isolation") is not None or case.get("cxr_source") == "none":
        return case
    if explicit:
        return _resolve_isolated_joint(case, case, transition_case_record("history"), directions)
    if (record or {}).get("coherence") == "bunch" or not _joint_geometry(case):
        warn_kinematic_validity(case)
        return case
    reflections = case_kinematic_validity(case)["reflections"]
    if not any(r.get("photon_mixing") and r.get("extinction_reachable") for r in reflections):
        return case
    try:
        joint = replace(case, transition_radiation=transition_case_record("two-beam"))
    except ValueError:
        # Case validation owns incompatible transport and scoring options.
        warn_kinematic_validity(case)
        return case
    return _resolve_isolated_joint(case, joint, record, directions)


def _resolve_isolated_joint(original, joint, fallback, directions):
    from ..montecarlo.runner._case_geometry import _case_geometry
    from ..montecarlo.runner.dtr_emission import (
        _radiator,
        isolation_decision,
        warn_isolation,
    )

    _, radiator = _radiator(joint)
    if len({tuple(hkl) for hkl in radiator["hkl_list"]}) < 2:
        return joint
    energy, _, _, central, _ = _case_geometry(joint)
    extra = None if directions is None else directions()
    support = [central] if extra is None else extra
    decision = isolation_decision(joint, energy, support, fallback)
    if decision["status"] == "isolated":
        return replace(joint, photon_reflection_isolation=decision)
    warn_isolation(original, decision)
    resolved = original
    if (original.get("transition_radiation") or {}).get("model") == "two-beam":
        resolved = replace(original, transition_radiation=fallback)
    return replace(resolved, photon_reflection_isolation=decision)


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
            "cxr_stokes",
        )
    ):
        return False
    _, direction = tilted_geometry(
        case["theta_obs_rad"], np.deg2rad(case["tilt_deg"]), np.deg2rad(case["tilt_azim_deg"])
    )
    return abs(direction[2]) >= 1e-12
