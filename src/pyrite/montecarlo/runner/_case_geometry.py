"""Case-only geometry, independent of spectrum replay and streamed scoring."""

import math

import numpy as np

from ..._energy_grid_encoding import decode_energy_grid
from ..groove import SlabGeometry


def _case_geometry(case):
    """Case-determined grids and geometry shared by transport and spectrum.

    Returns ``(E_grid, E_brem, beam_dir, n_hat, groove)``; ``E_grid`` is the
    case's line grid before any automatic resolution.
    Validation: line-energy-dispersion, segment-escape-average
    """
    E_grid, E_brem, slab = _case_slab(case)
    beam, n_hat = _case_directions(case, slab)
    return E_grid, E_brem, beam, n_hat, slab.groove


def _case_directions(case, slab):
    from ..transport._photon_geometry import PhotonGeometry

    beam, n_hat = slab.directions()
    # At zero azimuth the sample polar angle is theta_obs - polar.
    # An exact zero must take the axial assembly path even if the rotation
    # leaves a transverse residual. Preserve every genuinely oblique ray.
    if (
        isinstance(case.get("abs_layers"), PhotonGeometry)
        and slab.azimuth_rad == 0
        and slab.theta_obs_rad == slab.polar_rad
    ):
        n_hat = np.array([0.0, 0.0, 1.0])
    return beam, n_hat


def cone_geometry(case):
    """Detector direction and #1533 polar separation in the common slab frame.

    The angle is atan2(sin, cos) for unit directions, zero for parallel rays.
    Validation: detector-cone-variance-reduction
    """
    beam, n_hat = _case_directions(case, SlabGeometry.from_case(case))
    angle = math.atan2(float(np.linalg.norm(np.cross(beam, n_hat))), float(np.dot(beam, n_hat)))
    return n_hat, angle


def _case_slab(case):
    """Decode grids and resolve the legacy slab once for a runner stage."""
    if "E_grid_line" in case:
        E_grid = decode_energy_grid(case["E_grid_line"])
        E_brem = decode_energy_grid(case["E_grid_brem"])
    else:
        E_grid = decode_energy_grid(case["E_grid"])
        step_b = case.get("brem_step_eV", 10.0)
        E_brem = np.arange(E_grid[0], E_grid[-1] + step_b, step_b)
    return E_grid, E_brem, SlabGeometry.from_case(case)


def prepared_stack(case, geometry):
    """Resolve ordered occurrences to transport layers in Å.

    ADR-0025. A common footprint with touching faces recovers the
    finite multilayer stack. Otherwise only the navigator owns distances.
    Preserve occurrence order for material tables and escape.
    Validation: adaptive-sample-size-stopping, cylinder-scene-boundary
    """
    from ..transport._scene_boundary import SceneBoundary

    bodies = tuple(volume.bounds for volume in geometry._volumes)
    radiators = case.get("layer_radiators")
    if len(bodies) > 1:
        if radiators is None or len(radiators) != len(bodies):
            raise ValueError("prepared stack requires layer_radiators in occurrence order")
        for volume, radiator in zip(geometry._volumes, radiators, strict=True):
            if volume.crystal != (None if radiator is None else radiator["crystal"]):
                raise ValueError("prepared stack radiator crystal mismatch")
    elif radiators is not None:
        raise ValueError("single prepared source requires scalar crystal settings")
    # Preserve the specialized stack, including its interface rounding.
    parts = geometry._charged_boxes((), None, None, "cpu")
    if len(parts) == len(bodies) and _regular_stack(parts, case["thickness_ang"]):
        return parts[0], [
            (
                b.center_ang[2] - b.half_extent_ang[2],
                b.center_ang[2] + b.half_extent_ang[2],
                b.composition,
            )
            for b in parts
        ]
    layers = []
    for body in bodies:
        z, hz = body.center_ang[2], body.half_extent_ang[2]
        front, back = z - hz, z + hz
        if front < 0 or back > case["thickness_ang"]:
            raise ValueError("prepared occurrence outside sample thickness")
        layers.append((front, back, body.composition))
    if layers[0][0] != 0 or layers[-1][1] != case["thickness_ang"]:
        raise ValueError("prepared source must match the sample thickness from z=0")
    first = bodies[0]
    return SceneBoundary(
        first.center_ang, first.axes, first.half_extent_ang, first.composition, geometry
    ), layers


def _regular_stack(parts, thickness):
    from ..transport._cell_boundary import SpanBody
    from ..transport.photon_navigation import PhotonCylinder

    front = 0.0
    for body in parts:
        hx, hy, hz = body.half_extent_ang
        if (
            isinstance(body, SpanBody)
            or body.center_ang != (0, 0, front + hz)
            or body.center_ang[2] - hz != front
            or not np.array_equal(body.axes, np.eye(3))
            or (hx, hy) != parts[0].half_extent_ang[:2]
            or isinstance(body, PhotonCylinder) != isinstance(parts[0], PhotonCylinder)
        ):
            return False
        front = body.center_ang[2] + hz
    return front == thickness


def prepared_source(case, geometry, core):
    """Resolve a finite source stack in sample coordinates for every CPU block.

    ADR-0025 and the fixed-prefix rule. Use the same body for charged
    termination and escape. A centred cuboid recovers a finite slab.
    Widths are in mm and the sample front is at z = 0 Å.
    Validation: adaptive-sample-size-stopping, cylinder-scene-boundary
    """
    from ..._backend import xp
    from ..transport._scene_boundary import SceneBoundary
    from ..transport.photon_navigation import PhotonCylinder

    if core != "per-electron" or xp is not np:
        raise ValueError("prepared source requires CPU per-electron transport")
    body, _ = prepared_stack(case, geometry)
    volume = geometry._volumes[0]
    if (
        volume.crystal != case["crystal"]
        or tuple(map(tuple, case["composition"])) != body.composition
    ):
        raise ValueError("prepared source crystal or composition mismatch")
    if any(
        case.get(key) is not None
        for key in (
            "groove_spacing_ang",
            "photon_transport",
            "pair_production_model",
            "channeling",
        )
    ):
        raise ValueError("prepared source requires an unprofiled source without coupled transport")
    hx, hy, _ = body.half_extent_ang
    resolved = dict(case)
    for field, half in zip(("crystal_width_mm", "crystal_height_mm"), (hx, hy), strict=True):
        width = half / 5e6
        if case.get(field) is not None and case[field] != width:
            raise ValueError("prepared source footprint mismatch")
        resolved[field] = width
    if isinstance(body, SceneBoundary):
        if (
            case.get("inelastic_model") is not None
            or case.get("secondary_threshold_eV") is not None
        ):
            raise ValueError("prepared scene navigation requires continuous stopping")
        return resolved, {"_crystal_shape": body}
    return resolved, {"_crystal_shape": "cylinder" if isinstance(body, PhotonCylinder) else "prism"}


def transport_source(case, core, engine_options, capture, consumer):
    """Separate the material tables from the prepared escape geometry."""
    from ..transport._photon_geometry import PhotonGeometry

    geometry = case.get("abs_layers")
    if not isinstance(geometry, PhotonGeometry):
        return case, engine_options, {}
    if capture is not None or consumer is not None:
        raise ValueError("prepared source requires retained CPU transport")
    resolved, shape = prepared_source(case, geometry, core)
    return resolved, {**(engine_options or {}), **shape}, {"assembly_digest": geometry.digest}
