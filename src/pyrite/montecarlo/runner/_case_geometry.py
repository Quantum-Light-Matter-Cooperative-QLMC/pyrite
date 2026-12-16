"""Case-only geometry, independent of spectrum replay and streamed scoring."""

import numpy as np

from ..._energy_grid_encoding import decode_energy_grid
from ..groove import SlabGeometry


def _case_geometry(case):
    """Case-determined grids and geometry shared by transport and spectrum.

    Returns ``(E_grid, E_brem, beam_dir, n_hat, groove)``; ``E_grid`` is the
    case's line grid before any automatic resolution.
    """
    E_grid, E_brem, slab = _case_slab(case)
    beam, n_hat = slab.directions()
    return E_grid, E_brem, beam, n_hat, slab.groove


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


def prepared_source(case, geometry, core):
    """Resolve one finite emitter in sample coordinates for every CPU block.

    ADR-0025 and the fixed-prefix rule. Use the same body for charged
    termination and escape. A centred cuboid recovers a finite slab.
    Widths are in mm and the sample front is at z = 0 Å.
    Validation: adaptive-sample-size-stopping, cylinder-scene-boundary
    """
    from ..._backend import xp
    from ..transport._cell_boundary import CellBody
    from ..transport.photon_navigation import PhotonCylinder

    if core != "per-electron" or xp is not np:
        raise ValueError("prepared source requires CPU per-electron transport")
    bodies = geometry._charged_boxes((), None, None, "cpu")
    if len(geometry.paths) != 1 or len(bodies) != 1 or isinstance(bodies[0], CellBody):
        raise ValueError("prepared source requires one convex emitting occurrence")
    body = bodies[0]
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
            "layer_radiators",
            "photon_transport",
            "pair_production_model",
            "channeling",
        )
    ):
        raise ValueError("prepared source requires an isolated unprofiled crystal")
    hx, hy, hz = body.half_extent_ang
    if (
        body.center_ang != (0, 0, hz)
        or not np.array_equal(body.axes, np.eye(3))
        or 2 * hz != case["thickness_ang"]
    ):
        raise ValueError("prepared source must match the centred sample frame and thickness")
    resolved = dict(case)
    for field, half in zip(("crystal_width_mm", "crystal_height_mm"), (hx, hy), strict=True):
        width = half / 5e6
        if case.get(field) is not None and case[field] != width:
            raise ValueError("prepared source footprint mismatch")
        resolved[field] = width
    return resolved, {"_crystal_shape": "cylinder" if isinstance(body, PhotonCylinder) else "prism"}


def transport_source(case, core, engine_options, capture, consumer):
    """Separate the single-source material tables from the prepared escape geometry."""
    from ..transport._photon_geometry import PhotonGeometry

    geometry = case.get("abs_layers")
    if not isinstance(geometry, PhotonGeometry):
        return case, engine_options, {}
    if capture is not None or consumer is not None:
        raise ValueError("prepared source requires retained CPU transport")
    resolved, shape = prepared_source(case, geometry, core)
    return resolved, {**(engine_options or {}), **shape}, {"assembly_digest": geometry.digest}
