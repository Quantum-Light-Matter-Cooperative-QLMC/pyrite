"""Explicit host charged continuation through disjoint photon-scene bodies.

Material stages retain escaped phase space; this scheduler flies those rows
through vacuum to the next body. Production preparation owns catalog material
resolution and pins; this owner accepts explicit body-local resources.
"""

from dataclasses import dataclass, replace

import numpy as np

from ._cell_boundary import RayBody, SpanBody, entry_points, first_span
from ._cell_grid import filter_cells
from ._photon_geometry import PhotonGeometry
from .pair_production import PAIR_THRESHOLD_EV
from .photon_charged_escape import join_charged_exits
from .photon_coupling import ChargedStageResult, stage_seed
from .photon_feedback import _charged_rows, _join_emissions, cascade_feedback_stage
from .photon_histories import POSITRON
from .photon_navigation import (
    PhotonCylinder,
    _BooleanRegion,
    _cylinder_local,
    _scene_intervals,
    validate_photon_regions,
)

_PER_LAYER = ("stopping_tables", "inelastic_materials", "elastic_tables")


@dataclass(frozen=True)
class _Region:
    stage: object
    origin: np.ndarray
    axes: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    radius: float | None = None
    cells: SpanBody | None = None

    def local_rows(self, rows):
        """Body-local rows clipped into the box, and radially into a cylinder.

        Validation: cylinder-scene-boundary
        """
        # The navigator already selected a nonempty material interval.
        # Roundoff in a rotated boundary transform must not make that
        # entry miss the kernel's exact local footprint admission.
        offset = rows["position_ang"] - self.origin
        if self.radius is None:
            position = np.clip(offset @ self.axes.T, self.lower, self.upper)
            direction = rows["direction"] @ self.axes.T
        else:
            position = np.clip(_cylinder_local(self.axes, offset), self.lower, self.upper)
            direction = _cylinder_local(self.axes, rows["direction"])
            _clip_radially(position, self.radius)
        return {**rows, "position_ang": position, "direction": direction}

    def cell_ray(self, position, direction):
        """Identical reduction order for full queues and launch subsets.

        ADR-0025. Orthogonal projection preserves the chord in Å.
        Identity axes leave directions unchanged. Validation: photon-charged-reentry
        """
        return (
            np.einsum("ij,kj->ik", position - self.origin, self.axes),
            np.einsum("ij,kj->ik", direction, self.axes),
        )

    def enter(self, rows, distance, previous):
        shape = self.cells
        if isinstance(shape, SpanBody):
            p, d = self.cell_ray(rows["position_ang"], rows["direction"])
            position = entry_points(shape, p, d, distance, previous)
            _cross_gap(rows, distance)
            return {**rows, "position_ang": position, "direction": d}
        _cross_gap(rows, distance)
        return self.local_rows(rows)

    def world_rows(self, rows):
        return {
            **rows,
            "position_ang": rows["position_ang"] @ self.axes + self.origin,
            "direction": rows["direction"] @ self.axes,
        }


@dataclass(frozen=True)
class SceneFeedbackStage:
    """Bounded charged queue over target layers, vacuum gaps and filter boxes.

    Every boundary exit is a continuation, including escaping shell and Auger
    daughters. The nearest positive material interval owns the next launch;
    vacuum changes only position. Material visits use fresh lineage-keyed
    streams, not replayed flight draws. The unchanged single-stack stage is
    still available separately. Exceeding the crossing cap raises.

    CPU/CUDA selection is explicit: CUDA navigation uses the shared binary64
    clipping equations on device and every material visit uses the CUDA charged
    core. Lineage, phase-space transforms, scheduling and ledgers remain host
    controlled. CUDA admission never falls back to CPU, even for empty batches.

    Source: PENELOPE-2024 §1.4.4 interface continuation and Chapter 7 §7.1
    secondary stack. Assumptions: disjoint analytic bodies, no fields or
    interactions in vacuum, inherited condensed charged transport. Energies
    are eV, positions Å. A miss escapes; zero gap gives a direct interface.
    A :class:`PhotonCylinder` body runs the CPU charged core with its
    circular side; its local entry is clipped radially as boxes are clipped.
    Validation: photon-charged-reentry, cylinder-scene-boundary
    """

    layers: tuple
    boxes: tuple
    regions: tuple
    material_indices: tuple
    width_ang: float | None
    height_ang: float | None
    max_crossings: int = 64
    backend: str = "cpu"
    assembly_digest: str | None = None
    transports_positrons = True
    navigation_boxes: tuple | None = None

    @property
    def photon_cutoff_eV(self):
        return self.regions[0].stage.photon_cutoff_eV

    @property
    def threshold_eV(self):
        return self.regions[0].stage.threshold_eV

    def validate_geometry(self, layers, boxes, width_ang, height_ang):
        if isinstance(layers, PhotonGeometry):
            if layers.digest != self.assembly_digest:
                raise ValueError("charged stage must match the prepared assembly digest")
            boxes = layers._charged_boxes(boxes, width_ang, height_ang, self.backend)
            layers = ()
        if (
            tuple(layers) != self.layers
            or tuple(boxes) != self.boxes
            or width_ang != self.width_ang
            or height_ang != self.height_ang
        ):
            raise ValueError("charged and photon stages must use the same scene geometry")

    def _next(self, rows, previous=None):
        xp = np
        if self.backend == "cuda":
            from ..._backend import select_cupy_backend

            xp = select_cupy_backend().xp
        position, direction = xp.asarray(rows["position_ang"]), xp.asarray(rows["direction"])
        rays = _scene_intervals(
            position,
            direction,
            self.layers,
            self.navigation_boxes or self.boxes,
            self.width_ang,
            self.height_ang,
            xp=xp,
        )
        for j, box in enumerate(self.navigation_boxes or self.boxes):
            if isinstance(box, SpanBody):
                rays.end[:, len(self.layers) + j] = 0
        chosen, distance = rays.next_material(self.material_indices, previous)
        for index, region in enumerate(self.regions):
            if region.cells is None:
                continue
            body = region.cells
            cells = None if isinstance(body, RayBody) else np.asarray(body.cells)
            origins, directions = region.cell_ray(position, direction)
            for row, p in enumerate(origins):
                past = previous is not None and previous[row] == index
                if isinstance(body, RayBody):
                    start, _ = body.span(p, directions[row], past)
                else:
                    start, _, _ = first_span(cells, p, directions[row], past)
                if start < distance[row]:
                    chosen[row], distance[row] = index, start
        from .secondaries import _host

        return _host(chosen), _host(distance)

    def contains(self, rows):
        """Material ownership includes an entering boundary, excludes an outgoing one."""
        _, distance = self._next(rows)
        return distance == 0.0

    def __call__(self, rows, seed):
        """Substitute each material visit's escape with its next material history.

        Per input: T + 2mc² I(positron) = final escape + deposit + binding +
        photons. Intermediate escape and rest reservoirs cancel once, without
        touching the original source electron. Validation: photon-charged-reentry
        """
        pending = _charged_rows(rows)
        n = len(pending["kinetic_eV"])
        rest = np.where(pending["species"] == POSITRON, PAIR_THRESHOLD_EV, 0.0)
        owners, totals, emitted, final_exits = np.arange(n), np.zeros((4, n)), [], []
        previous = np.full(n, -1)
        for visit in range(self.max_crossings + 1):
            if not len(owners):
                return ChargedStageResult(
                    *totals,
                    _join_emissions(emitted, timed="time_ang" in pending),
                    rest,
                    join_charged_exits(final_exits, timed="time_ang" in pending),
                )
            region, distance = self._next(pending, previous)
            miss = ~np.isfinite(distance)
            escaped = pending["kinetic_eV"] + np.where(
                pending["species"] == POSITRON, PAIR_THRESHOLD_EV, 0.0
            )
            np.add.at(totals[0], owners[miss], escaped[miss])
            final_exits.append({**{k: v[miss] for k, v in pending.items()}, "parent": owners[miss]})
            if np.all(miss):
                return ChargedStageResult(
                    *totals,
                    _join_emissions(emitted, timed="time_ang" in pending),
                    rest,
                    join_charged_exits(final_exits, timed="time_ang" in pending),
                )
            if visit == self.max_crossings:
                raise RuntimeError("charged scene feedback exceeded max_crossings")
            next_parts, next_owners, next_regions = [], [], []
            for index, body in enumerate(self.regions):
                select = np.flatnonzero(~miss & (region == index))
                if not len(select):
                    continue
                part = {k: v[select].copy() for k, v in pending.items()}
                local = body.enter(part, distance[select], previous[select] == index)
                result = body.stage(local, stage_seed(seed, visit))
                _check_visit_balance(result, local)
                owner = owners[select]
                for term, name in enumerate(("deposited_eV", "binding_eV", "radiated_eV"), 1):
                    np.add.at(totals[term], owner, getattr(result, name))
                photons = body.world_rows(result.photons)
                emitted.append({**photons, "parent": owner[photons["parent"]]})
                exits = body.world_rows(result.escaped_particles)
                next_owners.append(owner[exits["parent"]])
                next_parts.append(exits)
                next_regions.append(np.full(len(exits["parent"]), index))
            pending = {k: np.concatenate([p[k] for p in next_parts]) for k in pending}
            owners = np.concatenate(next_owners)
            previous = np.concatenate(next_regions)
        raise AssertionError("unreachable charged queue state")


def _clip_radially(position, radius):
    """Scale rows outside ``radius`` onto it, then step inward until admitted.

    ``radius`` is the charged kernel's own radius (after its mm round trip),
    and the closed admission is ``hypot(x, y) <= radius``; rescaling alone can
    leave a row one ulp outside. Validation: cylinder-scene-boundary
    """
    rho = np.hypot(position[:, 0], position[:, 1])
    outside = rho > radius
    position[outside, :2] *= (radius / rho[outside])[:, None]
    for _ in range(64):
        outside = np.hypot(position[:, 0], position[:, 1]) > radius
        if not outside.any():
            return
        position[outside, :2] = np.nextafter(position[outside, :2], 0.0)
    raise AssertionError("radial clip did not converge")


def _cross_gap(rows, distance):
    """Advance at constant charged speed in a field-free vacuum gap.

    Source: velocity definition, dt = ds/v, with the existing relativistic
    beta(T) relation. A zero-length gap leaves the position and clock intact.
    Validation: photon-mc-arrival-time.
    """
    rows["position_ang"] += distance[:, None] * rows["direction"]
    if "time_ang" in rows:
        from .kinematics import beta_from_keV

        beta = beta_from_keV(rows["kinetic_eV"] * 1e-3)
        if np.any((distance > 0.0) & (beta <= 0.0)):
            raise ValueError("a charged particle at rest cannot cross a vacuum gap")
        rows["time_ang"] += np.divide(
            distance, beta, out=np.zeros_like(distance), where=distance > 0.0
        )


def _check_visit_balance(result: ChargedStageResult, rows):
    """Reject dropped launches or exits before substituting a material visit.

    Roundoff allowance matches the inherited charged feedback ledger checks.
    Validation: photon-charged-reentry
    """
    n = len(rows["kinetic_eV"])
    incident = rows["kinetic_eV"] + np.where(rows["species"] == POSITRON, PAIR_THRESHOLD_EV, 0.0)
    total = result.escaped_eV + result.deposited_eV + result.binding_eV + result.radiated_eV
    if not np.allclose(total, incident, rtol=2e-12, atol=1e-8):
        raise RuntimeError("charged material visit failed energy closure")
    exits = result.escaped_particles
    if exits is None:
        raise RuntimeError("charged material visit did not retain escaped phase space")
    budget = exits["kinetic_eV"] + np.where(exits["species"] == POSITRON, PAIR_THRESHOLD_EV, 0.0)
    escaped = np.bincount(exits["parent"], weights=budget, minlength=n)
    if not np.allclose(escaped, result.escaped_eV, rtol=2e-12, atol=1e-8):
        raise RuntimeError("charged material escape phase space failed energy closure")


def _scene_inputs(layers, boxes, width_ang, height_ang, backend, transport):
    """Resolve one ordered geometry and normalize the single-material shorthand.

    Validation: photon-charged-reentry, photon-charged-coupling
    """
    if isinstance(transport.get("inelastic_materials"), str):
        transport["inelastic_materials"] = [transport["inelastic_materials"]]
    if not isinstance(layers, PhotonGeometry):
        return layers, boxes, None
    bodies, owners = layers._charged_layout(boxes, width_ang, height_ang, backend)
    layers._check_materials(transport.get("inelastic_materials"))
    if len(bodies) != len(layers.paths):
        # The caller supplies resources in occurrence order. Components
        # retain references to those tables, not independent material pins.
        for name in _PER_LAYER:
            values = transport.get(name)
            if values is not None:
                if len(values) != len(layers.paths):
                    raise ValueError(f"{name} must cover each assembly occurrence once")
                transport[name] = [values[i] for i in owners]
    return (), bodies, layers.digest


def scene_feedback_stage(
    layers,
    *,
    boxes=(),
    photon_cutoff_eV,
    width_ang=None,
    height_ang=None,
    max_crossings=64,
    backend="cpu",
    **transport,
):
    """Build explicit reference stages for every non-vacuum slab and box.

    A prepared CPU assembly replaces layers and boxes. It can contain
    transport boxes (including verified STL cuboids), Boolean combinations of translated boxes
    that form separated boxes in a common rigid frame or connected
    axis-aligned cells, reviewed STL shells, spheres, quadrics and
    curved differences on the CPU per-electron core,
    and rigidly placed finite cylinders, including unions separated by
    resolved gaps along lab axes, local bounding box normals or cross
    products of box edges. Two rods may also clear one another by
    projected disk and cap supports.
    General ray queries run the event loop in Python. A filled
    common-frame cylinder keeps its specialized compiled boundary.
    Supply materials and tables in occurrence order and pass the same
    geometry to track_coupled_histories.
    Per-layer table/material lists cover all target layers (including empty
    ones), followed by all boxes. Each material body gets its own local
    contiguous stage, preserving its composition and table ownership. No
    field acts in gaps. Production filter feedback uses this stage after
    resolving each catalog material and pinning its electron/positron tables.
    A :class:`PhotonCylinder` box selects the CPU charged cylinder footprint;
    an omitted or ``"auto"`` ``transport_core`` runs it per-electron.
    Validation: photon-charged-reentry, cylinder-scene-boundary
    """
    layers, boxes, digest = _scene_inputs(layers, boxes, width_ang, height_ang, backend, transport)
    navigation = _admit_scene_backend(backend, transport, boxes)
    owned = ("layers", "thickness_ang", "crystal_width_mm", "crystal_height_mm", "groove")
    for name in (*owned, "_crystal_shape"):
        if transport.get(name) is not None:
            raise ValueError(f"{name} is owned by the charged scene geometry")
    validate_photon_regions(layers, boxes, width_ang=width_ang, height_ang=height_ang)
    if type(max_crossings) is not int or max_crossings < 1:
        raise ValueError("max_crossings must be a positive integer")
    count = len(layers) + len(boxes)
    for name in _PER_LAYER:
        if transport.get(name) is not None and len(transport[name]) != count:
            raise ValueError(f"{name} must cover target layers followed by boxes")
    regions, indices = [], []
    for index, spec in enumerate(_body_specs(layers, navigation, width_ang, height_ang)):
        origin, axes, thickness, width, height, composition, radius, cell_body = spec
        if not composition:
            continue
        kw = dict(transport)
        for name in _PER_LAYER:
            if kw.get(name) is not None:
                kw[name] = [kw[name][index]]
        stage = cascade_feedback_stage(
            [(0.0, thickness, composition)],
            photon_cutoff_eV=photon_cutoff_eV,
            width_ang=width,
            height_ang=height,
            **kw,
        )
        if cell_body is not None or radius is not None:
            stage = _shaped_stage(stage, cell_body)
        sizes = [stage.base.transport[f"crystal_{axis}_mm"] for axis in ("width", "height")]
        half = [np.inf if size is None else size * 1e7 / 2 for size in sizes]
        regions.append(
            _Region(
                replace(stage, retain_exits=True),
                origin,
                axes,
                np.array([-half[0], -half[1], 0.0]),
                np.array([half[0], half[1], thickness]),
                None if radius is None else half[0],  # the kernel's admitted radius
                cell_body,
            )
        )
        indices.append(index)
    if not regions:
        raise ValueError("charged scene feedback requires at least one material body")
    return SceneFeedbackStage(
        tuple(layers),
        tuple(boxes),
        tuple(regions),
        tuple(indices),
        width_ang,
        height_ang,
        max_crossings,
        backend,
        digest,
        navigation,
    )


def _shaped_stage(stage, cell_body):
    """Only this owner supplies the validated private CPU footprint."""
    kw = dict(stage.base.transport, _crystal_shape=cell_body or "cylinder")
    if kw.get("transport_core", "auto") == "auto":
        kw["transport_core"] = "per-electron"
    if cell_body is not None and kw["transport_core"] != "per-electron":
        raise ValueError("cell boundaries require CPU per-electron transport")
    return replace(stage, base=replace(stage.base, transport=kw))


def _body_specs(layers, boxes, width_ang, height_ang):
    """Local frame origin/axes, thickness, footprint, composition and radius per body.

    Validation: cylinder-scene-boundary
    """
    specs = [
        (
            np.array([0.0, 0.0, top]),
            np.eye(3),
            bottom - top,
            width_ang,
            height_ang,
            comp,
            None,
            None,
        )
        for top, bottom, comp in layers
    ]
    for box in boxes:
        axes, half = np.asarray(box.axes), np.asarray(box.half_extent_ang)
        origin = np.asarray(box.center_ang) - half[2] * axes[2]
        radius = box.radius_ang if isinstance(box, PhotonCylinder) else None
        specs.append(
            (
                origin,
                axes,
                2 * half[2],
                2 * half[0],
                2 * half[1],
                box.composition,
                radius,
                box if isinstance(box, SpanBody) else None,
            )
        )
    return specs


def _admit_scene_backend(backend, transport, boxes=()):
    """Require the requested device and matching charged core before geometry setup."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("charged scene backend must be cpu or cuda")
    if backend == "cuda" and any(isinstance(box, (_BooleanRegion, SpanBody)) for box in boxes):
        raise ValueError("Boolean filters require CPU charged feedback")
    if backend == "cuda" and any(isinstance(box, PhotonCylinder) for box in boxes):
        raise ValueError("charged transport through cylindrical bodies is CPU-only")
    if backend == "cuda":
        from ..._backend import select_cupy_backend

        select_cupy_backend()  # explicit admission, including an empty input population
        transport["transport_core"] = "cuda"
    elif transport.get("transport_core") == "cuda":
        raise ValueError("CUDA charged core requires backend='cuda'")
    return tuple(filter_cells(box) if isinstance(box, _BooleanRegion) else box for box in boxes)
