"""Host first-collision navigation for the optional photon tracker (#341).

The CPU photon history queue supplies explicit draws. Clipping and collision
selection use sample-frame coordinates, matching the analytic stack geometry.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..._native_cpu import load_native_cpu
from ..._util.env import env_value
from ...materials.photon_cross_sections import (
    EPDL_E_MAX_EV,
    EPDL_E_MIN_EV,
    PHOTON_CHANNELS,
    photon_cross_sections_ang2,
)
from ..geometry import validate_transverse_dimensions
from ._region_intervals import RegionIntervals

PHOTON_CHANNEL_ORDER = tuple(PHOTON_CHANNELS)


def _load_photon_navigation_cpu():
    if env_value("PYRITE_FERRITE_PHOTON_NAVIGATION") != "1":
        return None
    native = load_native_cpu(force=True)
    if not all(
        callable(getattr(native, name, None))
        for name in ("photon_clip_axes", "photon_collision_distances")
    ):
        raise RuntimeError("The pyrite-ferrite wheel needs the photon navigation kernels.")
    return native


def _packed_f64(array):
    return np.require(array, dtype=np.float64, requirements=("C", "A"))


def _host_clip_axes(origins, directions, bounds, k, *, xp=np):
    native = _load_photon_navigation_cpu()
    # Keep NumPy promotion for extended-precision layer faces.
    if native is None or any(
        np.result_type(origins, lower, upper) != np.dtype(float) for _, lower, upper in bounds
    ):
        return _clip_axes(origins, directions, bounds, k, xp=xp)
    packed_bounds = [
        (axis, _packed_f64(np.atleast_1d(lower)), _packed_f64(np.atleast_1d(upper)))
        for axis, lower, upper in bounds
    ]
    return native.photon_clip_axes(_packed_f64(origins), _packed_f64(directions), packed_bounds, k)


def _validate_layers(layers: Sequence) -> None:
    """Require ordered, non-overlapping slabs and finite number densities."""
    previous = -np.inf
    for top, bottom, composition in layers:
        if not np.isfinite([top, bottom]).all() or top < previous or bottom <= top:
            raise ValueError("layers must be finite, ordered and non-overlapping with top < bottom")
        previous = bottom
        for _, density in composition:
            if not np.isfinite(density) or density < 0.0:
                raise ValueError("number densities must be finite and non-negative")


def _validate_rays(origins, directions):
    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)
    if origins.ndim != 2 or origins.shape[1] != 3 or directions.shape != origins.shape:
        raise ValueError("origins and directions must both have shape (N, 3)")
    if not np.isfinite(origins).all() or not np.isfinite(directions).all():
        raise ValueError("origins and directions must be finite")
    if not np.allclose(np.linalg.norm(directions, axis=1), 1.0, rtol=0.0, atol=1e-12):
        raise ValueError("directions must be unit vectors")
    return origins, directions


def ray_layer_intervals(
    origins, directions, layers: Sequence, *, width_ang=None, height_ang=None
) -> tuple[np.ndarray, np.ndarray]:
    """Forward entry/exit distances [Å] for each ray and layer, shape ``(N, K)``.

    Layers are ``(top_ang, bottom_ang, [(element, density_ang3), ...])`` in
    increasing z; gaps and empty compositions represent vacuum. The common
    footprint is centered on x=y=0. Both transverse sizes must be supplied
    together, or both omitted for infinite slabs. Outside origins are never
    clamped; a miss or tangency has zero path length. For parallel rays an
    axis interval is half-open [lower, upper), giving shared faces one owner.
    Non-parallel boundary rays belong to the material they enter, with no
    artificial displacement. No rotation, grooves, or overlapping bodies.

    Source: analytic ray/box slab intersection; PENELOPE-2024 §1.4.4
    interface continuation. Vacuum or zero intersection gives zero depth.
    Validation: photon-channel-first-interaction
    """
    origins, directions = _validate_rays(origins, directions)
    _validate_layers(layers)
    width_ang, height_ang = validate_transverse_dimensions(width_ang, height_ang, unit="Ang")
    return _layer_intervals(
        origins, directions, layers, width_ang, height_ang, clip=_host_clip_axes
    )


def _clip_axes(origins, directions, bounds, k: int, *, xp=np):
    """Intersect forward rays with per-axis [lower, upper) bands for K bodies.

    Validation: photon-scene-navigation
    """
    shape = (origins.shape[0], k)
    start, end = xp.zeros(shape), xp.full(shape, np.inf)
    for axis, lower, upper in bounds:
        coordinate, direction = origins[:, axis, None], directions[:, axis, None]
        parallel = direction == 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (lower - coordinate) / direction, (upper - coordinate) / direction
        inside = (coordinate >= lower) & (coordinate < upper)
        near = xp.where(parallel, -np.inf, xp.minimum(a, b))
        far = xp.where(parallel, xp.where(inside, np.inf, -np.inf), xp.maximum(a, b))
        start, end = xp.maximum(start, near), xp.minimum(end, far)
    hit = end > start
    return xp.where(hit, start, 0.0), xp.where(hit, end, 0.0)


def _layer_intervals(origins, directions, layers, width_ang, height_ang, *, xp=np, clip=_clip_axes):
    """Clip validated rays/layers on the selected array backend."""
    bounds = [
        (2, xp.asarray([layer[0] for layer in layers]), xp.asarray([layer[1] for layer in layers]))
    ]
    if width_ang is not None:
        assert height_ang is not None  # validated as a pair above
        bounds.extend([(0, -width_ang / 2, width_ang / 2), (1, -height_ang / 2, height_ang / 2)])
    return clip(origins, directions, bounds, len(layers), xp=xp)


@dataclass(frozen=True, slots=True)
class PhotonBox:
    """Homogeneous oriented finite box, e.g. a filter plate, in the sample frame.

    ``axes`` rows are the orthonormal local x, y, z directions; ``half_extent_ang``
    the positive half sizes along them [Å]; ``composition`` ordered
    ``(element, atoms/Å³)`` pairs, empty for vacuum.

    Validation: photon-scene-navigation
    """

    center_ang: tuple[float, float, float]
    axes: tuple[tuple[float, float, float], ...]
    half_extent_ang: tuple[float, float, float]
    composition: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        center = np.asarray(self.center_ang, dtype=float)
        axes = np.asarray(self.axes, dtype=float)
        half = np.asarray(self.half_extent_ang, dtype=float)
        if center.shape != (3,) or axes.shape != (3, 3) or half.shape != (3,):
            raise ValueError("box center, axes and half extents must be (3,), (3, 3), (3,)")
        if not (np.isfinite(center).all() and np.isfinite(axes).all()):
            raise ValueError("box center and axes must be finite")
        if not np.allclose(axes @ axes.T, np.eye(3), rtol=0.0, atol=1e-12):
            raise ValueError("box axes must be orthonormal")
        if not np.isfinite(half).all() or np.any(half <= 0.0):
            raise ValueError("box half extents must be finite and positive")
        _validate_layers([(0.0, 1.0, self.composition)])


@dataclass(frozen=True, slots=True)
class _BooleanRegion(PhotonBox):
    """Conservative box paired with exact CPU visits and their authored solid."""

    solid: dict
    visits_mm: Callable[[np.ndarray, np.ndarray], Iterable[tuple[float, float]]] = field(
        repr=False, compare=False
    )


@dataclass(frozen=True, slots=True)
class PhotonCylinder:
    """Homogeneous finite circular cylinder with its axis along sample z.

    ``center_ang`` is the axis midpoint, ``radius_ang`` the side radius and
    ``half_length_ang`` half the axial length [Å]; ``composition`` as for
    :class:`PhotonBox`. Scene ``boxes`` sequences accept it. Its ``axes`` and
    ``half_extent_ang`` describe the bounding box, so
    :func:`validate_photon_regions` checks that envelope first. Two
    cylinders can also prove separation by their projected radii.
    Host navigation only.

    Validation: cylinder-scene-boundary
    """

    center_ang: tuple[float, float, float]
    radius_ang: float
    half_length_ang: float
    composition: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        center = np.asarray(self.center_ang, dtype=float)
        if center.shape != (3,) or not np.isfinite(center).all():
            raise ValueError("cylinder center must be a finite (3,) point")
        sizes = np.array([self.radius_ang, self.half_length_ang], dtype=float)
        if not np.isfinite(sizes).all() or np.any(sizes <= 0.0):
            raise ValueError("cylinder radius and half length must be finite and positive")
        _validate_layers([(0.0, 1.0, self.composition)])

    @property
    def axes(self):
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    @property
    def half_extent_ang(self):
        return (float(self.radius_ang), float(self.radius_ang), float(self.half_length_ang))


@dataclass(frozen=True, slots=True)
class _OrientedCylinder(PhotonCylinder):
    """Rigid frame of an assembly cylinder. Validation: cylinder-scene-boundary"""

    frame: tuple[tuple[float, float, float], ...]

    def __post_init__(self):
        PhotonCylinder.__post_init__(self)
        PhotonBox(self.center_ang, self.frame, self.half_extent_ang, self.composition)

    @property
    def axes(self):
        return self.frame


def _refine_radial_terms(origins, directions, cylinder, b, c, disc, uncertain):
    """Recover signs and small residuals at a grazing or surface contact.

    Exact differences and products of binary64 inputs precede the final
    rounding. Validation: cylinder-scene-boundary
    """
    from fractions import Fraction

    def rounded(value):
        return np.longdouble(value.numerator) / np.longdouble(value.denominator)

    cx, cy = (Fraction(float(value)) for value in cylinder.center_ang[:2])
    radius2 = Fraction(float(cylinder.radius_ang)) ** 2
    for i in np.flatnonzero(uncertain):
        x, y = (Fraction(float(value)) for value in origins[i, :2])
        x, y = x - cx, y - cy
        u, v = (Fraction(float(value)) for value in directions[i, :2])
        b[i] = rounded(x * u + y * v)
        c[i] = rounded(x * x + y * y - radius2)
        disc[i] = rounded((u * u + v * v) * radius2 - (x * v - y * u) ** 2)


def _cylinder_local(axes, vectors):
    """Project into cylinder coordinates without fused dot-product residuals.

    Exact cancellation in a parallel direction keeps the cap test half-open.
    Identity axes leave coordinates unchanged. Validation: cylinder-scene-boundary
    """
    return np.einsum("...j,kj->...k", vectors, axes)


def _cylinder_intervals(origins, directions, cylinder, *, xp=np, clip=_clip_axes):
    """Forward [start, end) through a locally z-aligned cylinder, (N, 1) each.

    Axial bands remain half open. For transverse position p and direction
    d, use Δ = |d|² R² - (p × d)² to avoid losing R² for a distant
    origin. Tangencies and axial rays on the side have zero material.
    Press et al. §5.6 stable roots and PENELOPE-2024 §1.4.4 continuation.
    Validation: cylinder-scene-boundary
    """
    if xp is not np:
        raise ValueError("cylinder navigation is host-only")
    if isinstance(cylinder, _OrientedCylinder):
        # Orthogonal pullback preserves ray distance and the local cap order.
        # Avoid fused multiply-add residuals on exact parallel directions.
        axes = np.asarray(cylinder.axes)
        origins = _cylinder_local(axes, origins - cylinder.center_ang)
        directions = _cylinder_local(axes, directions)
        cylinder = PhotonCylinder(
            (0.0, 0.0, 0.0), cylinder.radius_ang, cylinder.half_length_ang, cylinder.composition
        )
    # Cap classification and assembly face lookup share binary64 endpoints.
    local = origins - np.asarray(cylinder.center_ang, dtype=float)
    half = float(cylinder.half_length_ang)
    start, end = clip(local, directions, [(2, -half, half)], 1, xp=xp)
    ox, oy = (origins[:, :2].astype(np.longdouble) - cylinder.center_ang[:2]).T
    dx, dy = np.asarray(directions, dtype=np.longdouble)[:, :2].T
    a = dx * dx + dy * dy
    b = ox * dx + oy * dy
    r2 = np.longdouble(cylinder.radius_ang) ** 2
    rho2 = ox * ox + oy * oy
    c = rho2 - r2
    cross = ox * dy - oy * dx
    disc = a * r2 - cross * cross
    # A determinant near cancellation inherits error from both products.
    # Refine the ill-conditioned region before classifying the roots.
    scale = np.abs(ox * dy) + np.abs(oy * dx)
    # Reserve three bits for the products and subtraction when rounding
    # to binary64. On hosts without wider floats refine close calls too.
    guard = min(0.01, 8 * np.finfo(np.longdouble).eps / np.finfo(float).eps)
    uncertain = (np.abs(c) <= guard * (rho2 + r2)) | (
        (a > 0) & (np.abs(disc) <= guard * (a * r2 + scale * scale))
    )
    if uncertain.any():
        _refine_radial_terms(origins, directions, cylinder, b, c, disc, uncertain)
    crossing = (a > 0) & (disc > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = -(b + np.copysign(np.sqrt(np.maximum(disc, 0)), b))
        first, second = q / a, c / q
    axial = (a == 0) & (c < 0)
    lo = np.where(crossing, np.minimum(first, second), np.where(axial, -np.inf, np.inf))
    hi = np.where(crossing, np.maximum(first, second), np.where(axial, np.inf, -np.inf))
    lo = np.maximum(start[:, 0], lo).astype(float)
    hi = np.minimum(end[:, 0], hi).astype(float)
    hit = hi > lo
    return np.where(hit, lo, 0.0)[:, None], np.where(hit, hi, 0.0)[:, None]


def ray_box_intervals(origins, directions, boxes: Sequence[PhotonBox]):
    """Forward entry/exit distances [Å] for each ray and oriented box, ``(N, B)``.

    Rays are expressed in each box's local frame and clipped with the same
    half-open [lower, upper) parallel-face rule as :func:`ray_layer_intervals`.
    A :class:`PhotonCylinder` entry uses :func:`_cylinder_intervals`.
    Source: analytic ray/oriented-box slab intersection; rotation preserves
    path length. Validation: photon-scene-navigation
    """
    origins, directions = _validate_rays(origins, directions)
    return _box_intervals(origins, directions, boxes, clip=_host_clip_axes)


def _box_intervals(origins, directions, boxes, *, xp=np, clip=_clip_axes):
    """Clip validated rays/boxes on the selected array backend.

    Validation: photon-scene-navigation, cylinder-scene-boundary
    """
    start = xp.zeros((origins.shape[0], len(boxes)))
    end = xp.zeros_like(start)
    for j, box in enumerate(boxes):
        if isinstance(box, _BooleanRegion):
            raise ValueError("Boolean filters require ordered material visits")
        if isinstance(box, PhotonCylinder):
            lo, hi = _cylinder_intervals(origins, directions, box, xp=xp, clip=clip)
            start[:, j], end[:, j] = lo[:, 0], hi[:, 0]
            continue
        axes = xp.asarray(box.axes, dtype=float)
        half = xp.asarray(box.half_extent_ang, dtype=float)
        local_o = (origins - xp.asarray(box.center_ang, dtype=float)) @ axes.T
        local_d = directions @ axes.T
        bounds = [(axis, -half[axis], half[axis]) for axis in range(3)]
        lo, hi = clip(local_o, local_d, bounds, 1, xp=xp)
        start[:, j], end[:, j] = lo[:, 0], hi[:, 0]
    return start, end


def _scene_intervals(
    origins, directions, layers, boxes, width_ang, height_ang, *, xp=np, clip=_clip_axes
):
    """Clip validated rays against disjoint regions in layer-then-body order.

    Validation: photon-scene-navigation, cylinder-scene-boundary
    """
    start, end = _layer_intervals(
        origins, directions, layers, width_ang, height_ang, xp=xp, clip=clip
    )
    if boxes:
        lo, hi = _box_intervals(origins, directions, boxes, xp=xp, clip=clip)
        start, end = xp.hstack((start, lo)), xp.hstack((end, hi))
    return RegionIntervals(start, end, xp)


def _coefficients(composition, energies):
    """Element-major, channel-minor macroscopic rates [Å⁻¹], shape (N, I*C)."""
    columns = []
    for element, density in composition:
        sigma = photon_cross_sections_ang2(element, energies)
        columns.extend(float(density) * sigma[channel] for channel in PHOTON_CHANNEL_ORDER)
    rates = np.stack(columns, axis=1) if columns else np.zeros((energies.size, 0))
    if not np.isfinite(rates).all() or np.any(rates < 0.0):
        raise ValueError("photon cross sections must be finite and non-negative")
    return rates


def _distinct_material_rates(compositions, energies):
    """Evaluate each ordered composition once per flight, preserving region IDs."""
    unique, indices, rates = {}, [], []
    for composition in compositions:
        key = tuple((element, float(density)) for element, density in composition)
        if key not in unique:
            unique[key] = len(rates)
            rates.append(_coefficients(composition, energies))
        indices.append(unique[key])
    mu = np.stack([rate.sum(axis=1) for rate in rates], axis=1)
    if not np.isfinite(mu).all():
        raise ValueError("total photon rates must be finite")
    return rates, mu, indices


def _rate_energies(energies):
    """Share lookups for repeated lines, never across distinct photon energies."""
    # A small sample keeps sorting off the continuous-energy path. A false
    # negative only costs work. Check the full batch before using a gather.
    if energies.size >= 128 and np.unique(energies[:64]).size <= 32:
        distinct, indices = np.unique(energies, return_inverse=True)
        if distinct.size * 2 <= energies.size:
            return distinct, indices
    return energies, None


def _collision_distances(start, end, mu, optical_depth, *, xp=np):
    """Invert accumulated depth along positive material intervals."""
    if xp is np:
        native = _load_photon_navigation_cpu()
        if native is not None and all(
            array.dtype == np.dtype(float) for array in (start, end, mu, optical_depth)
        ):
            return native.photon_collision_distances(
                *map(_packed_f64, (start, end, mu, optical_depth))
            )
    with np.errstate(invalid="ignore"):
        depths = xp.where((end > start) & (mu > 0.0), mu * (end - start), 0.0)
    order = xp.argsort(start, axis=1, kind="stable")
    rows = xp.arange(start.shape[0])
    ordered = depths[rows[:, None], order]
    cumulative = xp.cumsum(ordered, axis=1)
    # Strict comparison assigns an exact interface to the following interval.
    reached = (cumulative > optical_depth[:, None]) & (ordered > 0.0)
    interacts = reached.any(axis=1)
    slot = xp.argmax(reached, axis=1)
    layer = xp.where(interacts, order[rows, slot], -1)
    before = xp.where(slot > 0, cumulative[rows, xp.maximum(slot - 1, 0)], 0.0)
    selected = xp.flatnonzero(interacts)
    distance = xp.full(rows.size, np.inf)
    distance[selected] = (
        start[selected, layer[selected]]
        + (optical_depth[selected] - before[selected]) / mu[selected, layer[selected]]
    )
    return distance, layer


def photon_first_interactions(
    origins, directions, energies_eV, uniforms, layers: Sequence, *, width_ang=None, height_ang=None
) -> dict[str, np.ndarray]:
    """Sample all five EPDL channels and their atoms along stack/prism rays.

    Inputs are sample-frame origins/directions ``(N, 3)``, energies ``(N,)``
    [eV], and independent uniforms ``(N, 2)`` in [0, 1). Draw 0 sets
    ``tau=-log1p(-u0)``; draw 1 selects the element/channel with probability
    ``density * sigma_channel / mu_total``. Integer ``channel`` indexes
    ``PHOTON_CHANNEL_ORDER``; ``element`` indexes the hit layer's composition.
    Escape returns distance=inf and layer=channel=element=-1. Empty batches
    and an empty (vacuum) stack are valid. No outgoing particles are sampled.

    Source: PENELOPE-2024 §1.4.2–1.4.4, Eqs. 1.106–1.111, 1.119,
    1.124–1.125. Rates are constant in each homogeneous layer, photon energy
    is unchanged in a flight, and cross sections are per atom [Å²]. Zero
    density gives escape, and an infinite positive-rate slab always collides.
    Production pair/annihilation sampling retains its historical entry point.
    Validation: photon-channel-first-interaction
    """
    origins, directions, energies, uniforms = _validate_flights(
        origins, directions, energies_eV, uniforms
    )
    start, end = ray_layer_intervals(
        origins, directions, layers, width_ang=width_ang, height_ang=height_ang
    )
    return _interval_first_interactions(
        start, end, [layer[2] for layer in layers], energies, uniforms
    )


def scene_first_interactions(
    origins,
    directions,
    energies_eV,
    uniforms,
    layers: Sequence,
    boxes: Sequence[PhotonBox] = (),
    *,
    width_ang=None,
    height_ang=None,
) -> dict[str, np.ndarray]:
    """First collision through the stack/prism and non-overlapping oriented boxes.

    As :func:`photon_first_interactions`, with ``layer`` indexing regions in
    the order ``layers`` then ``boxes``. Vacuum gaps between bodies, re-entry
    after scattering and arbitrary box orientation follow from summing optical
    depth over every forward interval; a straight ray crosses each convex
    region at most once. Callers validate disjointness with
    :func:`validate_photon_regions`. With no boxes the result is identical to
    :func:`photon_first_interactions`.
    Validation: photon-scene-navigation
    """
    origins, directions, energies, uniforms = _validate_flights(
        origins, directions, energies_eV, uniforms
    )
    _validate_layers(layers)
    width_ang, height_ang = validate_transverse_dimensions(width_ang, height_ang, unit="Ang")
    compositions = [layer[2] for layer in layers] + [box.composition for box in boxes]
    if any(isinstance(box, _BooleanRegion) for box in boxes):
        start, end, regions = _boolean_scene_visits(
            origins, directions, layers, boxes, width_ang, height_ang
        )
        return _interval_first_interactions(
            start, end, compositions, energies, uniforms, visit_regions=regions
        )
    rays = _scene_intervals(
        origins, directions, layers, boxes, width_ang, height_ang, clip=_host_clip_axes
    )
    return _interval_first_interactions(rays.start, rays.end, compositions, energies, uniforms)


def _boolean_scene_visits(origins, directions, layers, boxes, width, height):
    """Append exact solid visits to the legacy target intervals in sample Å.

    Every visit to an occurrence uses its original composition and index.
    Zero-depth vacuum between visits carries the same optical-depth draw.
    One filled chord reduces to the legacy box flight. Validation: assembly-photon-flights
    """
    from ._photon_geometry import _visit_columns

    start, end = _layer_intervals(origins, directions, layers, width, height, clip=_host_clip_axes)
    starts, ends, regions = [start], [end], list(range(len(layers)))
    origins_mm = origins / 1e7
    for index, box in enumerate(boxes, start=len(layers)):
        if isinstance(box, _BooleanRegion):
            rows = [list(box.visits_mm(p, d)) for p, d in zip(origins_mm, directions, strict=True)]
            lo, hi = _visit_columns(rows, minimum=1)
        else:
            lo, hi = _box_intervals(origins, directions, (box,), clip=_host_clip_axes)
        starts.append(lo)
        ends.append(hi)
        regions.extend([index] * lo.shape[1])
    return np.concatenate(starts, axis=1), np.concatenate(ends, axis=1), regions


def _validate_flights(origins, directions, energies_eV, uniforms):
    origins, directions = _validate_rays(origins, directions)
    energies, uniforms = np.asarray(energies_eV, dtype=float), np.asarray(uniforms, dtype=float)
    n = origins.shape[0]
    if energies.shape != (n,) or uniforms.shape != (n, 2):
        raise ValueError("energies must have shape (N,) and uniforms (N, 2)")
    if not np.isfinite(energies).all() or np.any(
        (energies < EPDL_E_MIN_EV) | (energies > EPDL_E_MAX_EV)
    ):
        raise ValueError("photon energy is outside the EPDL2025 attenuation domain")
    if not np.isfinite(uniforms).all() or np.any((uniforms < 0.0) | (uniforms >= 1.0)):
        raise ValueError("uniforms must be finite and in [0, 1)")
    return origins, directions, energies, uniforms


def _layer_regions(layers, width_ang, height_ang):
    """Each stack layer as (center, axes, half extents), infinite laterally if unbounded."""
    lateral = (np.inf, np.inf) if width_ang is None else (width_ang / 2, height_ang / 2)
    return [
        (
            np.array([0.0, 0.0, (top + bottom) / 2]),
            np.eye(3),
            np.array([*lateral, (bottom - top) / 2]),
        )
        for top, bottom, _ in layers
    ]


def _project(region, axis) -> float:
    """Box support radius [Å], retaining every nonzero axis projection.

    Source: Eberly §§2.1–2.2.1, support sum of half extents times absolute
    axis dot products. A small angle can project a long side significantly.
    Exactly zero factors contribute zero even for an infinite slab; any
    nonzero factor on an infinite extent gives infinite support.
    Limiting case: an axis-aligned box returns its matching half extent.

    Validation: photon-scene-navigation
    """
    _, axes, half = region
    weights = np.abs(axes @ axis)
    used = weights > 0.0
    return float(np.sum(half[used] * weights[used]))


def _overlap(first, second) -> bool:
    """Separating-axis test for convex boxes; face contact is not overlap.

    Source: separating-axis theorem, Eberly §§2.1–2.2.1. Compare projected
    relative centres with the sum of support radii [Å]. A common translation
    leaves this comparison unchanged when the displacement remains representable.
    Contact tolerance is 32 binary64 epsilons of the lengths on this axis;
    absolute coordinates and unrelated lateral extents cannot erase thin bodies.
    Infinite projected slabs do not supply a separating axis.

    Validation: photon-scene-navigation
    """
    candidates = [*first[1], *second[1]]
    candidates += [np.cross(a, b) for a in first[1] for b in second[1]]
    displacement = first[0] - second[0]
    for axis in candidates:
        norm = float(np.hypot.reduce(axis))
        if norm == 0.0:
            continue
        axis = axis / norm
        radius = _project(first, axis) + _project(second, axis)
        if np.isinf(radius):
            continue
        distance = abs(float(displacement @ axis))
        tolerance = 32 * np.finfo(float).eps * max(distance, radius)
        if distance >= radius - tolerance:
            return False
    return True


def _cylinder_gap(first, second, *, cylinders):
    """Certify a strict gap for a cylinder paired with a rod or box.

    Maximize the projection on the disk by Cauchy-Schwarz and add
    the axial half-length projection. A box contributes the sum of
    absolute half-edge projections in the same units. Parallel rods at equal height
    reduce to the sum of their radii along the line of centres.
    Validation: cylinder-scene-boundary, photon-scene-navigation, photon-charged-reentry
    """
    a, axes, half = first
    b, other, extent = second
    delta = a - b
    scale = sum(np.hypot.reduce(v) for v in (a, b, half, extent))

    def support(frame, sizes, direction, circular):
        if not circular:
            return abs(frame @ direction) @ sizes
        x, y, z = frame @ direction
        return sizes[0] * np.hypot(x, y) + sizes[2] * abs(z)

    # A witness direction need not be optimal. Also try removing
    # each axial component for staggered rods.
    for candidate in (
        delta,
        delta - (delta @ axes[2]) * axes[2],
        delta - (delta @ other[2]) * other[2],
    ):
        length = np.hypot.reduce(candidate)
        if not 0 < length < np.inf:
            continue
        direction = candidate / length
        radii = support(axes, half, direction, cylinders[0]) + support(
            other, extent, direction, cylinders[1]
        )
        if abs(delta @ direction) - radii > 1e-10 * scale:
            return True
    return False


def validate_photon_regions(
    layers: Sequence,
    boxes: Sequence[PhotonBox] = (),
    *,
    width_ang=None,
    height_ang=None,
    surfaces: Sequence = (),
) -> None:
    """Refuse boxes overlapping the stack or each other, and surfaces inside material.

    ``surfaces`` are extra ``(center, axes, half_extent)`` regions (e.g. a
    zero-thickness aperture) that may touch but not enter any body.
    Validation: photon-scene-navigation
    """
    _validate_layers(layers)
    width_ang, height_ang = validate_transverse_dimensions(width_ang, height_ang, unit="Ang")
    stack = _layer_regions(layers, width_ang, height_ang)
    solids = [
        tuple(np.asarray(v, dtype=float) for v in (b.center_ang, b.axes, b.half_extent_ang))
        for b in boxes
    ]
    for i, box in enumerate(solids):
        if any(_overlap(box, other) for other in stack):
            raise ValueError("photon boxes must not overlap the target stack or each other")
        for j, other in enumerate(solids[:i]):
            if not _overlap(box, other):
                continue
            cylinders = isinstance(boxes[i], PhotonCylinder), isinstance(boxes[j], PhotonCylinder)
            if any(cylinders) and _cylinder_gap(box, other, cylinders=cylinders):
                continue
            raise ValueError("photon boxes must not overlap the target stack or each other")
    for surface in surfaces:
        if any(_overlap(surface, other) for other in stack + solids):
            raise ValueError("a scoring surface must lie outside all modeled material")


def _interval_first_interactions(
    start, end, compositions, energies, uniforms, *, xp=np, visit_regions=None
):
    """Optical-depth inversion and channel/atom choice over precomputed intervals.

    Optional visit_regions maps interval columns to stable composition indices.
    Repeated visits share rates and a single optical-depth draw across gaps.
    Validation: periodic-profile-flights

    Validation: photon-scene-navigation
    """
    n = energies.shape[0]
    distance = xp.full(n, np.inf)
    layer, channel, element = (xp.full(n, -1, dtype=np.int64) for _ in range(3))
    if n and compositions:
        grid, inverse = _rate_energies(energies) if xp is np else (energies, None)
        rates, mu, materials = _distinct_material_rates(compositions, grid)
        if inverse is not None:
            mu = mu[inverse]
        if len(rates) != len(compositions):
            mu = mu[:, materials]
        # Table evaluation and draw conversion stay on the host. Device geometry,
        # depth inversion and channel selection use the same equations below.
        mu = xp.asarray(mu)
        rates = [xp.asarray(rate) for rate in rates]
        optical_depth = xp.asarray(-np.log1p(-uniforms[:, 0]))
        uniforms = xp.asarray(uniforms)
        if visit_regions is not None:
            regions = np.asarray(visit_regions)
            if (
                regions.shape != (start.shape[1],)
                or regions.dtype.kind not in "iu"
                or np.any(regions < 0)
                or np.any(regions >= len(compositions))
            ):
                raise ValueError("expected one valid region index per visit column")
            regions = xp.asarray(regions, dtype=xp.int64)
            mu = mu[:, regions]
        distance, layer = _collision_distances(start, end, mu, optical_depth, xp=xp)
        if visit_regions is not None:
            layer = xp.where(layer >= 0, regions[layer], -1)
        for region in range(len(compositions)):
            rows = xp.flatnonzero(layer == region)
            if rows.size == 0:
                continue
            samples = rows if inverse is None else inverse[rows]
            cumulative = xp.cumsum(rates[materials[region]][samples], axis=1)
            total = cumulative[:, -1]
            threshold = xp.minimum(uniforms[rows, 1] * total, xp.nextafter(total, 0.0))
            selected = xp.sum(cumulative <= threshold[:, None], axis=1)
            element[rows], channel[rows] = xp.divmod(selected, len(PHOTON_CHANNEL_ORDER))
    return {"distance_ang": distance, "layer": layer, "channel": channel, "element": element}
