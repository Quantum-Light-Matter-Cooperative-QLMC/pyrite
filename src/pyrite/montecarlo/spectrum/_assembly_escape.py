"""CPU reference for straight source segments and convex shells and Boolean boxes."""

from collections import Counter
from fractions import Fraction
from itertools import combinations, groupby

import numpy as np

from ..transport._photon_geometry import _Facets
from ..transport.photon_navigation import PhotonCylinder, _cylinder_local


def _facet_bounds(shell, endpoints, ray, cuts):
    """Intersect convex supporting half-spaces, clipping the entry at zero.

    For outward p, p·(r + t n - a) <= 0. A parallel plane gates the
    entire ray. Refuse a flight lying in a parallel supporting plane.
    Validation: segment-escape-average
    """
    normals = shell.normals
    d = normals @ ray
    q = ((endpoints[:, None, :] - shell.anchors) * normals).sum(axis=2).T
    gates = []
    for pair in q[d == 0]:
        if not pair.any():
            raise ValueError("coplanar mesh escape is ambiguous")
        _root(pair, cuts)
        gates.append((pair, 0, -np.inf))
    near = np.vstack((np.zeros(2), -q[d < 0] / d[d < 0, None]))
    far = -q[d > 0] / d[d > 0, None]
    if not len(far) or len(near) == 1:
        raise ValueError("unresolved convex shell normals")
    for a, b in combinations(np.vstack((near, far)), 2):
        _root(a - b, cuts)
    return near, far, gates, normals[d < 0], normals[d > 0]


def _radial_section(xy, direction, radius):
    """Signed impact and radial half chord for a family of parallel rays.

    Compute R² - cross² / |d|² before rounding. A zero discriminant is a
    tangent even when normalized components round. Return None for varying
    impact. Validation: segment-escape-average
    """

    def extended(value):
        return np.longdouble(value.numerator) / np.longdouble(value.denominator)

    r = Fraction(*radius.as_integer_ratio())
    x, y, end_x, end_y = (Fraction(*value.as_integer_ratio()) for value in xy.flat)
    if direction is None:
        u, v = end_x - x, end_y - y
    else:
        u, v = (Fraction(*value.as_integer_ratio()) for value in direction)
    cross = u * y - v * x
    if cross != u * end_y - v * end_x:
        return None
    a = u * u + v * v
    square = r * r - cross * cross / a
    return extended(cross) / np.sqrt(extended(a)), np.sqrt(extended(max(Fraction(0), square)))


def _disk_gate(xy, radius, cuts):
    """Restrict source fractions to the open disk for axial observation.

    Project the source line onto its tangent and perpendicular. At fixed
    offset b the allowed tangent coordinate is ±sqrt(R²-b²). A stationary
    projection either passes everywhere or nowhere. Validation: segment-escape-average
    """
    step = xy[1] - xy[0]
    speed = np.hypot(*step)
    if speed == 0:
        x, y, r = (Fraction(*value.as_integer_ratio()) for value in (*xy[0], radius))
        inside = x * x + y * y < r * r
        return np.zeros(2), int(inside), 0
    u, v = step / speed
    _, half = _radial_section(xy, None, radius)
    coordinate = xy @ [u, v]
    _root(coordinate - half, cuts)
    _root(coordinate + half, cuts)
    return coordinate, half, -half


def _cylinder_bounds(body, endpoints, ray, cuts, emitting):
    """Exact affine cylinder chords and supporting normals in assembly Å.

    Intersect local caps with the radial chord. A constant signed impact
    parameter fixes both side contacts. Otherwise require both cap tracks
    strictly inside the disk by convexity. No linearization of curved paths.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    axes = np.asarray(body.axes, dtype=np.longdouble)
    local = _cylinder_local(axes, endpoints - body.center_ang)
    d = _cylinder_local(axes, ray)
    xy, z = local[:, :2], local[:, 2]
    r, h = np.longdouble(body.radius_ang), body.half_length_ang
    if emitting:
        # Reconstructed surface endpoints can overshoot a cap by an ulp.
        tolerance = _box_roundoff(body, endpoints, axes, np.asarray(body.half_extent_ang))
        if np.any(abs(z) > h + tolerance[:, 2]):
            raise ValueError("CXR flight must lie inside its emitting cylinder")
        z = np.clip(z, -h, h)
    near, far, gates = [np.zeros(2, dtype=np.longdouble)], [], []
    incoming, outgoing = [], []
    if d[2] == 0:
        gates.append((z, h, -h))
        _root(z - h, cuts)
        _root(z + h, cuts)
    else:
        cap = np.copysign(h, d[2])
        near.append((-cap - z) / d[2])
        far.append((cap - z) / d[2])
        incoming.append(axes[2])
        outgoing.append(axes[2])
    speed = np.hypot(*d[:2])
    if speed == 0:
        gates.append(_disk_gate(xy, r, cuts))
    else:
        along = d[:2] / speed
        across = np.array([-along[1], along[0]])
        section = _radial_section(xy, d[:2], r)
        if section is None:
            if not far or any(
                np.any(np.linalg.norm(xy + t[:, None] * d[:2], axis=1) >= r)
                for t in (near[1], far[0])
            ):
                raise _NonlinearSide("nonlinear cylinder side escape requires curved scoring")
        elif section[1] == 0:
            # A tangent or a miss cannot bound an emitting interval.
            gates.append((np.zeros(2), 0, 0))
            if not far:
                far.append(np.zeros(2))
                outgoing.append(axes[0])
        else:
            b, half = section
            projected = xy @ along
            near.append((-half - projected) / speed)
            far.append((half - projected) / speed)
            incoming.append((b * across - half * along) @ axes[:2])
            outgoing.append((b * across + half * along) @ axes[:2])
    for a, b in combinations(near + far, 2):
        _root(a - b, cuts)
    return np.stack(near), np.stack(far), gates, np.asarray(incoming), np.asarray(outgoing)


def _bounds(box, endpoints, ray, cuts, *, emitting=False):
    """Collect forward distance bounds and changes in their ordering.

    Source: ray/plane clipping as in photon-scene-navigation. Each face
    distance in Å is affine in the segment fraction. Parallel faces
    instead gate the whole chord on a half-open local coordinate band.
    Validation: segment-escape-average
    """
    if isinstance(box, PhotonCylinder):
        return _cylinder_bounds(box, endpoints, ray, cuts, emitting)
    if isinstance(box, _Facets):
        return _facet_bounds(box, endpoints, ray, cuts)
    axes = np.asarray(box.axes, dtype=np.longdouble)
    local = (endpoints - box.center_ang) @ axes.T
    if emitting:
        # Reconstructing a surface endpoint from midpoint and length can
        # put it one ulp outside. Only repair a validated convex emitter.
        h = np.asarray(box.half_extent_ang)
        tolerance = _box_roundoff(box, endpoints, axes, h)
        if np.any(np.abs(local) > h + tolerance):
            raise ValueError("CXR flight must lie inside its emitting box")
        local = np.clip(local, -h, h)
    near, far, gates = [np.zeros(2, dtype=np.longdouble)], [], []
    for q, d, h in zip(local.T, axes @ ray, box.half_extent_ang, strict=True):
        if d == 0:
            gates.append((q, h, -h))
            _root(q - h, cuts)
            _root(q + h, cuts)
        else:
            signed = h if d > 0 else -h
            near.append((-signed - q) / d)
            far.append((signed - q) / d)
    for a, b in combinations(near + far, 2):
        _root(a - b, cuts)
    moving = axes[axes @ ray != 0]
    return np.stack(near), np.stack(far), gates, moving, moving


def _root(pair, cuts):
    a, b = pair
    if a < 0 < b or b < 0 < a:
        cuts.add(a / (a - b))


def _active_faces(bounds, edges):
    """Choose active faces inside each piece, including near-parallel shadows.

    When distinct roots round to the same fraction the two neighbors
    can have different limiting chords at their shared endpoint.
    Validation: segment-escape-average
    """
    near, far, gates = bounds[:3]
    weights = np.stack((1 - edges, edges))
    mid = (weights[:, :-1] + weights[:, 1:]) / 2
    entry_idx = (near @ mid).argmax(axis=0)
    exit_idx = (far @ mid).argmin(axis=0)
    entry = near[entry_idx]
    exit_face = far[exit_idx]
    delta = exit_face - entry
    hit = (delta * mid.T).sum(axis=1) > 0
    for q, h, lower in gates:
        coordinate = q @ mid
        hit &= (coordinate >= lower) & (coordinate < h)
    return entry, exit_face, hit, entry_idx, exit_idx


def _lengths(bounds, edges):
    """Affine chord of a single leaf. Validation: segment-escape-average"""
    entry, exit_face, hit, _, _ = _active_faces(bounds, edges)
    delta = exit_face - entry
    weights = np.stack((1 - edges, edges))
    result = np.stack([(delta * w.T).sum(axis=1) for w in (weights[:, :-1], weights[:, 1:])])
    result[:, ~hit] = 0
    np.maximum(result, 0, out=result)
    return result


def _occurrence_bounds(body, endpoints, ray, cuts, *, emitting):
    """Include cross-leaf face switches in the Beer–Lambert partition.

    Within one occurrence all nonparallel faces are affine in source
    fraction. A single box needs only its own switches.
    Validation: segment-escape-average
    """
    if not isinstance(body, tuple):
        return _bounds(body, endpoints, ray, cuts, emitting=emitting), None
    leaves, evaluate = body
    bounds = [_bounds(leaf, endpoints, ray, cuts) for leaf in leaves]
    for a, b in combinations(bounds, 2):
        for first in np.concatenate(a[:2]):
            for second in np.concatenate(b[:2]):
                _root(first - second, cuts)
    return bounds, evaluate


def _occurrence_lengths(spec, edges):
    """Sum selected forward spans once per occurrence using interior ordering.

    ADR-0025 half-open intervals. Coincident faces have zero intervening
    length. A difference can retain both skins of a single occurrence.
    Validation: segment-escape-average
    """
    bounds, evaluate = spec
    if evaluate is None:
        return _lengths(bounds, edges)
    faces = [_active_faces(b, edges) for b in bounds]
    result = np.zeros((2, len(edges) - 1), dtype=np.longdouble)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        weights = np.array([[1 - lo, lo], [1 - hi, hi]])
        mid = weights.mean(axis=0)
        events = [
            (face[i] @ mid, j, face[i])
            for j, (start, end, hit, _, _) in enumerate(faces)
            if hit[i]
            for face in (start, end)
        ]
        active = [False] * len(faces)
        previous = np.zeros(2, dtype=np.longdouble)
        for _, j, face in sorted(events, key=lambda event: event[0]):
            if evaluate(iter(active)):
                result[:, i] += np.maximum(weights @ (face - previous), 0)
            active[j] = not active[j]
            previous = face
    return result


def _crossings(clip, edges):
    """Return active crossings and reject persistent edge hits for line scoring.

    An isolated face switch is a cut. A ray on an edge throughout an
    open piece has no unique Snell normal.
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    start, end, hit, near, far = _active_faces(clip, edges)
    for distances, selected in ((clip[0], start), (clip[1], end)):
        for i in np.flatnonzero(hit):
            if np.count_nonzero(np.all(distances == selected[i], axis=1)) > 1:
                raise ValueError("ambiguous assembly CXR edge normal")
    return start, end, hit, near, far


def _normal_key(normal):
    """Identify an unoriented plane direction without angular tolerances."""
    return tuple(normal if normal[np.argmax(abs(normal))] > 0 else -normal)


def _boolean_counts(clips, faces, evaluate, i, mid, emitting):
    """Cancel opposite changes in occupancy for each parallel face family.

    On an open piece the derivative of each positive distance is -p/(p·n).
    A retained exit adds it, an entry subtracts it. The clamp contributes
    nothing. A single box gives one exit for an interior source.
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    active = []
    events = []
    for j, (start, end, hit, near, far) in enumerate(faces):
        active.append(bool(hit[i] and near[i] == 0))
        if hit[i]:
            if near[i]:
                events.append((start[i] @ mid, j, _normal_key(clips[j][3][near[i] - 1])))
            events.append((end[i] @ mid, j, _normal_key(clips[j][4][far[i]])))
    inside = bool(evaluate(iter(active)))
    if inside != emitting:
        raise ValueError("CXR source must start inside the emitting occurrence only")
    counts = {}
    for _, group in groupby(sorted(events), key=lambda event: event[0]):
        normals = set()
        for _, j, normal in group:
            active[j] = not active[j]
            normals.add(normal)
        if len(normals) != 1:
            raise ValueError("ambiguous assembly CXR crossing normal")
        normal = normals.pop()
        after = bool(evaluate(iter(active)))
        counts[normal] = counts.get(normal, 0) + int(inside) - int(after)
        inside = after
    return counts


def _face_counts(spec, evaluate, edges, emitting):
    """Yield signed plane counts for each open piece of one occurrence.

    As in the layered phase, a positive exit adds a distance and an entry
    subtracts one. A missed screen contributes zero.
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    if evaluate is not None:
        faces = [_crossings(clip, edges) for clip in spec]
        for j, t in enumerate((edges[:-1] + edges[1:]) / 2):
            mid = np.array([1 - t, t])
            yield j, _boolean_counts(spec, faces, evaluate, j, mid, emitting)
        return
    _, _, hit, near, far = _crossings(spec, edges)
    if np.any((hit & (near == 0)) != emitting):
        raise ValueError("CXR source must start inside the emitting occurrence only")
    for j in np.flatnonzero(hit):
        counts = Counter({_normal_key(spec[4][far[j]]): 1})
        if near[j]:
            counts[_normal_key(spec[3][near[j] - 1])] -= 1
        yield j, counts


def assembly_gradient(bounds, edges, ray, emitter, compositions=None):
    """First-order Snell gradient on each open straight-ray piece.

    In the layered phase -omega sum(delta L), identical compositions
    share delta(E). Sum signed distance gradients of that composition.
    One exit recovers dimensionless -p/(p.n) (Zhai SI Eqs. 7–9).
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    keys = range(len(bounds)) if compositions is None else compositions
    residuals = [Counter() for _ in edges[1:]]
    for i, (spec, evaluate) in enumerate(bounds):
        for j, counts in _face_counts(spec, evaluate, edges, i == emitter):
            for normal, count in counts.items():
                residuals[j][keys[i], normal] += count

    return np.asarray(
        [_emitter_gradient(piece, keys[emitter], ray) for piece in residuals], dtype=float
    )


def _emitter_gradient(piece, emitter, ray):
    """Sum signed planar gradients for a common decrement on a straight ray.

    Zhai SI Eqs. 7–9 recover -p/(p.n) for one exit.
    Validation: xray-in-medium-resonance, xray-layered-escape-phase
    """
    remaining = [(key, normal, count) for (key, normal), count in piece.items() if count]
    if any(key != emitter for key, _, _ in remaining) or sum(c for _, _, c in remaining) != 1:
        raise ValueError("assembly CXR requires parallel passive pairs and one net emitter exit")
    planes = np.asarray([normal for _, normal, _ in remaining])
    gradients = -planes / (planes @ ray)[:, None]
    if len(remaining) == 1:
        return gradients[0]
    total = np.asarray([count for _, _, count in remaining]) @ gradients
    # The root solver checks 2 |delta| |total|² < 1. Refuse cancellation
    # that would let an individual residual face evade that bound.
    if np.any(np.sum(gradients**2, axis=1) > total @ total):
        raise ValueError("assembly CXR combined gradient masks a steeper residual face")
    return total


def box_escape_pieces(r0, r1, n_hat, boxes, *, emitter=None, compositions=None):
    """One-sided paths in Å for a fixed unit observation direction.

    Disjoint occurrences contribute independently to Beer–Lambert depth.
    In the absence of a crossing the whole segment is one affine piece.
    This reference assumes prevalidated material flights in the same frame.
    Validation: segment-escape-average
    """
    ray = np.asarray(n_hat, dtype=np.longdouble)
    if ray.shape != (3,) or not np.isclose(np.linalg.norm(ray), 1, rtol=1e-12, atol=0):
        raise ValueError("assembly escape requires a unit direction")
    owners, fractions, paths, gradients = [], [], [], []
    for i, pair in enumerate(zip(r0, r1, strict=True)):
        endpoints = np.asarray(pair, dtype=np.longdouble)
        if endpoints.shape != (2, 3) or not np.isfinite(endpoints).all():
            raise ValueError("assembly escape requires finite 3D segments")
        cuts = {0, 1}
        bounds = [
            _occurrence_bounds(box, endpoints, ray, cuts, emitting=j == emitter)
            for j, box in enumerate(boxes)
        ]
        edges = np.array(sorted(cuts), dtype=np.longdouble)
        if emitter is not None:
            gradients.append(assembly_gradient(bounds, edges, ray, emitter, compositions))
        owners.extend([i] * (len(edges) - 1))
        fractions.extend(np.diff(edges))
        paths.append(np.stack([_occurrence_lengths(b, edges) for b in bounds], axis=-1))
    if not paths:
        paths.append(np.empty((2, 0, len(boxes))))
    start, end = np.concatenate(paths, axis=1).astype(float)
    result = np.asarray(owners, dtype=np.int64), np.asarray(fractions, dtype=float), start, end
    if emitter is not None:
        return (*result, np.concatenate(gradients))
    return result


class _NonlinearSide(ValueError):
    """An affine escape path cannot represent this cylinder."""


def _side_field(radius, impact, base, slope, optics):
    """Normalized complex field on one smooth interval, all lengths in Å.

    Substitute b=R sin(theta) in the Feranchuk–Spence finite-flight
    integral with Beer amplitude. Outside the shadow only affine terms
    remain. See coherent-formation-absorption for the Gauss error bound.
    Validation: coherent-formation-absorption
    """
    from .cxr._formation import formation_coefficients, formation_factor

    if impact is None or abs(impact.mean()) >= radius:
        end = base + slope
        factor = formation_factor(
            np.asarray(slope.imag / 2, dtype=float),
            *formation_coefficients(
                np.asarray(-2 * base.real, dtype=float), np.asarray(-2 * end.real, dtype=float)
            ),
        )
        return np.exp(1j * (base.imag + slope.imag / 2)) * factor
    a, b = impact
    if a == b:
        raise ValueError("ill-conditioned cylinder impact interval")
    low, high = np.arcsin(np.clip(impact / radius, -1, 1))
    span = high - low
    scale = radius / (b - a)
    rate = np.max(abs(scale * slope) + 2 * radius * abs(optics))
    estimate = abs(span) * (1 + rate) * 4
    if not np.isfinite(estimate) or estimate > 4096 or span == 0:
        raise ValueError("cylinder field exceeds quadrature budget")
    panels = int(np.ceil(estimate))
    nodes, weights = np.polynomial.legendre.leggauss(16)
    t = ((np.arange(panels)[:, None] + (nodes + 1) / 2) / panels).ravel()
    w = np.tile(weights, panels) / (2 * panels)
    shift = span * t.astype(np.longdouble)
    cosine = np.cos(low + shift)
    chord = 2 * radius * cosine
    # Difference of sines without cancellation on short subdivisions.
    t = 2 * scale * np.cos(low + shift / 2) * np.sin(shift / 2)
    w = w * span * scale * cosine
    if abs(w.sum() - 1) > 1e-14:
        raise ValueError("ill-conditioned cylinder impact interval")
    return np.array(
        [w @ np.exp(c + t * m - chord * q) for c, m, q in zip(base, slope, optics, strict=True)]
    )


def _curved_field(boxes, r0, r1, n_hat, start, end, mu, delta):
    """One upstream transverse shadow plus affine occurrences per row.

    A ray parallel to both caps crosses the full disk chord between
    tangencies if both endpoints lie upstream and strictly between caps.
    Validation: segment-escape-average, coherent-formation-absorption
    """
    ray = np.asarray(n_hat, dtype=np.longdouble)
    optics = mu / 2 + 1j * delta
    result = np.zeros(start.shape, dtype=complex)
    for i, pair in enumerate(zip(r0, r1, strict=True)):
        endpoints = np.asarray(pair, dtype=np.longdouble)
        if endpoints.shape != (2, 3) or not np.isfinite(endpoints).all():
            raise ValueError("assembly escape requires finite 3D segments")
        cuts = {0, 1}
        affine = {}
        shadow = None
        for j, body in enumerate(boxes):
            try:
                affine[j] = _occurrence_bounds(body, endpoints, ray, cuts, emitting=False)
            except _NonlinearSide:
                axes = np.asarray(body.axes, dtype=np.longdouble)
                local = _cylinder_local(axes, endpoints - body.center_ang)
                d = _cylinder_local(axes, ray)
                along = d[:2] / np.hypot(*d[:2])
                radius = np.longdouble(body.radius_ang)
                if (
                    shadow is not None
                    or d[2] != 0
                    or np.any(abs(local[:, 2]) >= body.half_length_ang)
                    or np.any(local[:, :2] @ along >= -radius)
                ):
                    raise
                # Use the exact cross product before normalizing distant rays.
                impact = np.array(
                    [_radial_section(np.stack((xy, xy)), d[:2], radius)[0] for xy in local[:, :2]]
                )
                if impact[0] == impact[1]:
                    raise ValueError("ill-conditioned cylinder impact interval") from None
                _root(impact - radius, cuts)
                _root(impact + radius, cuts)
                shadow = j, radius, impact
        edges = np.array(sorted(cuts), dtype=np.longdouble)
        exponent = 1j * (start[i] + edges[:, None] * (end[i] - start[i]))
        left, right = exponent[:-1].copy(), exponent[1:].copy()
        for j, spec in affine.items():
            a, b = _occurrence_lengths(spec, edges)
            left -= a[:, None] * optics[j]
            right -= b[:, None] * optics[j]
        for k, width in enumerate(np.diff(edges)):
            if shadow is None:
                # Other rows in the batch may be entirely affine.
                radius, bounds, coefficient = None, None, None
            else:
                j, radius, impact = shadow
                bounds = impact[0] + edges[k : k + 2] * (impact[1] - impact[0])
                coefficient = optics[j]
            result[i] += width * _side_field(
                radius, bounds, left[k], right[k] - left[k], coefficient
            )
    return result


def box_field_average(geometry, r0, r1, n_hat, phase_start, phase_end, mu, delta_omega):
    """Mean unit field per prevalidated emitting flight and energy on CPU.

    Supply endpoints in Å, affine vacuum phases in radians on a common
    reference (rows × energies), and absorption and δE/(ℏc) in inverse Å
    (occurrences × energies). Feranchuk–Spence (2000), Eqs. 8, 10, 12–14
    with Beer–Lambert amplitude. In vacuum this is a phased sinc.
    Validation: coherent-formation-absorption
    """
    from .cxr._formation import formation_coefficients, formation_factor

    boxes = geometry._escape_solids("field average")
    start, end, mu, delta = (
        np.asarray(a, dtype=float) for a in (phase_start, phase_end, mu, delta_omega)
    )
    if (
        start.ndim != 2
        or start.shape != end.shape
        or len(start) != len(r0)
        or mu.shape != (len(boxes), start.shape[1])
        or delta.shape != mu.shape
        or np.any(mu < 0)
        or not all(np.isfinite(a).all() for a in (start, end, mu, delta))
    ):
        raise ValueError(
            "expected finite flight phases and occurrence optics with nonnegative attenuation"
        )
    if not start.shape[1]:
        return np.empty(start.shape, dtype=complex)
    try:
        owner, fraction, left, right = box_escape_pieces(r0, r1, n_hat, boxes)
    except _NonlinearSide:
        return _curved_field(boxes, r0, r1, n_hat, start, end, mu, delta)
    result = np.zeros(start.shape, dtype=complex)
    offset = 0
    for i, count in enumerate(np.bincount(owner, minlength=len(start))):
        section = slice(offset, offset + count)
        offset += count
        weight = fraction[section, None]
        a, b = left[section], right[section]
        # Keep each row's local coordinate independent of preceding flights.
        mid = np.cumsum(weight, axis=0) - 0.5 * weight
        slope = end[i] - start[i]
        phase = start[i] + mid * slope - 0.5 * ((a + b) @ delta)
        v = 0.5 * (weight * slope - (b - a) @ delta)
        factor = formation_factor(v, *formation_coefficients(a @ mu, b @ mu))
        result[i] = np.sum(weight * np.exp(1j * phase) * factor, axis=0)
    return result


def validate_cxr_assembly(request, xp):
    """Require a single emitting occurrence and preselected sample-frame tracks."""
    if xp is not np:
        raise ValueError("assembly CXR requires CPU")
    geometry, segments = request.layers, request.segments
    boxes = geometry._escape_solids("assembly CXR")
    indices = np.asarray(segments.get("layer"))
    if indices.shape != (len(segments["L_ang"]),) or indices.dtype.kind not in "iu":
        raise ValueError("assembly CXR requires integer occurrence indices in layer")
    if len(indices):
        index = int(indices[0])
        if not 0 <= index < len(geometry.paths) or np.any(indices != index):
            raise ValueError("assembly CXR requires one emitting occurrence per call")
        if geometry._volumes[index].crystal != request.crystal:
            raise ValueError("assembly CXR crystal must match emitting occurrence")
        volume = geometry._volumes[index]
        if (
            volume.box_expression is not None
            or volume.facets is not None
            or volume.cylinder is not None
        ):
            _check_contiguous_flights(volume, segments)
        else:
            _check_box_flights(boxes[index], segments)
    if not request.coherent:
        return
    # Escape and lateral phase can correlate. Pair complete sampled
    # fields including row delays. Validation: coherent-physical-bunch-population
    if request.physical_electrons is not None:
        if request.longitudinal_rms_fs is not None:
            raise ValueError(
                "assembly physical pairs require sampled arrival times, omit longitudinal_rms_fs"
            )
        return
    initial = segments.get("initial_r_ang")
    if initial is not None and np.any(np.asarray(initial)[:, :2]):
        raise ValueError("assembly CXR requires physical_electrons for transverse bunch offsets")


def _check_contiguous_flights(volume, segments):
    """Check both half-flights against the contiguous visit at the midpoint.

    A later visit cannot cover an intervening void. Coordinates and
    distances passed to the occurrence navigator are in mm.
    Validation: general-csg-navigation, xray-in-medium-resonance
    """
    rows = np.asarray(segments["r_mid"], dtype=float) / 1e7
    halves = np.asarray(segments["L_ang"], dtype=float) / 2e7
    # Subtracting the box centre in mm can round a face-ending chord
    # short. The independent Å partition still checks every open piece.
    scale = np.max(np.abs(volume.bounds.center_ang) + volume.bounds.half_extent_ang) / 1e7
    tolerance = 16 * np.finfo(float).eps * scale
    for p, v, half in zip(rows, np.asarray(segments["v_hat"]), halves, strict=True):
        for direction in (v, -v):
            visit = next(iter(volume.visits_mm(p, direction)), None)
            if visit is None or visit[0] != 0 or visit[1] + tolerance < half:
                raise ValueError("CXR flight must occupy one contiguous emitting chord")


def _box_roundoff(box, rows, axes, h):
    return (
        16
        * np.finfo(float).eps
        * (np.abs(rows) @ np.abs(axes.T) + h + np.abs(box.center_ang) @ np.abs(axes.T))
    )


def _check_box_flights(box, segments):
    """Validate original endpoints before rounding piece midpoints."""
    axes = np.asarray(box.axes, dtype=np.longdouble)
    rows = np.asarray(segments["r_mid"], dtype=np.longdouble)
    half = np.asarray(segments["L_ang"])[:, None] * np.asarray(segments["v_hat"]) / 2
    q = (rows - box.center_ang) @ axes.T
    h = np.asarray(box.half_extent_ang)
    extent = np.abs(q) + np.abs(half @ axes.T)
    tolerance = _box_roundoff(box, rows, axes, h)
    if np.any(extent > h + tolerance) or np.any(np.abs(q) >= h):
        raise ValueError("CXR flight must lie inside its emitting box")
