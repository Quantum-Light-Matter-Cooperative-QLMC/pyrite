"""CPU secant panels for dispersive crystal lines through finite cylinders."""

import numpy as np

from ..transport.photon_navigation import _cylinder_local
from ._assembly_escape import (
    _cylinder_shadow,
    _face_counts,
    _NonlinearSide,
    _occurrence_bounds,
    _occurrence_lengths,
)

# Geometry controls, not a relative error guarantee for spectral bins.
_SLOPE_STEP = 1e-3
_PATH_ERROR_ANG = 0.01
_MAX_PANELS = 4096


def _contacts(shadow, interval, emitting):
    """Choose the lower and upper forward contacts on an open shadow piece.

    Same radial/cap intersection as segment escape. A source clamp has
    zero slope. A missed passive body gives no contacts.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    radius, impact, _, gate, (origin, caps) = shadow
    t = interval.mean()
    weights = np.array([1 - t, t])
    b = abs(impact @ weights)
    if b >= radius or (gate is not None and not -gate[1] <= gate[0] @ weights < gate[1]):
        if emitting:
            raise ValueError("CXR source outside emitting cylinder")
        return ()
    half = np.sqrt((radius - b) * (radius + b))
    near = [(origin @ weights, "source"), (-half, "side")]
    far = [(half, "side")]
    if caps is not None:
        a, z = caps @ weights
        near.append((a, "cap"))
        far.append((z, "cap"))
    start, entry = max(near)
    end, exit_face = min(far)
    hit = start < end
    if (hit and entry == "source") != emitting:
        raise ValueError("CXR source must start inside the emitting occurrence only")
    return (entry, exit_face) if hit else ()


def _panel_count(shadow, interval, contacts):
    """Bound secant sag in Å and dimensionless Snell slope variation.

    For s=sqrt(R²-b²), |s''|=R²/s³ per Å. The interpolation error
    is bounded by max|s''| times step²/8 per wall before division by
    transverse speed. A cap-only chord needs no subdivision.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    walls = contacts.count("side")
    if not walls:
        return 1
    radius, impact, speed = shadow[:3]
    pair = impact @ np.stack((1 - interval, interval))
    b = max(abs(pair))
    if b >= radius:
        raise ValueError("nonlinear cylinder line at grazing incidence")
    half = np.sqrt((radius - b) * (radius + b))
    curvature = walls * radius**2 / (speed * half**3)
    width = abs(pair[1] - pair[0])
    needed = width * max(curvature / _SLOPE_STEP, np.sqrt(curvature / (8 * _PATH_ERROR_ANG)))
    if not np.isfinite(needed):
        raise ValueError("nonlinear cylinder line exceeds panel budget")
    return max(1, int(np.ceil(needed)))


def _wall(body, ray, shadow, weights):
    """Return radial half chords, mean normal ratios and worst slope.

    Zhai SI Eqs. 7–9. Integrate b/s along a straight panel by
    rationalizing the difference of the two half chords. At fixed
    impact this reduces to the local side normal divided by its ray cosine.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    radius, impact, speed = shadow[:3]
    b = impact @ weights
    half = np.sqrt((radius - abs(b)) * (radius + abs(b)))
    axes = np.asarray(body.axes, dtype=np.longdouble)
    u, v = _cylinder_local(axes, ray)[:2] / speed
    along = u * axes[0] + v * axes[1]
    across = u * axes[1] - v * axes[0]
    ratio = (b[:-1] + b[1:]) / (half[:-1] + half[1:])
    bound = radius / (speed * np.minimum(half[:-1], half[1:]))
    return half, along, ratio[:, None] * across, bound


def _add_cylinder(body, ray, shadow, weights, contacts, column, lengths, variation):
    """Signed wall and cap contributions to the layered phase (Å).

    Exit minus entry gives the full chord. Two cap gradients cancel.
    Bound every wall separately and retain its variation for the net slope.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    _, _, speed, _, (origin, caps) = shadow
    distances = np.zeros(weights.shape[1], dtype=np.longdouble)
    if "side" in contacts:
        half, along, transverse, bound = _wall(body, ray, shadow, weights)
    for k, contact in enumerate(contacts):
        sign = 2 * k - 1
        if contact == "source":
            continue
        if contact == "cap":
            distances += sign * ((caps[k] - origin) @ weights) / speed
            if column is None:
                continue
            normal = np.asarray(body.axes[2], dtype=np.longdouble)
            slope = -sign * normal / (normal @ ray)
            column[:, :3] += slope
            column[:, 3] = np.maximum(column[:, 3], slope @ slope)
        else:
            distances += (half - sign * (origin @ weights)) / speed
            if column is None:
                continue
            column[:, :3] -= (sign * along + transverse) / speed
            column[:, 3] = np.maximum(column[:, 3], bound**2)
            variation += _SLOPE_STEP / contacts.count("side")
    lengths[:] = np.maximum(0, np.stack((distances[:-1], distances[1:])))


def _panel_edges(shadows, contacts, interval, remaining):
    """Retry an over-budget uniform grid with local curvature bounds.

    Bisection preserves the active contacts on each open subinterval.
    Use the same per-wall error tests and a common grid for all materials.
    An affine piece still needs only one panel.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """

    def required(span):
        return max(_panel_count(s, span, contacts[j]) for j, s in shadows.items())

    count = required(interval)
    if count <= remaining:
        return np.linspace(*interval, count + 1, dtype=np.longdouble)
    # Recompute worst curvature locally. A short uniform run amortizes
    # the bound evaluation without spending the entire budget near a rim.
    pending = [interval]
    runs = []
    while pending:
        span = pending.pop()
        count = required(span)
        if count > 32:
            middle = span.mean()
            if not span[0] < middle < span[1]:
                raise ValueError("unresolved cylinder line panel")
            pending.extend((np.array([middle, span[1]]), np.array([span[0], middle])))
        else:
            remaining -= count
            runs.append(np.linspace(*span, count, endpoint=False, dtype=np.longdouble))
        if len(pending) > remaining:
            raise ValueError("nonlinear cylinder line exceeds panel budget")
    return np.concatenate([*runs, interval[1:]])


def _panels(boxes, ray, keys, emitter, affine, shadows, interval, remaining):
    """Use the finest required partition across all materials on this interval.

    Sum mean gradients by composition, preserving the mixed-root critical
    guard even for a single curved exit. Affine pieces have zero variation.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    contacts = {j: _contacts(s, interval, j == emitter) for j, s in shadows.items()}
    edges = _panel_edges(shadows, contacts, interval, remaining)
    count = len(edges) - 1
    if np.any(np.diff(edges) <= 0):
        raise ValueError("unresolved cylinder line panel")
    weights = np.stack((1 - edges, edges))
    paths = np.zeros((2, count, len(boxes)), dtype=np.longdouble)
    if keys is None:
        # Intensity uses the same one-sided paths without Snell gradients.
        for j, body in enumerate(boxes):
            if j in shadows:
                _add_cylinder(
                    body, ray, shadows[j], weights, contacts[j], None, paths[:, :, j], None
                )
            else:
                paths[:, :, j] = _occurrence_lengths(affine[j], edges)
        return np.diff(edges), paths, ()
    gradients = np.zeros((count, len(boxes), 4), dtype=np.longdouble)
    variation = np.zeros((count, len(boxes)), dtype=np.longdouble)
    for j, key in enumerate(keys):
        idx = emitter if key == keys[emitter] else keys.index(key)
        column = gradients[:, idx]
        if j in shadows:
            _add_cylinder(
                boxes[j],
                ray,
                shadows[j],
                weights,
                contacts[j],
                column,
                paths[:, :, j],
                variation[:, idx],
            )
            continue
        paths[:, :, j] = _occurrence_lengths(affine[j], edges)
        for _, faces in _face_counts(*affine[j], interval, j == emitter):
            for normal, mult in faces.items():
                if mult:
                    p = np.asarray(normal)
                    slope = -p / (p @ ray)
                    column[:, :3] += mult * slope
                    column[:, 3] = np.maximum(column[:, 3], slope @ slope)
    total = np.linalg.norm(gradients[:, :, :3], axis=2) + variation
    gradients[:, :, 3] = np.maximum(gradients[:, :, 3], total**2)
    return np.diff(edges), paths, gradients


def curved_line_pieces(boxes, endpoints, ray, emitter, keys):
    """Partition at actual shadow switches before approximating curved lengths.

    Straight-ray layered phase, with a common flight clock. Constant
    impact remains on the exact affine path.
    Validation: segment-escape-average, xray-in-medium-resonance, xray-layered-escape-phase
    """
    cuts = {0, 1}
    affine, shadows = {}, {}
    for j, body in enumerate(boxes):
        try:
            affine[j] = _occurrence_bounds(body, endpoints, ray, cuts, emitting=j == emitter)
        except _NonlinearSide:
            shadows[j] = _cylinder_shadow(body, endpoints, ray, cuts)
    edges = np.array(sorted(cuts), dtype=np.longdouble)
    remaining = _MAX_PANELS
    for k in range(len(edges) - 1):
        piece = _panels(boxes, ray, keys, emitter, affine, shadows, edges[k : k + 2], remaining)
        remaining -= len(piece[0])
        yield piece
