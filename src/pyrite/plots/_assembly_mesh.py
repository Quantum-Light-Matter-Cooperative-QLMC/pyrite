"""Display-only triangles in lab mm for browser and VTK assembly inspection."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from importlib import import_module

import numpy as np

from .._planar_geometry import PlanarPose
from .._scene_geometry import crystal_mesh
from ..campaign.assembly import (
    CSG,
    Assembly,
    Box,
    Cylinder,
    Placement,
    ProfileSlab,
    Quadric,
    Sphere,
    _compose,
)


def _round_mesh(item: Cylinder | Sphere, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Join latitude rings from bottom to top with one vertex per pole or cap center."""
    angle = np.arange(n) * (2 * np.pi / n)
    if isinstance(item, Cylinder):
        half = item.length_mm / 2
        levels = np.array([-half, half])
        radii = np.full(2, item.radius_mm)
    else:
        half = item.radius_mm
        lat = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[1:-1]
        levels = half * np.sin(lat)
        radii = half * np.cos(lat)

    rings = np.stack(
        (
            np.outer(radii, np.cos(angle)),
            np.outer(radii, np.sin(angle)),
            np.broadcast_to(levels[:, None], (len(levels), n)),
        ),
        axis=-1,
    ).reshape(-1, 3)
    vertices = np.vstack((rings, [0.0, 0.0, -half], [0.0, 0.0, half]))
    ids = np.arange(len(rings)).reshape(-1, n)
    following = np.roll(ids, -1, axis=1)
    lower = ids[:-1].ravel()
    next_lower = following[:-1].ravel()
    pole = np.full(n, len(rings))
    faces = np.vstack(
        (
            np.column_stack((pole, following[0], ids[0])),
            np.column_stack((lower, next_lower, next_lower + n)),
            np.column_stack((lower, next_lower + n, lower + n)),
            np.column_stack((pole + 1, ids[-1], following[-1])),
        )
    )
    return vertices, faces


def _profile_mesh(item: ProfileSlab) -> tuple[np.ndarray, np.ndarray]:
    """Join rectangular sections along x, retaining every front slope exactly."""
    x, front = np.asarray(item.knots_mm).T
    half = item.height_mm / 2
    back = np.full(len(x), item.back_mm)
    # The four corners of each section wind toward +x. Keep back vertices
    # at every knot so adjacent trapezoids meet without T-junctions.
    vertices = np.column_stack(
        (
            np.repeat(x, 4),
            np.tile((-half, half, half, -half), len(x)),
            np.column_stack((front, front, back, back)).ravel(),
        )
    )
    rings = np.arange(len(vertices)).reshape(-1, 4)
    start = rings[:-1].ravel()
    end = np.roll(rings[:-1], -1, axis=1).ravel()
    cap = np.array([[0, 1, 2], [0, 2, 3]])
    faces = np.vstack(
        (
            cap[:, ::-1],
            np.column_stack((start, end, end + 4)),
            np.column_stack((start, end + 4, start + 4)),
            cap + rings[-1, 0],
        )
    )
    return vertices, faces


def _bounds(item, pose: PlanarPose) -> tuple[np.ndarray, np.ndarray]:
    """Conservative local bounds. A cutter cannot enlarge its host."""
    if isinstance(item, CSG):
        left = _bounds(item.left, _compose(pose, item.left_pose))
        if item.operation == "difference":
            return left
        right = _bounds(item.right, _compose(pose, item.right_pose))
        if item.operation == "union":
            return np.minimum(left[0], right[0]), np.maximum(left[1], right[1])
        return np.maximum(left[0], right[0]), np.minimum(left[1], right[1])
    center = np.asarray(pose.center_mm)
    if isinstance(item, (Box, Quadric)):
        axes = np.asarray((pose.x_axis, pose.y_axis, pose.normal))
        radius = np.asarray(item.size_mm) @ np.abs(axes) / 2
    elif isinstance(item, Cylinder):
        transverse = np.hypot(pose.x_axis, pose.y_axis)
        radius = item.radius_mm * transverse + item.length_mm / 2 * np.abs(pose.normal)
    else:
        radius = item.radius_mm
    return center - radius, center + radius


def _boolean_mesh(path: str, part: Placement, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample analytic membership in the solid frame before applying the lab pose."""
    try:
        marching_cubes = import_module("skimage.measure").marching_cubes
    except ImportError as exc:
        raise ImportError(
            f"{path}: 3D Boolean previews require scikit-image (Pixi viz environment). "
            "Use Assembly.section or Assembly.trace for dependency-free probes."
        ) from exc

    identity = PlanarPose((0.0, 0.0, 0.0))
    low, high = _bounds(part.item, identity)
    spacing = (high - low) / n
    if not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError(f"{path}: empty or unrepresentable CSG bounds")
    local = Assembly((replace(part, pose=identity),))
    x, y, z = low[:, None] + spacing[:, None] * (np.arange(n) + 0.5)
    # Keep a zero border so faces on the bounds close at half-grid offsets.
    mask = np.zeros((n + 2,) * 3, dtype=bool)
    for k, height in enumerate(z, start=1):
        plane = PlanarPose((0.0, 0.0, height))
        mask[1:-1, 1:-1, k] = local.section(plane, x_mm=x, y_mm=y).T >= 0
    if not mask.any():
        raise ValueError(f"{path}: CSG is empty or unresolved at resolution {n}")
    points, faces, _, _ = marching_cubes(mask, 0.5, gradient_direction="ascent")
    return low + (points.astype(float) - 0.5) * spacing, faces


def check_resolution(resolution: int) -> None:
    """Reject a mesh resolution that is not a multiple of four in [8, 256]."""
    if not isinstance(resolution, int) or not 8 <= resolution <= 256 or resolution % 4:
        raise ValueError("resolution must be a multiple of four between 8 and 256")


def assembly_meshes(
    assembly: Assembly, *, resolution: int = 48
) -> Iterator[tuple[str, Placement, np.ndarray, np.ndarray]]:
    """Yield outward-wound closed surfaces. Never feed these back into tracking."""
    check_resolution(resolution)
    for path, part in assembly.occurrences().items():
        item = part.item
        if isinstance(item, Box):
            x, y, z = item.size_mm
            points, faces = crystal_mesh(-x / 2, x / 2, -y / 2, y / 2, z)
            points[:, 2] -= z / 2
            # The legacy drawing mesh winds both z faces in the same direction.
            faces[:2] = faces[:2, ::-1]
        elif isinstance(item, (Cylinder, Sphere)):
            points, faces = _round_mesh(item, resolution)
        elif isinstance(item, ProfileSlab):
            points, faces = _profile_mesh(item)
        elif isinstance(item, (CSG, Quadric)):
            points, faces = _boolean_mesh(path, part, resolution)
        else:
            raise ValueError(f"{path}: no 3D surface for {type(item).__name__}")
        pose = part.pose
        axes = np.asarray((pose.x_axis, pose.y_axis, pose.normal))
        yield path, part, points @ axes + pose.center_mm, faces
