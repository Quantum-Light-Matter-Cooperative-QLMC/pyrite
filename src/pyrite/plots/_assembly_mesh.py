"""Display-only triangles in lab mm for browser and VTK assembly inspection."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from .._scene_geometry import crystal_mesh
from ..campaign.assembly import Box, Cylinder, Sphere

if TYPE_CHECKING:
    from ..geometry import Assembly, Placement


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


def assembly_meshes(
    assembly: Assembly, *, resolution: int = 48
) -> Iterator[tuple[str, Placement, np.ndarray, np.ndarray]]:
    """Yield outward-wound closed surfaces. Never feed these back into tracking."""
    if not isinstance(resolution, int) or not 8 <= resolution <= 256 or resolution % 4:
        raise ValueError("resolution must be a multiple of four between 8 and 256")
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
        else:
            raise ValueError(f"{path}: no 3D surface for {type(item).__name__}")
        pose = part.pose
        axes = np.asarray((pose.x_axis, pose.y_axis, pose.normal))
        yield path, part, points @ axes + pose.center_mm, faces
