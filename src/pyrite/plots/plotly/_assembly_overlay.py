"""Laboratory comparisons for geometry inspection only."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from ...montecarlo.trajectories import (
    TrajectoryArtifactError,
    case_digest,
    field_units,
    read_trajectory_header,
    transport_view,
)
from ...montecarlo.trajectory_export import _SegmentBlocks
from ...montecarlo.trajectory_scene import _scene_frame

if TYPE_CHECKING:
    from ...detectors import PlanarPose
    from ...montecarlo.trajectory_selection import TrajectorySelection


def _lines(points, **kwargs):
    """Keep each pair independent, even for adjacent histories."""
    pairs = np.asarray(points).reshape(-1, 2, 3)
    coords = np.full((len(pairs), 3, 3), np.nan)
    coords[:, :2] = pairs
    x, y, z = coords.reshape(-1, 3).T
    return go.Scatter3d(x=x, y=y, z=z, mode="lines", connectgaps=False, **kwargs)


def add_section(fig, vertices, faces, plane: PlanarPose, *, name="STL section", allow_miss=False):
    """Intersect a transverse plane with each triangle, without stitching."""
    delta = vertices - plane.center_mm
    distances = delta @ plane.normal
    scale = np.max(np.abs(vertices), axis=1) + np.max(np.abs(plane.center_mm))
    if np.any(np.abs(distances) <= 16 * np.finfo(float).eps * scale):
        raise ValueError("Section unresolved at a mesh vertex; offset the plane")
    other = np.roll(faces, -1, axis=1)
    crosses = (distances[faces] < 0) != (distances[other] < 0)
    if not crosses.any():
        if allow_miss:
            return False
        raise ValueError("Section misses the STL shell")
    a, b = faces[crosses], other[crosses]
    fraction = distances[a] / (distances[a] - distances[b])
    points = vertices[a] + fraction[:, None] * (vertices[b] - vertices[a])
    fig.add_trace(
        _lines(
            points,
            name=name,
            line=dict(color="#103854", width=7),
            meta=dict(center_mm=plane.center_mm, normal=plane.normal),
        )
    )
    return True


def _hover(group, vacuum, start, stop):
    fields = (
        {"vacuum_elec_id": "Primary", "vacuum_t_ang": "start (Å/c)"}
        if vacuum
        else {
            "electron_id": "Primary",
            "track_id": "track",
            "parent_id": "parent",
            "generation": "generation",
            "layer": "layer",
            "region_id": "region",
            "t_start_ang": "start (Å/c)",
            "t_end_ang": "end (Å/c)",
        }
    )
    columns = [(label, group[key][start:stop]) for key, label in fields.items() if key in group]
    return [
        " · ".join(f"{label} {values[i]}" for label, values in columns) for i in range(stop - start)
    ]


def _add_steps(fig, group, decoder, ranges, vacuum):
    if not ranges:
        return
    required = ("vacuum_start_ang", "vacuum_end_ang") if vacuum else ("r_mid", "L_ang", "v_hat")
    for key in required:
        if key not in group or group[key].attrs.get("units") != field_units(key):
            raise TrajectoryArtifactError(f"Missing field or incompatible units for {key}")
    points = np.concatenate([decoder.points(vacuum, a, b) for a, b in ranges]) / 1e7
    if not np.isfinite(points).all():
        raise TrajectoryArtifactError("Nonfinite saved trajectory coordinates")
    labels = [label for a, b in ranges for label in _hover(group, vacuum, a, b)]
    fig.add_trace(
        _lines(
            points,
            name="Saved vacuum" if vacuum else "Saved material",
            line=dict(
                color="#57458f" if vacuum else "#00826e",
                width=5,
                dash="dash" if vacuum else "solid",
            ),
            text=np.repeat(labels, 3),
            hovertemplate="%{text}<br>(%{x:.10g}, %{y:.10g}, %{z:.10g}) mm<extra></extra>",
        )
    )


def add_comparison(fig, selection: TrajectorySelection, limit: int):
    """Compare selected HDF5 steps, without inferring scene membership."""
    import h5py

    count = sum(b - a for a, b in (*selection.ranges, *selection.vacuum_ranges))
    if count > limit:
        raise TrajectoryArtifactError(f"{count} selected steps exceed display limit {limit}")
    header = read_trajectory_header(selection.path)
    metadata = dict(fig.layout.meta or {})
    with h5py.File(selection.path, "r") as handle:
        case, scene, rotation, origin = _scene_frame(handle)
        if case_digest(case) != header["case_sha256"]:
            raise TrajectoryArtifactError("Saved trajectory case digest mismatch")
        if scene is not None:
            if case_digest(scene) != header.get("scene_sha256"):
                raise TrajectoryArtifactError("Saved trajectory scene digest mismatch")
            if "assembly_digest" in scene and scene["assembly_digest"] != metadata.get(
                "assembly_digest"
            ):
                raise TrajectoryArtifactError("Saved trajectory assembly digest mismatch")
        group = transport_view(handle)
        decoder = _SegmentBlocks(group, handle.get("transport_order"), rotation, origin * 1e7)
        _add_steps(fig, group, decoder, selection.ranges, False)
        _add_steps(fig, group, decoder, selection.vacuum_ranges, True)
    metadata["comparison"] = dict(
        case_sha256=header["case_sha256"],
        selection=selection.request,
        total_segments=int(header["segment_count"]),
        sample_origin_lab_mm=origin.tolist(),
        sample_to_lab_R=rotation.tolist(),
    )
    fig.update_layout(meta=metadata)
