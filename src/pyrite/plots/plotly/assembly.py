"""Interactive lab-frame assembly preview with no transport side effects."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from ...campaign.assembly import CSG
from .._assembly_mesh import assembly_meshes
from .._style import assembly_color
from ._assembly_overlay import add_comparison, add_section
from .camera import CAMERA_PRESETS, scene_camera

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...campaign.stl import STLMesh
    from ...detectors import PlanarPose
    from ...geometry import Assembly
    from ...materials.catalog import MaterialCatalog
    from ...montecarlo.trajectory_selection import TrajectorySelection


def _hover(text: str) -> str:
    """Escape user text for HTML and break Plotly ``%{...}`` references."""
    return escape(text).replace("%{", "%\u200b{")


def _camera_buttons() -> list[dict]:
    buttons = []
    for label, (axis, azimuth, elevation) in CAMERA_PRESETS.items():
        camera = scene_camera(azimuth, elevation, 1.7, orbit_axis=axis, orthographic=True)
        buttons.append(
            dict(label=label.capitalize(), method="relayout", args=[{"scene.camera": camera}])
        )
    return buttons


def assembly_figure(
    assembly: Assembly,
    *,
    probe: tuple[Sequence[float], Sequence[float]] | None = None,
    comparison: TrajectorySelection | None = None,
    max_segments: int = 10000,
    resolution: int = 48,
) -> go.Figure:
    """Inspect an experimental assembly in lab mm, with one mesh per occurrence.

    Pass a saved trajectory selection as comparison for an unassociated
    overlay capped at max_segments steps including vacuum legs.
    The optional probe is (origin_mm, unit_direction). Its segments use the
    analytic CPU preview through the last exit. Red indicates sampled overlap.
    Curved surfaces use a multiple of four from 8 to 256 angular divisions.
    Boolean solids use scikit-image and the same count per local grid axis.
    Small features can be lost in this display approximation. Save the returned Plotly figure with
    write_html(include_plotlyjs=True) for an offline viewer.
    """
    fig = go.Figure()
    colors = _add_assembly(fig, assembly, resolution)
    has_hits = _add_probe(fig, assembly, probe, colors)
    if comparison is not None:
        add_comparison(fig, comparison, max_segments)
    return _finish(fig, "Assembly inspection", resolution, has_hits=has_hits)


def stl_figure(
    mesh: STLMesh,
    *,
    pose: PlanarPose,
    reference: Assembly | None = None,
    section: PlanarPose | None = None,
    comparison: TrajectorySelection | None = None,
    max_segments: int = 10000,
    resolution: int = 48,
) -> go.Figure:
    """Place one unbound STL surface for visual comparison in lab mm.

    The pose maps the file origin and axes into the lab. Reference solids
    use the assembly display resolution. Imported triangles remain intact.
    A section plane draws transverse cuts in lab mm. As in assembly_figure,
    comparison overlays selected saved steps up to max_segments.
    No transport, material assignment or analytic probe is implied.
    """
    fig = go.Figure()
    if reference is not None:
        _add_assembly(fig, reference, resolution)
    axes = np.asarray((pose.x_axis, pose.y_axis, pose.normal))
    x, y, z = (mesh.vertices_mm @ axes + pose.center_mm).T
    i, j, k = mesh.faces.T
    fig.add_trace(
        go.Mesh3d(
            x=x,
            y=y,
            z=z,
            i=i,
            j=j,
            k=k,
            name="STL (unbound)",
            showlegend=True,
            color="#b74785",
            flatshading=True,
            meta=dict(
                source_sha256=mesh.source_sha256,
                mm_per_unit=mesh.mm_per_unit,
                digest=mesh.digest(),
                origin_mm=pose.center_mm,
                axes=axes.tolist(),
            ),
            hovertemplate=(
                f"<b>Unbound STL</b><br>{mesh.mm_per_unit:g} mm per file unit"
                "<br>(%{x:.5g}, %{y:.5g}, %{z:.5g}) mm<extra></extra>"
            ),
        )
    )
    if section is not None:
        add_section(fig, np.column_stack((x, y, z)), mesh.faces, section)
    if comparison is not None:
        add_comparison(fig, comparison, max_segments)
    return _finish(fig, "STL inspection · unbound", resolution)


def cad_figure(
    snapshot: dict,
    *,
    catalog: MaterialCatalog,
    section: PlanarPose | None = None,
    comparison: TrajectorySelection | None = None,
    max_segments: int = 10000,
) -> go.Figure:
    """Recheck a frozen inspection and show all occurrences in lab mm.

    Exclusions stay visible in gray for review. Optional transverse sections
    and unassociated track comparisons follow stl_figure. No CAD reader runs.
    """
    from ...campaign.cad import freeze_inspection

    if snapshot.get("schema") != "pyrite.cad-inspection.v1":
        raise ValueError("expected a CAD inspection snapshot")
    checked = freeze_inspection(snapshot["geometry"], snapshot["bindings"], catalog=catalog)
    data = checked["geometry"]
    bindings = checked["bindings"]
    fig = go.Figure()
    fig.update_layout(
        meta=dict(source_sha256=data["source_sha256"], geometry_sha256=bindings["geometry_sha256"])
    )
    cut = False
    for index, (key, row) in enumerate(bindings["assignments"].items()):
        node = data["nodes"][key]
        tri = np.asarray(data["definitions"][node["definition"]])
        pose = np.asarray(node["lab_mm"])
        vertices = tri.reshape(-1, 3) @ pose[:, :3].T + pose[:, 3]
        faces = np.arange(len(vertices)).reshape(-1, 3)
        if "exclude" in row:
            label = f"{key} (excluded)"
            description = row["exclude"]
            color = "#999999"
        else:
            label = row["path"]
            ref = row["substance"]
            description = f"{row['role']} · {ref['kind']} · {ref['key']}"
            color = assembly_color(index)
        fig.add_trace(
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                name=label,
                showlegend=True,
                flatshading=True,
                color=color,
                meta=dict(occurrence=key, definition=node["definition"], binding=row),
                hovertemplate=f"<b>{_hover(label)}</b> · {key}<br>{_hover(description)}"
                "<br>(%{x:.5g}, %{y:.5g}, %{z:.5g}) mm<extra></extra>",
            )
        )
        if section is not None:
            cut |= add_section(
                fig, vertices, faces, section, name=f"{label} section", allow_miss=True
            )
    if section is not None and not cut:
        raise ValueError("Section misses all imported shells")
    if comparison is not None:
        add_comparison(fig, comparison, max_segments)
    return _finish(fig, "CAD inspection", 0)


def _add_assembly(fig: go.Figure, assembly: Assembly, resolution: int) -> dict[str, str]:
    colors = {}
    sampled = False
    for index, (path, part, points, triangles) in enumerate(
        assembly_meshes(assembly, resolution=resolution)
    ):
        assert part.substance is not None
        sampled |= isinstance(part.item, CSG)
        ref = part.substance
        color = colors[path] = assembly_color(index)
        x, y, z = points.T
        i, j, k = triangles.T
        fig.add_trace(
            go.Mesh3d(
                x=x,
                y=y,
                z=z,
                i=i,
                j=j,
                k=k,
                name=path,
                showlegend=True,
                legendgroup=path,
                color=color,
                opacity=1.0,
                flatshading=True,
                lighting=dict(ambient=0.65, diffuse=0.75, specular=0.18, roughness=0.75),
                meta=dict(
                    path=path,
                    role=part.role,
                    substance=ref.key,
                    namespace=ref.kind,
                    label=part.label,
                ),
                hovertemplate=(
                    f"<b>{_hover(path)}</b><br>{_hover(part.label or type(part.item).__name__)}"
                    f"<br>{ref.kind} · {_hover(ref.key)}<br>Role · {part.role}"
                    "<br>(%{x:.5g}, %{y:.5g}, %{z:.5g}) mm<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        meta=dict(assembly_digest=assembly.digest(), sampled_csg=sampled, resolution=resolution)
    )
    return colors


def _finish(fig: go.Figure, title: str, resolution: int, *, has_hits: bool = False) -> go.Figure:
    metadata = dict(fig.layout.meta or {})
    if metadata.get("sampled_csg"):
        title += f" · sampled CSG ({resolution}³)"
    if "comparison" in metadata:
        info = metadata["comparison"]
        title += f" · unassociated comparison ({info['selection']['segments']}/{info['total_segments']} material steps)"
    buttons = _camera_buttons()
    buttons.insert(
        0,
        dict(
            label="Overview",
            method="relayout",
            args=[{"scene.camera": scene_camera(-64, 25, 1.7, orthographic=True)}],
        ),
    )
    mesh_indices = [i for i, trace in enumerate(fig.data) if trace.type == "mesh3d"]
    common = dict(
        type="buttons",
        direction="right",
        xanchor="left",
        yanchor="bottom",
        y=1.01,
        bordercolor="#d7e0e7",
        bgcolor="white",
        showactive=False,
    )
    fig.update_layout(
        title=dict(
            text=title,
            x=0.035,
            y=0.97,
        ),
        margin=dict(t=108, r=28, b=50, l=20),
        height=700,
        template="plotly_white",
        font=dict(family="Arial, sans-serif", color="#183044"),
        legend=dict(title="Occurrences", x=1.01, y=0.96, groupclick="togglegroup"),
        meta=dict(metadata, units="mm", frame="lab"),
        scene=dict(
            domain=dict(y=[0.10 if has_hits else 0.0, 1.0]),
            **_fixed_frame(fig),
            camera=buttons[0]["args"][0]["scene.camera"],
            dragmode="orbit",
        ),
        updatemenus=[
            dict(common, x=0.01, buttons=buttons),
            dict(
                common,
                x=1.0,
                xanchor="right",
                buttons=[
                    dict(label=label, method="restyle", args=[{"opacity": opacity}, mesh_indices])
                    for label, opacity in (("Solid", 1.0), ("Translucent", 0.32))
                ],
            ),
        ],
    )
    return fig


def _add_probe(
    fig: go.Figure,
    assembly: Assembly,
    probe: tuple[Sequence[float], Sequence[float]] | None,
    colors: dict[str, str],
) -> bool:
    """Draw the analytic path and reserve space for its strip on a hit."""
    spans = assembly.trace(*probe) if probe is not None else ()
    if spans:
        strip = []
        for index, span in enumerate(spans):
            x, y, z = zip(span.start_mm, span.end_mm, strict=True)
            color = (
                "#d63434"
                if len(span.paths) > 1
                else colors[span.paths[0]]
                if span.paths
                else "#36445a"
            )
            owners = _hover(" + ".join(span.paths) or "Vacuum")
            strip.append(color if span.paths else "#dae4ec")
            fig.add_trace(
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode="lines+markers",
                    name="Probe",
                    legendgroup="probe",
                    showlegend=index == 0,
                    line=dict(color=color, width=7, dash="solid" if span.paths else "dash"),
                    marker=dict(size=3, color=color),
                    meta=dict(paths=span.paths, length_mm=span.length_mm),
                    hovertemplate=f"<b>{owners}</b><br>{span.length_mm:.7g} mm<extra></extra>",
                )
            )

        fig.add_trace(
            go.Bar(
                orientation="h",
                y=["Probe"] * len(spans),
                base=[s.entry_mm for s in spans],
                x=[s.length_mm for s in spans],
                marker_color=strip,
                showlegend=False,
                text=[" + ".join(s.paths) or "Vacuum" for s in spans],
                textposition="none",
                hovertemplate="<b>%{text}</b><br>%{x:.6g} mm<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis=dict(
                domain=[0.04, 0.98],
                range=[0, spans[-1].exit_mm],
                fixedrange=True,
                title="Distance along probe (mm)",
            ),
            yaxis=dict(domain=[0.0, 0.045], fixedrange=True, showticklabels=False),
        )
        hits = sum(len(s.paths) > 1 for s in spans)
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.04,
            y=0.05,
            showarrow=False,
            xanchor="left",
            yanchor="bottom",
            text=f"<b>Probe</b>   ·   {len(spans)} intervals   ·   overlaps in red ({hits})   ·   gray is vacuum",
        )
    elif probe is not None:
        fig.add_annotation(
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.0,
            text="Probe misses all solids",
            showarrow=False,
        )

    return bool(spans)


def _fixed_frame(fig: go.Figure) -> dict:
    """Freeze the full lab frame across legend toggles, excluding the 2D strip."""
    axes = {}
    widths = {}
    spatial = [t for t in fig.data if t.type in ("mesh3d", "scatter3d")]
    for name in "xyz":
        coords = [getattr(t, name) for t in spatial]
        low = min((np.nanmin(a) for a in coords), default=0.0)
        high = max((np.nanmax(a) for a in coords), default=1.0)
        width = widths[name] = high - low
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Cannot display an unresolved 3D extent")
        margin = width / 32
        axes[name + "axis"] = dict(
            title=f"{name.upper()} (mm)",
            range=[low - margin, high + margin],
            autorange=False,
            showbackground=False,
            gridcolor="#d7e0e7",
            zerolinecolor="#aabcc9",
        )
    scale = 1.75 / max(widths.values())
    ratio = {name: width * scale for name, width in widths.items()}
    return dict(axes, aspectmode="manual", aspectratio=ratio)
