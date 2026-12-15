"""Geometry-only inspection of reusable placements."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from ..._planar_geometry import PlanarPose

if TYPE_CHECKING:
    from ...geometry import Assembly


def plot_assembly_section(
    assembly: Assembly,
    plane: PlanarPose,
    *,
    size_mm: tuple[float, float],
    pixels: tuple[int, int] = (600, 400),
    probe_y_mm: float = 0.0,
) -> Figure:
    """Show a sampled section and a continuous horizontal probe (experimental).

    The image covers full width and height in mm around the plane center.
    Pixels are (columns, rows). The probe follows local +x from the left
    edge at local y = probe_y_mm. Red marks multiple owners, gray vacuum.
    The probe can resolve intervals missed by the image samples. Neither
    method certifies absence of overlaps or admits a simulation backend.
    """
    width, height = size_mm
    nx, ny = pixels
    if not np.isfinite(size_mm).all() or min(width, height) <= 0:
        raise ValueError("size_mm must contain positive finite lengths")
    if any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in pixels):
        raise ValueError("pixels must contain two positive integers")
    if not -height / 2 <= probe_y_mm <= height / 2:
        raise ValueError("probe_y_mm must lie within the section")

    x = ((np.arange(nx) + 0.5) / nx - 0.5) * width
    y = ((np.arange(ny) + 0.5) / ny - 0.5) * height
    labels = assembly.section(plane, x_mm=x, y_mm=y)
    origin = (
        np.asarray(plane.center_mm)
        - width / 2 * np.asarray(plane.x_axis)
        + probe_y_mm * np.asarray(plane.y_axis)
    )
    spans = assembly.trace(origin, plane.x_axis)

    parts = assembly.occurrences()
    palette = ("#177e89", "#efad47", "#595ca6", "#66a249", "#bb6293", "#4679bb")
    colors = {path: palette[i % len(palette)] for i, path in enumerate(parts)}
    overlap, vacuum = "#d63434", "#edf1f5"
    cmap = ListedColormap([overlap, vacuum, *colors.values()])
    fig, (image, bar) = plt.subplots(
        2, 1, figsize=(9, 5.5), sharex=True, height_ratios=(8, 1), layout="compressed"
    )
    image.imshow(
        labels,
        cmap=cmap,
        origin="lower",
        interpolation="nearest",
        vmin=-2,
        vmax=len(parts) - 1,
        extent=(-width / 2, width / 2, -height / 2, height / 2),
    )
    image.set_adjustable("box")
    image.set_title("Assembly section", loc="left", weight="bold")
    image.set_ylabel("Local y (mm)")
    image.axhline(probe_y_mm, color="#1c2e3d", ls="--", lw=1)
    handles = [
        Patch(color=colors[path], label=f"{path}  ·  {part.substance.key}")
        for path, part in parts.items()
        if part.substance is not None
    ]
    handles.extend([Patch(color=vacuum, label="Vacuum"), Patch(color=overlap, label="Overlap")])
    image.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)

    bar.set_facecolor(vacuum)
    for span in spans:
        if span.paths and span.entry_mm < width:
            color = overlap if len(span.paths) > 1 else colors[span.paths[0]]
            bar.axvspan(
                span.entry_mm - width / 2,
                min(width, span.exit_mm) - width / 2,
                color=color,
                linewidth=0,
            )
    bar.set(xlim=(-width / 2, width / 2), yticks=[], xlabel="Local x (mm)", ylabel="Probe")
    return fig
