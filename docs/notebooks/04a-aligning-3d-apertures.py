# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "endf-parserpy==0.17.0",
#     "marimo>=0.26.1",
#     "pyrite-mc==0.41.0",
#     "matplotlib>=3.11",
#     "numpy>=2",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap

    from pyrite.detectors import PlanarPose
    from pyrite.geometry import CSG, Assembly, Box, Cylinder, Placement, SubstanceRef

    return (
        Assembly,
        Box,
        CSG,
        Cylinder,
        ListedColormap,
        Placement,
        PlanarPose,
        SubstanceRef,
        mo,
        np,
        plt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Align two apertures in 3D

    Can a straight ray pass through both holes if the rear plate shifts sideways?
    Build one drilled plate, place it twice and find a clear path along lab +z.
    The default ray starts at x = y = 0. Predict which plate it hits first.

    This deterministic CPU preview uses the experimental assembly API. All
    distances are in mm. There are no random histories, seeds or material
    tables to initialize. Use PyRITE 0.41.0 or later for the experimental
    assembly tools.

    ## Drill one plate

    Constructive solid geometry (CSG) combines solids. A difference removes
    the second solid from the first. The box takes full widths, while the
    cylinder takes a radius and full length along local z. Both start at
    the origin. Extend the cutter past both faces to make a through hole.
    """)
    return


@app.cell
def _(Box, CSG, Cylinder, SubstanceRef):
    radius_mm = 1.2
    plate = CSG(
        "difference",
        Box((8, 6, 1)),
        Cylinder(radius_mm=radius_mm, length_mm=2),
    )
    aluminum = SubstanceRef("medium", "aluminum")
    return aluminum, plate, radius_mm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Place the plates and aim the ray

    Keep the front plate at z = 0 and place the rear one at z = 4.
    Each pose moves the entire solid, hole included. The placement keys
    give the two copies distinct paths even though they share a shape.
    Move the sliders in Marimo to change the alignment or the probe.
    """)
    return


@app.cell
def _(mo):
    offset = mo.ui.slider(0, 3, step=0.5, value=1.5, label="Rear plate x (mm)", show_value=True)
    aim = mo.ui.slider(-1, 2, step=0.25, value=0, label="Ray x (mm)", show_value=True)
    mo.vstack([offset, aim])
    return aim, offset


@app.cell
def _(Assembly, Placement, PlanarPose, aluminum, offset, plate):
    def mount(key, x, z):
        return Placement(key, plate, PlanarPose((x, 0, z)), substance=aluminum, role="transport")

    fixture = Assembly((mount("front", 0, 0), mount("rear", offset.value, 4)))
    print(list(fixture.occurrences()))
    return (fixture,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Draw the drilled surfaces

    The ray calculation uses a circular cylinder. A plot made by stacking
    sampled sections into cubes would give it a staircase rim. Instead,
    connect points on the circle to the rectangular perimeter with triangles.
    Include all four corners so the plate keeps its full footprint.

    The **blue front plate** and **orange rear plate** share this display
    mesh. The dashed probe is drawn over both so you can follow it.
    Change the number of rim points and check which ray crossings move.
    """)
    return


@app.cell
def _(np, radius_mm):
    # Follow the perimeter counterclockwise, starting at the lower right.
    _corners = np.array([[4, -3], [4, 3], [-4, 3], [-4, -3]])
    _outer = np.linspace(_corners, np.roll(_corners, -1, axis=0), 32, endpoint=False)
    _outer = _outer.transpose(1, 0, 2).reshape(-1, 2)
    _inner = radius_mm * _outer / np.linalg.norm(_outer, axis=1, keepdims=True)
    # Walk around a radial cross-section: floor, outside, roof, bore.
    _rings = [(_inner, -0.5), (_outer, -0.5), (_outer, 0.5), (_inner, 0.5)]
    vertices = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for xy, z in _rings])
    _a = np.arange(len(vertices)).reshape(4, -1)
    _b = np.roll(_a, -1, axis=1)
    _c, _d = np.roll(_b, -1, axis=0), np.roll(_a, -1, axis=0)
    triangles = np.stack([_a, _c, _b, _a, _d, _c], axis=-1).reshape(-1, 3)
    return triangles, vertices


@app.cell
def _(aim, offset, plt, triangles, vertices):
    colors = ["#2679ab", "#ed9039"]
    _fig = plt.figure(figsize=(8, 6), layout="constrained")
    _ax = _fig.add_subplot(projection="3d")
    for _center, _color in zip([(0, 0, 0), (offset.value, 0, 4)], colors, strict=True):
        _ax.plot_trisurf(
            *(vertices + _center).T,
            triangles=triangles,
            color=_color,
            linewidth=0,
            antialiased=False,
        )
    _ax.plot([aim.value] * 2, [0, 0], [-1, 5], "k--", zorder=10)
    _ax.set(
        xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)", xlim=(-4, 7), ylim=(-3, 3), zlim=(-1, 5)
    )
    _ax.set_box_aspect((11, 6, 6))
    _ax.view_init(elev=32, azim=-65)
    _fig  # noqa: B018
    return (colors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Cut along the ray

    Rotate the section plane so its horizontal axis is lab x and its
    vertical axis is lab z. The plane normal points along −y because
    local y equals the normal crossed with local x. Center the view at
    z = 2 and subtract that offset when supplying local coordinates.
    Compare the dashed line with the two white openings. Drag a box over
    the section, or hold Shift and drag a lasso, to measure the area of
    each region inside the selection.
    """)
    return


@app.cell
def _(ListedColormap, PlanarPose, aim, colors, fixture, mo, np, plt):
    plane = PlanarPose((0, 0, 2), normal=(0, -1, 0), x_axis=(1, 0, 0))
    section_x_mm = np.arange(-3.99, 7, 0.02)
    _local_y_mm = np.arange(-2.99, 3, 0.02)
    labels = fixture.section(plane, x_mm=section_x_mm, y_mm=_local_y_mm)
    # Local y points along lab +z; the plane center sits at z = 2 mm.
    section_z_mm = _local_y_mm + 2
    _fig, _ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    _ax.imshow(
        labels,
        extent=(-4, 7, -1, 5),
        origin="lower",
        interpolation="nearest",
        cmap=ListedColormap(["crimson", "white", *colors]),
        vmin=-2,
        vmax=1,
    )
    _ax.axvline(aim.value, ls="--", color="black")
    _ax.set(xlabel="Lab x (mm)", ylabel="Lab z (mm)", title="Along the probe at y = 0 mm")
    section_view = mo.ui.matplotlib(_ax)
    section_view  # noqa: B018
    return labels, section_view, section_x_mm, section_z_mm


@app.cell(hide_code=True)
def _(labels, mo, np, section_view, section_x_mm, section_z_mm):
    _inside = section_view.value.get_mask(*np.meshgrid(section_x_mm, section_z_mm))
    if _inside.any():
        _names = {0: "Front plate", 1: "Rear plate", -1: "Vacuum", -2: "Overlap"}
        _pixel_mm2 = 0.02**2
        _rows = [
            f"| {_name} | {np.count_nonzero(labels[_inside] == _key) * _pixel_mm2:.2f} |"
            for _key, _name in _names.items()
        ]
        _summary = mo.md("\n".join(["| Region | Area (mm²) |", "|---|---:|", *_rows]))
    else:
        _summary = mo.md("*Select part of the section to measure its regions.*")
    _summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Measure the path through metal

    Use the continuous ray query to check the image. Start below both
    plates at z = −1. A span with no paths is vacuum. A complete miss
    returns an empty tuple. Distances to crossings are measured from the
    ray origin, so add the starting z to recover the lab coordinate.

    As an independent check, the ray lies inside both footprints throughout
    the slider range. At y = 0 it crosses 1 mm of metal for each plate
    whose hole center is more than one radius away in x.
    """)
    return


@app.cell
def _(aim, fixture, offset, radius_mm):
    origin = (aim.value, 0, -1)
    direction = (0, 0, 1)
    spans = fixture.trace(origin, direction)
    metal_mm = sum(s.length_mm for s in spans if s.paths)
    for hit in fixture.crossings(origin, direction):
        print(
            f"z = {origin[2] + hit.distance_mm:g} mm   {hit.before or 'vacuum'} → {hit.after or 'vacuum'}"
        )
    print(f"Total aluminum path = {metal_mm:g} mm")
    assert metal_mm == sum(abs(aim.value - x) > radius_mm for x in (0, offset.value))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Find a clear path

    Changing the mesh resolution leaves the crossings unchanged.
    At the defaults the ray clears the front hole and crosses the rear
    plate from z = 3.5 to 4.5 mm. **Move the ray to x = 0.75 mm**.
    It now sits 0.75 mm from each hole center, inside both 1.2 mm radii.
    The metal path drops to zero.

    Try a 2.5 mm offset. The centers are farther apart than the 2.4 mm
    diameter, so no parallel ray can pass through both holes. To test a
    ray through both centers you would need to change its direction and
    account for the plate thickness.

    A clear ray establishes a line of sight. Predicting transmission through
    aluminum requires material and energy information. The placement role
    alone does not establish that a transport backend accepts this assembly.
    """)
    return


if __name__ == "__main__":
    app.run()
