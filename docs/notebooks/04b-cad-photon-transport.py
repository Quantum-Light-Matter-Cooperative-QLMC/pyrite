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
    from dataclasses import replace
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from pyrite.campaign.cad import (
        binding_template,
        freeze_inspection,
        inspect_step,
        inspect_stl_part,
        inspection_report,
        step_filter_assembly,
        trace_inspection,
    )
    from pyrite.geometry import Assembly, prepare_photon_geometry
    from pyrite.materials import load_material_catalog
    from pyrite.montecarlo.transport.photon_histories import track_photon_histories

    return (
        Assembly,
        Path,
        Poly3DCollection,
        TemporaryDirectory,
        binding_template,
        freeze_inspection,
        inspect_step,
        inspect_stl_part,
        inspection_report,
        load_material_catalog,
        mo,
        np,
        plt,
        prepare_photon_geometry,
        replace,
        step_filter_assembly,
        trace_inspection,
        track_photon_histories,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Track photons through STL and STEP parts

    How often does a 30 keV photon cross an aluminum part without interacting?
    Move a narrow beam across a tapered insert. Predict the metal thickness
    from the drawing, measure it on the imported surface, then simulate
    individual histories with PyRITE's experimental CPU photon API.

    The default run creates its own STL. For a second experiment, switch
    to two STEP boxes below. Both use lab coordinates in mm.

    ## Make a small STL you can check by hand

    The four vertices form a tetrahedron. Its base sits at z = 1 mm.
    Each edge from the first vertex measures 6 mm, so the volume is
    6³ / 6 = 36 mm³. The sloping face satisfies x + y + z = 7 mm.

    STL stores triangles without a reliable length unit. Use 1 mm per
    coordinate unit here, or 25.4 for a drawing in inches. The vertex
    order gives each face its outward orientation. A single closed shell
    needs consistent winding and matching edges. Repair gaps in CAD first.
    """)
    return


@app.cell
def _(Path, TemporaryDirectory, inspect_stl_part):
    _vertices = ["0 0 1", "6 0 1", "0 6 1", "0 0 7"]
    _lines = ["solid insert"]
    for _face in [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]:
        _lines.extend(["facet normal 0 0 0", "outer loop"])
        _lines.extend(f"vertex {_vertices[i]}" for i in _face)
        _lines.extend(["endloop", "endfacet"])
    _lines.append("endsolid insert")
    with TemporaryDirectory() as _folder:
        _path = Path(_folder) / "insert.stl"
        _path.write_text("\n".join(_lines), encoding="ascii")
        stl = inspect_stl_part(_path, mm_per_unit=1.0)
    return (stl,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Choose the import and check its dimensions

    To try your own STL, replace the preceding cell with
    `stl = inspect_stl_part("insert.stl", mm_per_unit=1.0)` and adjust
    the drawing checks and beam positions to match your part.

    **STEP experiment.** From the repository root, build
    [step_xde](https://pyrite.readthedocs.io/en/latest/reference/python-api/geometry.html#review-step-occurrences-and-freeze-an-inspection)
    and change `use_step` to `True`. The converter accepts trusted,
    self-contained .step or .stp files with one length unit and one solid
    per leaf. The chord and angle guide tessellation for inspection.
    Check dimensions independently, especially near small features.

    Look for two 24 mm³ boxes. They share the label "duplicate" and one
    definition. The rotated copy starts at x = 7 mm. Use occurrence paths
    to tell the copies apart. Check the lab bounds before assigning materials.
    """)
    return


@app.cell
def _(inspect_step, inspection_report, stl):
    use_step = False
    if use_step:
        imported = inspect_step(
            "tests/data/two_instances.step",
            converter="./step_xde",
            chord_mm=0.01,
            angle_rad=0.1,
            timeout_s=60,
        )
    else:
        imported = stl
    report = inspection_report(imported)
    for _key, _part in report["occurrences"].items():
        print(_key, _part["label"], _part["triangles"], "triangles")
        print("  lab bounds (mm)", _part["bounds_mm"], "volume (mm³)", _part["volume_mm3"])
    return imported, report, use_step


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Give each physical part a name and a material

    Assign aluminum from the medium catalog to each occurrence. The STL
    goes directly to photon transport. STEP needs a separate filter review
    so PyRITE can recover analytic boxes from the converter's evidence.
    Curved STEP solids and drilled blocks cannot take this shortcut.

    Freeze the assignments with their source geometry. Save this snapshot
    as JSON if you need to repeat the review later. After changing a file,
    placement or conversion tolerance, inspect again and bind a fresh template.
    """)
    return


@app.cell
def _(binding_template, freeze_inspection, imported, load_material_catalog, np, report, use_step):
    catalog = load_material_catalog()
    _names = {"/1/1": "/front", "/1/2": "/side"} if use_step else {"/1": "/insert"}
    _review = binding_template(imported)
    for _key, _name in _names.items():
        np.testing.assert_allclose(
            report["occurrences"][_key]["volume_mm3"], 24 if use_step else 36
        )
        _review["assignments"][_key] = dict(
            path=_name,
            role="filter" if use_step else "transport",
            substance=dict(kind="medium", key="aluminum"),
        )
    snapshot = freeze_inspection(imported, _review, catalog=catalog)
    return catalog, snapshot


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Predict the path before starting transport

    Launch along +x from x = −1 mm at z = 3 mm. In the STL the sloping
    face exits at x = 4 − y, so the first two chords measure 3.2 and
    1.6 mm. In STEP the low ray crosses 2 mm of the first box and 3 mm
    of the second. The middle ray misses the rotated box. The high ray
    travels entirely in vacuum in both experiments.

    Count only occupied spans. Aim away from mesh edges and vertices
    because ambiguous contacts can prevent a unique crossing.

    To see the rays in 3D, transform each definition's triangles into
    lab mm. The first three columns of each pose rotate local coordinates
    and the last column translates them. Orange segments mark metal
    along each dashed ray. The lines are drawn over the transparent faces.
    """)
    return


@app.cell
def _(catalog, np, snapshot, trace_inspection, use_step):
    y_mm = np.array([0.8, 2.4, 4.8])
    origins_mm = [(-1, y, 3) for y in y_mm]
    forward = (1, 0, 0)
    chords_mm = []
    segments = []
    for _origin in origins_mm:
        _spans = trace_inspection(snapshot, _origin, forward, catalog=catalog)
        _metal = [s for s in _spans if s.paths]
        segments.extend((_origin, s.entry_mm, s.exit_mm) for s in _metal)
        chords_mm.append(sum(s.length_mm for s in _metal))
        print(f"y = {_origin[1]} mm", [(s.paths[0], round(s.length_mm, 3)) for s in _metal])
    np.testing.assert_allclose(chords_mm, [5, 2, 0] if use_step else [3.2, 1.6, 0])
    return chords_mm, forward, origins_mm, segments, y_mm


@app.cell
def _(Poly3DCollection, imported, np, origins_mm, plt, report, segments):
    _fig = plt.figure(figsize=(9, 5), layout="constrained")
    _ax = _fig.add_subplot(projection="3d")
    _points = []
    for _key, _part in report["occurrences"].items():
        _local = np.asarray(imported["definitions"][_part["definition"]])
        _pose = np.asarray(imported["nodes"][_key]["lab_mm"])
        _lab = _local @ _pose[:, :3].T + _pose[:, 3]
        _points.extend(_lab.reshape(-1, 3))
        _ax.add_collection3d(
            Poly3DCollection(
                _lab, facecolors="#469abb", edgecolors="#225070", linewidths=0.8, alpha=0.23
            )
        )
    _end = max(p[0] for p in _points) + 1
    for _x, _y, _z in origins_mm:
        _ax.plot([_x, _end], [_y] * 2, [_z] * 2, "--", color="#24303c", lw=1, zorder=5)
    for (_x, _y, _z), _entry, _exit in segments:
        _ax.plot([_x + _entry, _x + _exit], [_y] * 2, [_z] * 2, color="#df610d", lw=4, zorder=6)
    _ax.set(xlabel="x (mm)", ylabel="y (mm)", zlabel="z (mm)")
    _ax.set_box_aspect((_end + 1, 6, 6))
    _ax.set(xlim=(-1, _end), ylim=(0, 6), zlim=(1, 7))
    _ax.view_init(elev=36, azim=-68)
    _fig  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Prepare the solids for photon flights

    A successful inspection establishes the shape along our three rays.
    The solver still checks its own requirements. For STL it needs a
    closed, embedded shell. For STEP, keep the recognized boxes and
    their poses, give the two top-level placements transport roles and
    check their chords again. STEP display triangles alone are insufficient.
    Keep the volumes' bounding boxes disjoint.
    """)
    return


@app.cell
def _(
    Assembly,
    catalog,
    chords_mm,
    forward,
    np,
    origins_mm,
    prepare_photon_geometry,
    replace,
    snapshot,
    step_filter_assembly,
    use_step,
):
    if use_step:
        _filters = step_filter_assembly(snapshot, catalog=catalog)
        _boxes = Assembly(tuple(replace(p, role="transport") for p in _filters.placements))
        for _origin, _length in zip(origins_mm, chords_mm, strict=True):
            _visits = _boxes.trace(_origin, forward)
            np.testing.assert_allclose(sum(s.length_mm for s in _visits if s.paths), _length)
        geometry = prepare_photon_geometry(_boxes, catalog=catalog)
    else:
        geometry = prepare_photon_geometry(stl=snapshot, catalog=catalog)
    print("Prepared paths", geometry.paths)
    return (geometry,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Fire 128 photons at each position

    Convert mm to ångströms and keV to eV at the tracking boundary.
    Use one unit-weight primary per history, seed 341 and 1 keV photon
    and electron cutoffs. The CPU queue follows scattered and daughter
    photons. A history can produce several interaction rows, so count
    unique history IDs to find how many primaries interacted at least once.
    """)
    return


@app.cell
def _(forward, geometry, np, origins_mm, track_photon_histories):
    samples = 128
    _positions = np.repeat(origins_mm, samples, axis=0)
    _ids = np.arange(len(_positions))
    _result = track_photon_histories(
        position_ang=_positions * 1e7,
        direction=np.tile(forward, (len(_ids), 1)),
        energy_eV=np.full(len(_ids), 30_000.0),
        weight=np.ones(len(_ids)),
        history_id=_ids,
        event_id=np.zeros_like(_ids),
        layers=geometry,
        seed=341,
        photon_cutoff_eV=1000,
        electron_cutoff_eV=1000,
        backend="cpu",
    )
    untouched = ~np.isin(_ids, _result.interactions["history_id"])
    clear = untouched.reshape(-1, samples).sum(axis=1)
    assert clear[-1] == samples
    print("Histories without interactions", clear, "out of", samples, "per beam")
    return clear, samples


@app.cell
def _(chords_mm, clear, mo, np, plt, samples, y_mm):
    _fig, _axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained", sharey=True)
    _rows = np.arange(len(y_mm))
    for _ax, _values, _label, _color in zip(
        _axes,
        [chords_mm, clear / samples],
        ["Aluminum path (mm)", "Fraction without interaction"],
        ["#2679ab", "#c86419"],
        strict=True,
    ):
        _bars = _ax.barh(_rows, _values, height=0.56, color=_color)
        _ax.bar_label(_bars, fmt="%.2f", padding=4)
        _ax.set_xlabel(_label)
    _axes[0].set(
        yticks=_rows, yticklabels=y_mm, ylabel="Beam y (mm)", xlim=(0, max(chords_mm) * 1.25)
    )
    _axes[1].set(xlim=(0, 1.18), xticks=np.linspace(0, 1, 6))
    beam_rows = _rows
    passage_view = mo.ui.matplotlib(_axes[1])
    passage_view  # noqa: B018
    return beam_rows, passage_view


@app.cell(hide_code=True)
def _(beam_rows, clear, mo, np, passage_view, samples, y_mm):
    _fraction = clear / samples
    _picked = passage_view.value.get_mask(_fraction, beam_rows)
    if _picked.any():
        # Binomial standard error of an uncollided fraction from `samples` histories.
        _error = np.sqrt(_fraction * (1 - _fraction) / samples)
        _rows = [
            f"| {y_mm[_i]:g} | {clear[_i]} / {samples} | {_fraction[_i]:.3f} ± {_error[_i]:.3f} |"
            for _i in np.flatnonzero(_picked)
        ]
        _summary = mo.md(
            "\n".join(["| Beam y (mm) | Untouched | Fraction ± 1σ |", "|---:|---:|---:|", *_rows])
        )
    else:
        _summary = mo.md("*Drag a box over the right-hand bars to compare their sampling error.*")
    _summary  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Read the two panels together

    The longest chord gives photons the most opportunity to interact.
    At y = 4.8 mm every primary should pass untouched. If that control
    fails, check the scale, pose and beam direction before raising the sample size.

    This fraction measures uncollided passage. A detector might also
    accept scattered photons, and its counts depend on exposure and
    efficiency. Try doubling the photon energy while keeping the same
    origins. Which bars change? Select bars in the right panel to read
    each fraction's binomial standard error, then increase the sample
    count to see how much of the difference persists. A fraction of
    exactly 0 or 1 has zero binomial error but is still a finite sample.
    """)
    return


if __name__ == "__main__":
    app.run()
