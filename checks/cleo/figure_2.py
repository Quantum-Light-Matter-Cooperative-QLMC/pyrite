"""Edit with pixi run --locked marimo edit checks/cleo/figure_2.py."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from io import BytesIO
    from pathlib import Path
    from statistics import median

    import marimo as mo
    import matplotlib.pyplot as plt

    return BytesIO, Path, json, median, mo, plt


@app.cell
def _(Path, json, median, mo):
    evidence = (mo.notebook_dir() or Path(__file__).resolve().parent) / "precision-timing"
    cone_timing = json.loads((evidence / "cone-timing.json").read_text(encoding="utf-8"))
    pruned_run = json.loads(
        (evidence / "ae8ad855" / "pruned-16905" / "precision-score.json").read_text(
            encoding="utf-8"
        )
    )
    rows = []
    for _scene in cone_timing["scenes"]:
        _thickness = _scene["thickness_um"]
        _energy = _scene["energy_keV"]
        _thickness_label = (
            f"{_thickness / 1000:g} mm" if _thickness >= 1000 else f"{_thickness:g} µm"
        )
        _energy_label = f"{_energy / 1000:g} MeV" if _energy >= 1000 else f"{_energy:g} keV"
        _label = f"{_scene['material']}, {_thickness_label},\n{_energy_label}"
        for _engine, _arm in _scene["arms"].items():
            _uses_pruning = _engine == "PyRITE" and _scene["id"] == pruned_run["scene"]
            _times = _arm.get("T_s", [])
            _rse = _arm.get("worst_rse")
            _histories = _arm["histories"]
            _status = _arm["status"]
            if _largest := _arm.get("largest_measured"):
                _times = [run["warm_seconds"] for run in _largest["runs"]]
                _rse = max(run["rse"] for run in _largest["runs"])
                _histories = _largest["histories"]
                _status = "2% RSE not reached"
            if _uses_pruning:
                _runs = pruned_run["stages"][-1]["repeats"]
                _status = pruned_run["status"]
                _times = [run["wall_s"] for run in _runs] if _status == "met" else []
                _rse = max(run["rse"] for run in _runs)
                _histories = pruned_run["stages"][-1]["histories"]
            rows.append(
                {
                    "Case": _label,
                    "Engine": _engine,
                    "Photon tally": "Escaping yield" if _uses_pruning else "Source cone",
                    "Status": _status,
                    "Primaries": _histories,
                    "Worst RSE (%)": 100 * _rse if _rse is not None else None,
                    "Median time (s)": median(_times) if _times else None,
                    "Times (s)": _times,
                }
            )
    return (rows,)


@app.cell(hide_code=True)
def hopg_load():
    from pyrite.apps.analysis_ui.views.spectra import SPECTRA_SPECS, spectra_selection
    from pyrite.apps.analyze import apply_characteristic, apply_emission, load_analysis_checkpoint
    from pyrite.campaign.config import default_settings
    from pyrite.plots.plotly.spectra import prepare_compare_spectra
    from pyrite.results import filter_results
    from pyrite.runs.run import cases_from_results, default_checkpoint_dir

    # Same slice as the Spectral Analysis app: incoherent emission, line + brem + TR/CTR
    # summed, polar tilt varying, narrowband domain.
    spectrum_stem = "hopg@cleo_fiber-44ba1cf2d4fb"
    _raw = load_analysis_checkpoint(spectrum_stem, default_checkpoint_dir())
    _results = filter_results(_raw, cases_from_results(_raw))
    _results = apply_characteristic(apply_emission(_results, "incoherent"), include=True)
    _spec = SPECTRA_SPECS["tilt_deg"]
    # Tilts shown in the app (the 50 deg case is left out).
    hopg_tilts_deg = [52.5 + 2.5 * _step for _step in range(14)]
    _selected = spectra_selection(
        _results,
        {"energy": 300.0, "tilt": 50.0, "azimuth": 180.0, "thickness": 5000.0},
        _spec,
        hopg_tilts_deg,
    )
    hopg_spectra = prepare_compare_spectra(
        _selected,
        default_settings(),
        hue=_spec.varying_key,
        include_brem=True,
        include_cxr=True,
        include_characteristic=False,
        include_channeling=False,
        include_transition=True,
        sum_components=True,
        band="narrow",
    )

    return hopg_spectra, hopg_tilts_deg


@app.cell
def _(plt, rows):
    from matplotlib.patches import Patch

    _seconds = [value for row in rows for value in row["Times (s)"]]
    _cpu_rows = (row for row in rows if row["Engine"] == "Geant4 SS")
    _cases = [
        row["Case"]
        for row in sorted(_cpu_rows, key=lambda row: row["Median time (s)"], reverse=True)
    ]
    _purple, _teal, _hatch_edge = "#7956a0", "#167568", "#30243a"

    def draw_timing(target):
        with plt.rc_context(
            {
                "font.size": 9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
            }
        ):
            _axis = target.subplots()
            target.subplots_adjust(left=0.32, right=0.975, bottom=0.17, top=0.90)

            for _engine, _color, _offset in (
                ("Geant4 SS", _purple, -0.19),
                ("PyRITE", _teal, 0.19),
            ):
                for _row in (row for row in rows if row["Engine"] == _engine):
                    _position = _cases.index(_row["Case"]) + _offset
                    _value, _times = _row["Median time (s)"], _row["Times (s)"]
                    _hatched = _row["Status"] != "met"
                    _axis.barh(
                        _position,
                        _value,
                        height=0.34,
                        color=_color,
                        edgecolor=_hatch_edge if _hatched else _color,
                        hatch="xx" if _hatched else None,
                        xerr=[[_value - min(_times)], [max(_times) - _value]],
                        capsize=2.5,
                    )
                    if _value < 1:
                        _label = f"{_value:.2f}"
                    else:
                        _label = f"{_value:,.0f}" if _value >= 100 else f"{_value:.3g}"
                    _axis.annotate(
                        _label,
                        (max(_times), _position),
                        xytext=(4, 0),
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=8,
                    )

            _axis.set(
                xlabel="Time to 2% RSE (s)",
                xlim=(0, 1.19 * max(_seconds)),
                ylim=(-0.55, len(_cases) - 0.45),
                yticks=list(range(len(_cases))),
                yticklabels=[case.replace(",\n", "\n") for case in _cases],
            )
            _axis.title.set_fontsize(12.5)
            _axis.xaxis.label.set_fontsize(11)
            _axis.set_axisbelow(True)
            _axis.grid(axis="x", color="#e0e5eb", linewidth=0.65)
            _axis.tick_params(axis="y", length=0, pad=6)
            _axis.legend(
                handles=[
                    Patch(facecolor=_purple, label="Geant4SS, 32-threads"),
                    Patch(facecolor=_teal, label="PyRITE, RTX 5080"),
                    Patch(
                        facecolor=_purple,
                        edgecolor=_hatch_edge,
                        hatch="xx",
                        label="2% RSE not reached",
                    ),
                ],
                loc="upper right",
                frameon=True,
                facecolor="white",
                edgecolor="#c8ced6",
                framealpha=1,
                fancybox=False,
            )

    figure = plt.figure(figsize=(5, 4.45))
    draw_timing(figure)
    plt.close(figure)

    return (draw_timing,)


@app.cell(hide_code=True)
def hopg_plot(hopg_spectra, hopg_tilts_deg, plt):
    import numpy as np
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

    from pyrite.plots._decimation import trace_indices

    _frame = hopg_spectra.frame
    # View from the app: linear x 500-4000 eV, log y 1-1000.
    _lo, _hi = 500.0, 4000.0
    # Viridis without its palest yellow, so every curve reads on white.
    _tilt_map = LinearSegmentedColormap.from_list(
        "tilt", plt.get_cmap("viridis")(np.linspace(0.0, 0.75, 256))
    )
    _edges = np.arange(51.25, 87.5, 2.5)
    _norm = BoundaryNorm(_edges, _tilt_map.N)

    def draw_spectra(target):
        with plt.rc_context(
            {
                "font.size": 9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "pdf.fonttype": 42,
            }
        ):
            _axis = target.subplots()
            target.subplots_adjust(left=0.15, right=0.83, bottom=0.17, top=0.90)
            for _tilt in hopg_tilts_deg:
                _part = _frame[_frame["tilt_deg"] == _tilt].sort_values("energy_eV")
                _energy = _part["energy_eV"].to_numpy(dtype=float)
                _intensity = _part["intensity"].to_numpy(dtype=float)
                _keep = trace_indices(
                    _energy, _intensity, _part["_line_grid"].to_numpy(), 6000, x_window=(_lo, _hi)
                )
                _axis.plot(
                    _energy[_keep],
                    _intensity[_keep],
                    color=_tilt_map(_norm(_tilt)),
                    linewidth=1.12,
                )
            _axis.set(
                xlabel="Photon energy (eV)",
                ylabel=r"Intensity (ph s$^{-1}$ eV$^{-1}$ µA$^{-1}$)",
                xlim=(_lo, _hi),
                yscale="log",
                ylim=(1, 1000),
            )
            _axis.xaxis.label.set_fontsize(11)
            _axis.yaxis.label.set_fontsize(11)
            _axis.set_axisbelow(True)
            _axis.grid(axis="both", color="#e0e5eb", linewidth=0.65)
            _axis.text(
                0.98,
                0.97,
                "HOPG, 500 nm, 300 keV",
                transform=_axis.transAxes,
                ha="right",
                va="top",
                fontsize=8,
            )
            _bar = target.colorbar(
                ScalarMappable(norm=_norm, cmap=_tilt_map),
                cax=target.add_axes([0.86, 0.17, 0.025, 0.73]),
                ticks=hopg_tilts_deg[::2],
            )
            _bar.set_label(r"$\theta_{\mathrm{tilt}}$ (°)", fontsize=11)
            _bar.outline.set_visible(False)
            _bar.ax.tick_params(length=0)

    spectrum_figure = plt.figure(figsize=(5, 4.45))
    draw_spectra(spectrum_figure)
    plt.close(spectrum_figure)

    return (draw_spectra,)


@app.cell(hide_code=True)
def combined_plot(draw_spectra, draw_timing, plt):
    # Two-panel version: (a) timing, (b) HOPG spectra, same panel geometry as the singles.
    # Optica style: each label sits centred under its plot, just below the x-axis titles.
    combined_figure = plt.figure(figsize=(10, 4.45))
    _panels = combined_figure.subfigures(1, 2, wspace=0)
    for _panel, _draw in zip(_panels, (draw_timing, draw_spectra), strict=True):
        _draw(_panel)
    combined_figure.draw_without_rendering()  # settle label positions before measuring
    _to_figure = combined_figure.transFigure.inverted()
    _xlabel_bottom = min(_panel.axes[0].xaxis.label.get_window_extent().y0 for _panel in _panels)
    _label_top = _to_figure.transform((0, _xlabel_bottom - 5))[1]
    for _panel, _tag in zip(_panels, ("(a)", "(b)"), strict=True):
        _box = _panel.axes[0].get_window_extent()
        combined_figure.text(
            _to_figure.transform(((_box.x0 + _box.x1) / 2, 0))[0],
            _label_top,
            _tag,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
        )
    plt.close(combined_figure)

    return (combined_figure,)


@app.cell
def _(BytesIO, combined_figure, mo):
    def figure_bytes(file_format):
        buffer = BytesIO()
        combined_figure.savefig(buffer, format=file_format, dpi=350)
        return buffer.getvalue()

    mo.vstack(
        [
            mo.md("""
            # CLEO Figure 2

            (a) Bars show median warm transport plus scoring time. Whiskers span the three
            repeats. Hatched bars show the median at the largest measured Geant4 primary count
            for each case. (b) PyRITE HOPG spectra (incoherent line + bremsstrahlung + TR/CTR)
            across polar tilts.
            """),
            combined_figure,
            mo.hstack(
                [
                    mo.download(lambda: figure_bytes("pdf"), "figure-2.pdf", label="Download PDF"),
                    mo.download(lambda: figure_bytes("png"), "figure-2.png", label="Download PNG"),
                ],
                justify="start",
            ),
        ]
    )

    return


if __name__ == "__main__":
    app.run()
