"""Edit with pixi run --locked marimo edit checks/cleo/figure_2.py."""

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from io import BytesIO
    from math import hypot
    from pathlib import Path
    from statistics import median

    import marimo as mo
    import matplotlib.pyplot as plt

    return BytesIO, Path, hypot, json, median, mo, plt


@app.cell
def _(Path, hypot, json, mo):
    notebook_dir = mo.notebook_dir() or Path(__file__).resolve().parent
    reductions_dir = notebook_dir.parent / "mev_full_track"
    pilot = json.loads((notebook_dir / "timing-pilot.json").read_text(encoding="utf-8"))
    observables = {
        "RMS exit angle": "theta_rms_rad",
        "Mean exit angle": "theta_mean_rad",
        "Not-transmitted fraction": "not_transmitted",
        "Continuous deposit": "deposit_eV",
        "Transmitted energy loss": "transmitted_loss_eV",
        "Photon energy ≥10 keV": "photon_energy_ge_10keV_eV",
        "Photon energy ≥100 keV": "photon_energy_ge_100keV_eV",
        "Photon count ≥100 keV": "photon_count_ge_100keV",
    }
    energies = [3, 10, 30, 50, 100]
    comparisons = []
    for _material in ("Si", "W"):
        for _energy in energies:
            _case = f"{_material.lower()}_{_energy}mev"
            _reference = json.loads(
                (reductions_dir / "reference" / f"{_case}.json").read_text(encoding="utf-8")
            )
            for _suffix in ("", "_point") if _case in ("w_50mev", "w_100mev") else ("",):
                _result = json.loads(
                    (reductions_dir / "results" / f"{_case}{_suffix}.json").read_text(
                        encoding="utf-8"
                    )
                )
                for _label, _key in observables.items():
                    _a, _sa = _result[_key]
                    _b, _sb = _reference[_key]
                    _tolerance = max(0.05 * abs(_b), 3 * hypot(_sa, _sb))
                    comparisons.append(
                        {
                            "Material": _material,
                            "Energy (MeV)": _energy,
                            "Model": "Point nucleus" if _suffix else "Production",
                            "Observable": _label,
                            "PyRITE": _a,
                            "Geant4": _b,
                            "Ratio": _a / _b if _b else None,
                            "Ratio SE": hypot(_sa, (_a / _b) * _sb) / abs(_b) if _b else None,
                            "Pass": abs(_a - _b) <= _tolerance,
                        }
                    )
    return comparisons, energies, observables, pilot


@app.cell
def _(comparisons, mo, observables, pilot):
    scene_labels = {
        "Si · 0.3 MeV · 100 µm": "si-300keV-100um",
        "Si · 1 MeV · 1 mm": "si-1MeV-1mm",
        "Si · 3 MeV · 1 mm": "si-3MeV-1mm",
        "W · 0.3 MeV · 10 µm": "w-300keV-10um",
        "W · 1 MeV · 100 µm": "w-1MeV-100um",
        "W · 3 MeV · 100 µm": "w-3MeV-100um",
    }
    observable = mo.ui.dropdown(list(observables), value="RMS exit angle", label="Observable")
    materials = mo.ui.multiselect(["Si", "W"], value=["Si", "W"], label="Materials")
    point_control = mo.ui.checkbox(value=True, label="Show point-nucleus control")
    scenes = mo.ui.multiselect(scene_labels, value=list(scene_labels), label="Timing scenes")
    timing_mode = mo.ui.dropdown(
        ["Wall time (s)", "Throughput (primaries/s)"],
        value="Wall time (s)",
        label="Timing metric",
    )
    _production = [row for row in comparisons if row["Model"] == "Production"]
    _passed = sum(row["Pass"] for row in _production)
    _jobs = pilot["jobs"]
    mo.vstack(
        [
            mo.md(f"""
        # CLEO Figure 2

        **Geant4 11.4.2 TestEm5 (empenelope)** · {_passed}/{len(_production)} production
        checks pass. The tolerance is the larger of 5% of the Geant4 value or three
        combined standard errors. Panel (a) shows one propagated standard error and the ±5% band.

        **PyRITE FP64 single-scattering pilot** · jobs {_jobs["cpu"]}/{_jobs["gpu"]}, source
        {pilot["source_revision"][:9]}. Panel (b) uses the median and range of two
        matched seeds after warm-up, 20,000 primaries per run. Timing covers PyRITE
        transport and scoring. CPU and GPU runs used separate hosts with the same CPU model.
        """),
            mo.hstack([observable, materials, point_control], wrap=True),
            mo.hstack([scenes, timing_mode], wrap=True),
        ]
    )
    return materials, observable, point_control, scene_labels, scenes, timing_mode


@app.cell
def _(comparisons, materials, observable, point_control):
    accuracy_rows = [
        row
        for row in comparisons
        if row["Observable"] == observable.value
        and row["Material"] in materials.value
        and (point_control.value or row["Model"] == "Production")
    ]
    return (accuracy_rows,)


@app.cell
def _(median, pilot, scene_labels, scenes, timing_mode):
    use_wall_time = timing_mode.value == "Wall time (s)"
    timing_rows = []
    for _label, _scene in scene_labels.items():
        if _scene not in scenes.value:
            continue
        _replicates = [row for row in pilot["timing"] if row["scene"] == _scene]
        for _backend in ("CPU", "GPU"):
            _field = f"{_backend.lower()}_warm_request_s"
            _values = [
                row[_field] if use_wall_time else row["histories"] / row[_field]
                for row in _replicates
            ]
            if _values:
                timing_rows.append(
                    {
                        "Scene": _label,
                        "Backend": _backend,
                        "Median": median(_values),
                        "Min": min(_values),
                        "Max": max(_values),
                        "Metric": timing_mode.value,
                    }
                )
    return timing_rows, use_wall_time


@app.cell
def _(accuracy_rows, energies, observable, plt, timing_rows, use_wall_time):
    _blue, _orange, _green = "#20558b", "#a74413", "#286759"
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 9,
            "legend.frameon": False,
            "legend.fontsize": 7.5,
            "pdf.fonttype": 42,
        }
    ):
        figure, (_left, _right) = plt.subplots(1, 2, figsize=(6.65, 2.75))
        figure.subplots_adjust(left=0.09, right=0.975, bottom=0.30, top=0.91, wspace=0.59)

        _left.set(title=f"(a) {observable.value}", xscale="log", xlim=(2.6, 125))
        _left.set_xticks(energies, labels=energies)
        _left.minorticks_off()
        _left.set_xlabel("Incident electron energy (MeV)")
        _left.set_ylabel("PyRITE / Geant4")
        _left.axhspan(0.95, 1.05, color="#ecf0f3")
        _left.axhline(1, color="#637181", linewidth=0.8, linestyle="--")
        for _target, _model, _label, _marker, _color, _jitter in (
            ("Si", "Production", "Si", "o", _blue, 0.96),
            ("W", "Production", "W", "s", _orange, 1.0),
            ("W", "Point nucleus", "W, point nucleus", "^", _green, 1.06),
        ):
            _series = [
                row
                for row in accuracy_rows
                if row["Material"] == _target
                and row["Model"] == _model
                and row["Ratio"] is not None
            ]
            if _series:
                _left.errorbar(
                    [row["Energy (MeV)"] * _jitter for row in _series],
                    [row["Ratio"] for row in _series],
                    yerr=[row["Ratio SE"] for row in _series],
                    fmt=_marker,
                    color=_color,
                    markersize=4.5,
                    capsize=2,
                    label=_label,
                    markerfacecolor="white" if _model == "Point nucleus" else _color,
                )
        if _left.get_legend_handles_labels()[0]:
            _left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncols=3)

        _right.set_title("(b) PyRITE CPU/GPU timing")
        _right.set_axisbelow(True)
        _right.grid(axis="x", color="#e0e5eb", linewidth=0.65)
        _right.set_xlabel(
            "Warm wall time for 20,000 primaries (s)"
            if use_wall_time
            else "Warm throughput (primaries/s)"
        )
        _scene_names = list(dict.fromkeys(row["Scene"] for row in timing_rows))
        _right.set_yticks(range(len(_scene_names)), labels=_scene_names)
        _right.tick_params(axis="y", length=0)
        _right.set_ylim((len(_scene_names) - 0.5, -0.5) if _scene_names else (0, 1))
        for _backend, _offset, _color, _label in (
            ("CPU", -0.19, _orange, "Ryzen CPU (8 threads)"),
            ("GPU", 0.19, _blue, "RTX 5080"),
        ):
            _series = [row for row in timing_rows if row["Backend"] == _backend]
            if _series:
                _right.barh(
                    [_scene_names.index(row["Scene"]) + _offset for row in _series],
                    [row["Median"] for row in _series],
                    height=0.34,
                    color=_color,
                    label=_label,
                    capsize=2,
                    xerr=[
                        [row["Median"] - row["Min"] for row in _series],
                        [row["Max"] - row["Median"] for row in _series],
                    ],
                )
        _right.set_xlim(left=0)
        if _scene_names:
            _right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncols=2)
        else:
            _right.text(0.5, 0.5, "Select timing scenes", transform=_right.transAxes, ha="center")

    plt.close(figure)
    figure
    return (figure,)


@app.cell
def _(BytesIO, accuracy_rows, figure, mo, timing_rows):
    def figure_bytes(file_format):
        buffer = BytesIO()
        figure.savefig(buffer, format=file_format, dpi=350)
        return buffer.getvalue()

    mo.vstack(
        [
            mo.hstack(
                [
                    mo.download(lambda: figure_bytes("pdf"), "figure-2.pdf", label="Download PDF"),
                    mo.download(lambda: figure_bytes("png"), "figure-2.png", label="Download PNG"),
                ],
                justify="start",
            ),
            mo.accordion(
                {
                    "Accuracy values": mo.ui.table(accuracy_rows, selection=None),
                    "Timing values": mo.ui.table(timing_rows, selection=None),
                }
            ),
        ]
    )
    return (figure_bytes,)


if __name__ == "__main__":
    app.run()
