# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "endf-parserpy==0.17.0",
#     "marimo>=0.26.1",
#     "pyrite-mc==0.43.0",
#     "matplotlib>=3.11",
#     "numpy>=2",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import marimo as mo  # noqa: F401
    import matplotlib.pyplot as plt

    # Change to "cuda" before the first PyRITE import; restart an existing kernel.
    _ = os.environ.setdefault("PYRITE_MC_BACKEND", "cpu")

    import pyrite

    with mo.status.spinner(title="Preparing PyRITE reference tables, warming JIT caches"):
        _ = pyrite.fetch_tables()  # Fetch data tables
        _ = pyrite.execution.warm_cache()
    return mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Your first X-ray spectrum

    Simulate a **30 keV** electron beam striking **300 nm** of highly oriented
    pyrolytic graphite (HOPG). First, find the narrow lines above the
    bremsstrahlung background. Then zoom in and read the photon rate for
    a specific beam current and detector acceptance.

    ## Environment and reference tables

    You can read the saved figures here. To change the inputs, open the
    notebook in Molab or download it and run `marimo edit 01-first-spectrum.py`
    in a Python environment with `pyrite-mc[apps]` installed.
    In a PyRITE checkout, use `pixi run --locked marimo edit docs/notebooks/01-first-spectrum.py`.

    Start on CPU. The setup cell fetches missing reference tables and warms
    the compilation cache. Allow extra time and network access on the first
    run. For NVIDIA execution, install the `nvidia` extra, select a GPU and
    set `PYRITE_MC_BACKEND` to `cuda` before importing PyRITE. Restart the
    kernel after changing the backend.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Make some radiation

    Set the target tilt and observation angle to **60°**. We use a point
    beam and an ideal scalar detector. The beam delivers **1 pC** per bunch
    at **5 kHz**. These physical settings determine the current used later.

    The simulation samples **262,144** histories for the crystal lines and
    reuses **512** of them for bremsstrahlung. These are Monte Carlo sampling
    budgets. Changing them changes the noise in the plot, while the beam
    current stays fixed.

    The experimental `FiberAverage` model samples one crystallite roll per
    electron about the aligned graphite $c$-axis. The reciprocal-vector cutoff
    of $8\,\mathrm{\AA}^{-1}$ limits the reflections included. Check both the
    cutoff and the number of histories for convergence before using the result
    quantitatively.
    """)
    return


@app.cell
def _(mo):
    from pyrite import simulate
    from pyrite.beams import Beam, PointBunch, PointSpot
    from pyrite.config import (
        CxrReflections,
        FiberAverage,
        FixedSampling,
        Numerics,
        RadiationNumerics,
    )
    from pyrite.detectors import Detector
    from pyrite.geometry import Slab
    from pyrite.units import ureg

    # First, we define our electron beam: 30 keV pencil beam, 5 kHz at 1 pC (so 5 nA)
    beam = Beam(
        kinetic_energy=30 * ureg.keV,
        transverse=PointSpot(),  # point-like bunch (nonrealistic, of course),
        longitudinal=PointBunch(),
        repetition_rate=5.0 * ureg.kHz,
        bunch_charge=1.0 * ureg.pC,
    )

    # Next, our crystalline target: a 300 nm thick slab of Highly Oriented Pyrolytic Graphite
    target = Slab(
        "hopg",
        thickness=300 * ureg.nm,
        tilt=60 * ureg.degree,
        tilt_azimuth=180 * ureg.degree,
        width=5 * ureg.mm,
        height=5 * ureg.mm,
    )

    # Our detector: in this case, an ideal point-like detector sampling per steradian
    detector = Detector(observation_angle=60 * ureg.degree)

    # Numerical settings for the simulation: how many trials to score for PXR/CBS spectra,
    # and how many for the brem spectrum. Note that these spectra reuse the same electron trajectories,
    # so the total number of transported electrons is simply MAX(cxr_histories, brem_histories)
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=2**18, brem_histories=512),
        seed=101,
        radiation=RadiationNumerics(
            cxr_reflections=CxrReflections(
                fiber=FiberAverage(cutoff_invang=8.0, roll_sampling="history"),
            ),
        ),
    )

    def _tracked(title, run, *args, **kwargs):
        """Call ``run(..., progress=...)`` under a bar: transport, then spectrum stages."""
        with mo.status.progress_bar(total=100, title=title, remove_on_exit=True) as bar:

            def report(event):
                # run_fraction is a nominal whole-run share: transport, then spectrum stages.
                percent = int(100 * (event.run_fraction or 0.0))
                if event.phase == "transport":
                    subtitle = f"transport: {event.done:,}/{event.total:,} electrons"
                else:
                    subtitle = f"spectrum: {event.stage}"
                    if event.detail:
                        subtitle += f" · {event.detail}"
                bar.update(increment=max(percent - bar.current, 0), subtitle=subtitle)

            return run(*args, progress=report, **kwargs)

    with mo.persistent_cache("simulation_cache"):
        result = _tracked(
            "Simulating electron transport and X-ray spectrum",
            simulate,
            beam,
            target,
            detector,
            numerics=numerics,
        )

    cxr = result.cxr.incoherent
    brem = result.brem
    characteristic = result.characteristic
    return beam, brem, characteristic, cxr, result


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Plot the results
    """)
    return


@app.cell
def _(brem, characteristic, cxr, plt, result):
    import numpy as np

    _figure, _axis = plt.subplots(figsize=(6.5, 4.75), layout="constrained")
    _axis.plot(cxr.photon_energy_eV / 1_000, cxr.density, label="PXR + CBS", color="blue")
    _axis.plot(brem.photon_energy_eV / 1_000, brem.density, label="Bremsstrahlung", color="orange")
    _axis.plot(
        characteristic.photon_energy_eV / 1_000,
        characteristic.density,
        label="Characteristic Radiation",
        color="green",
    )
    # 0.25 eV bins across the displayed window.
    energy_edges_eV = np.linspace(100.0, 3700.0, 14401)
    total = result.total_spectrum(energy_edges_eV, boundary="clip")
    _axis.stairs(
        total.represented_density,
        total.edges_eV / 1000,
        label="Total represented",
        color="purple",
        linestyle="-.",
        linewidth=1.5,
    )
    _axis.set(
        xlabel="Photon energy (keV)",
        ylabel=r"Photons / (electron $\cdot$ eV $\cdot$ sr)",
        title=r"30 keV electrons $\rightarrow$ 300 nm HOPG",
        xlim=(0.1, 3.7),
        yscale="log",
        ylim=(1e-14, 1e-5),
    )
    _axis.grid(alpha=0.25)
    _axis.legend()
    _figure  # noqa: B018 - marimo renders the final expression
    return (energy_edges_eV,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpreting the spectrum

    The blue curve combines parametric X-ray radiation (PXR) and coherent
    bremsstrahlung (CBS). Find the basal $(002)$ and $(004)$ lines, with
    the second near twice the photon energy of the first. Non-basal reflections
    also contribute to this curve. Their photon energies vary with the sampled
    crystallite roll, so their contributions are spread across a wider range.

    Find the green characteristic line near **0.277 keV** (277 eV) and
    the orange bremsstrahlung continuum. The horizontal axis uses keV, but
    the vertical axis is still a density **per eV**. Use the legend to
    distinguish individual components from the purple total.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Now, together, and linear

    Zoom in on **650–775 eV**. The component curves keep their native
    energy grids. For the purple sum, `total_spectrum()` rebins the
    represented yield onto **0.25 eV** bins. With `boundary="clip"`,
    a bin can have incomplete coverage. Missing contributions cannot
    be assumed to be zero.

    In the next plot we multiply by the electron rate for **5 nA** and
    by the detector's solid angle, assuming uniform directional density
    across that acceptance. Read the vertical axis in **photons/(s·eV)**,
    before detector response or exposure.
    """)
    return


@app.cell
def _(beam, energy_edges_eV, plt, result):
    from scipy.constants import elementary_charge

    # Mean beam current in amperes.
    _current_A = beam.bunch_charge_pc * 1e-12 * beam.rep_rate_hz

    _scale = _current_A / elementary_charge * result.accepted_solid_angle_sr()

    _components = {
        "PXR + CBS": result.cxr.incoherent,
        "Bremsstrahlung": result.brem,
        "Characteristic Radiation": result.characteristic,
        "Channeling Radiation": result.channeling,
        "Transition Radiation": result.transition,
    }

    _lower, _upper = 650, 775
    _figure, _axis = plt.subplots(figsize=(7, 3.8), layout="constrained")

    for _name, _component in _components.items():
        if _component is not None:
            _energies = _component.photon_energy_eV
            _visible = (_energies >= _lower) & (_energies <= _upper)
            _axis.plot(
                _component.photon_energy_eV[_visible],
                _component.density[_visible] * _scale,
                label=_name,
            )

    _energies = energy_edges_eV
    _visible = (_energies >= _lower) & (_energies <= _upper)
    _total = result.total_spectrum(
        energy_edges_eV[_visible],
        boundary="clip",
    )

    _axis.stairs(
        _total.represented_density * _scale,
        _total.edges_eV,
        color="purple",
        linestyle="-.",
        linewidth=1.5,
        label="Total represented",
    )

    _axis.set(
        xlabel="Photon energy (eV)",
        ylabel=r"Photons / (s $\cdot$ eV)",
        title=r"30 keV electrons $\rightarrow$ 300 nm HOPG",
        xlim=(_lower, _upper),
        yscale="linear",
    )

    _axis.set_ylim(bottom=0)
    _axis.grid(alpha=0.25)
    _axis.legend()
    _figure  # noqa: B018 - marimo renders the final expression
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpretation

    In the saved figure, the purple curve peaks near **715 eV** at about
    **1.2 photons/(s·eV)**. To estimate a rate over a finite energy band,
    integrate the density across that band. The height of a peak alone
    does not give the number of detected photons.

    If you see `CxrGridTruncationWarning`, check the reported upper bound
    on the fraction of line yield above the
    [grid ceiling](https://pyrite.readthedocs.io/en/latest/validation/beam-transport/line-grid-emission-ceiling.html).
    Increasing the number of histories leaves that energy limit in place.

    For an integrated total, use `result.integrated_yield()`. It integrates
    each component on its own grid. Keep track of any uncovered windows.
    The line spectrum here already includes interference between PXR and CBS.

    In the live notebook, halve only `cxr_histories` and compare the noise
    on the log plot. Restore the count, change only the observation angle
    and look for a shift in the lines. Keep the seed at 101 to make
    comparisons repeatable on the same backend.

    ## Crystals and Reciprocal Lattice Vectors

    To understand the two lines, follow the $(002)$ and $(004)$ reflections
    from the [reciprocal lattice](https://pyrite.readthedocs.io/en/latest/physics/materials/crystal-structure.html#reciprocal-lattice)
    to the [resonance condition](https://pyrite.readthedocs.io/en/latest/physics/radiation-physics/coherent-radiation.html#resonance-condition).
    [Fiber texture](https://pyrite.readthedocs.io/en/latest/physics/materials/reflection-selection.html#fiber-texture)
    explains why rotating crystallites affects the non-basal reflections
    differently.

    Continue with notebook 02 for yields and rates or notebook 03 to predict
    line energies. Check [model limitations](https://pyrite.readthedocs.io/en/latest/physics/capabilities.html)
    and [validation status](https://pyrite.readthedocs.io/en/latest/validation/status-summary.html)
    before drawing quantitative conclusions.
    """)
    return


if __name__ == "__main__":
    app.run()
