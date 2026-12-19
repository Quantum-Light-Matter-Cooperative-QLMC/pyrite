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

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    # Select the backend before importing PyRITE; restart to change it.
    os.environ.setdefault("PYRITE_MC_BACKEND", "cpu")
    import marimo as mo  # noqa: F401
    import matplotlib.pyplot as plt

    import pyrite

    with mo.status.spinner(title="Preparing PyRITE reference tables, warming JIT caches"):
        _ = pyrite.fetch_tables()  # Fetch data tables
        _ = pyrite.execution.warm_cache()
    return mo, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # From X-rays to detector counts

    Simulate a 30 keV beam on 100 nm HOPG and acquire an ideal pixel image.
    The **16 × 16** pixel panel sits **100 mm** away at **135°**;
    **0.01 pC** bunches at **1 MHz** give **10 nA** average current.
    """)
    return


@app.cell
def _():
    from pyrite import Scene, simulate
    from pyrite.beams import Beam, PointBunch, PointSpot
    from pyrite.detectors import PixelGrid, PlanarDetector, PlanarPose
    from pyrite.geometry import Slab
    from pyrite.units import ureg

    beam = Beam(
        kinetic_energy=30 * ureg.keV,
        transverse=PointSpot(),
        longitudinal=PointBunch(),
        bunch_charge=0.01 * ureg.pC,
        repetition_rate=1 * ureg.MHz,
    )
    panel = PlanarDetector(
        PlanarPose.from_observation(distance=100 * ureg.mm, polar=135 * ureg.degree),
        pixels=PixelGrid(shape=(16, 16), pitch=ureg.Quantity([1, 1], "mm")),
    )
    scene = Scene(
        beam,
        Slab(
            "hopg",
            thickness=100 * ureg.nm,
            tilt=30 * ureg.degree,
            width=5 * ureg.mm,
            height=5 * ureg.mm,
        ),
        panel,
    )
    return panel, scene, simulate, ureg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Define the observation

    `Scene` defines the geometry; `Observation` specifies response,
    exposure and angular sampling. `IdealPhotonCounter` has unit efficiency
    and no energy broadening. Count photons in **[0.5, 4) keV** over **1 s**
    using a seeded Poisson draw. The **4 × 4** angular tiles are the
    source-scoring resolution, not the **16 × 16** detector pixels.
    """)
    return


@app.cell
def _(ureg):
    from pyrite.config import AngularSampling
    from pyrite.detectors import IdealPhotonCounter
    from pyrite.observations import Acquisition, Observation

    acquisition = Acquisition(
        exposure=10 * ureg.s,
        measured_edges=ureg.Quantity([0.5, 4.0], "keV"),
        mode="poisson",
        seed=23,
    )
    observation = Observation(
        detector="detector",
        response=IdealPhotonCounter(),
        sampling=AngularSampling((4, 4)),
        acquisition=acquisition,
    )
    return (observation,)


@app.cell
def _(mo, observation, scene, simulate):
    from pyrite.config import CxrReflections, FixedSampling, Numerics, RadiationNumerics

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

    with mo.persistent_cache(name="simulate_cache", pin_modules=True):
        result = _tracked(
            "Simulating the detector observation",
            simulate,
            scene,
            observation=observation,
            numerics=Numerics(
                sampling=FixedSampling(cxr_histories=2**12, brem_histories=512),
                radiation=RadiationNumerics(CxrReflections(n_families=3)),
            ),
        )
    return (result,)


@app.cell
def _(panel, result):
    batch = result.acquire(
        region=(slice(None), slice(None)),
        components=("cxr", "brem", "characteristic"),
    )
    expected_image = batch.expected.sum(axis=-1).reshape(panel.pixels.shape)
    count_image = batch.total_counts.reshape(panel.pixels.shape)
    return count_image, expected_image


@app.cell
def _(count_image, expected_image, mo, plt):
    fig_counts, _axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    _maximum = max(float(expected_image.max()), float(count_image.max()))
    for _ax, _image, _title in zip(
        _axes,
        (expected_image, count_image),
        ("Expected counts", "Poisson realization (seed 23)"),
        strict=True,
    ):
        _artist = _ax.imshow(_image, origin="lower", vmin=0, vmax=_maximum)
        _ax.set(xlabel="Pixel column", ylabel="Pixel row", title=_title)
        _ax.set_xticks((0, 5, 10, 15))
        _ax.set_yticks((0, 5, 10, 15))
    fig_counts.colorbar(_artist, ax=_axes, label="Counts / pixel in 1 s ([0.5, 4) keV)")
    pixel_plot = mo.ui.matplotlib(_axes[0], debounce=True)
    pixel_plot  # noqa: B018
    return (pixel_plot,)


@app.cell(hide_code=True)
def _(count_image, expected_image, mo, pixel_plot):
    import numpy as np

    _selection = pixel_plot.value
    _message = (
        "In a live notebook, drag over the **left image** to compare counts for "
        "the same pixels in both panels. Shift-drag for a freehand region. "
        "Moving the selection keeps the same Poisson draw."
    )
    if _selection:
        _rows, _cols = np.indices(expected_image.shape)
        _mask = _selection.get_mask(_cols.ravel(), _rows.ravel()).reshape(expected_image.shape)
        _message = "No pixel centers selected. Try a larger region on the left."
        if _mask.any():
            _message = (
                f"**{_mask.sum()} pixels** in 1 s · "
                f"**{expected_image[_mask].sum():,.2f}** expected counts · "
                f"**{count_image[_mask].sum():,}** simulated counts"
            )
    mo.md(_message)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpretation

    Both images already include beam current, exposure, pixel solid angle
    and ideal response. **Do not rescale them again.** They include CXR,
    bremsstrahlung and characteristic photons within the reporting window;
    no downstream filter or background is modeled.

    The left panel is an _expected_ count image; the right is one Poisson
    realization. The shared color scale exposes counting noise, but does not
    include Monte Carlo uncertainty or calibration effects.

    Try changing only `acquisition.seed`, then doubling `exposure`.
    Counts vary with the seed; expectations scale with exposure.
    See the [detector how-to](https://pyrite.readthedocs.io/en/latest/guides/detector-observations.html)
    and [response physics](https://pyrite.readthedocs.io/en/latest/physics/detectors/detector-response.html).
    """)
    return


if __name__ == "__main__":
    app.run()
