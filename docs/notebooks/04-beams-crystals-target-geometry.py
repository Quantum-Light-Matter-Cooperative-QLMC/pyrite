# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "endf-parserpy==0.17.0",
#     "marimo>=0.26.1",
#     "pyrite-mc==0.40.1",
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

    # Select "cuda" before the first PyRITE import, then restart the kernel.
    os.environ.setdefault("PYRITE_MC_BACKEND", "cpu")
    import marimo as mo  # noqa: F401
    import matplotlib.pyplot as plt
    import numpy as np

    import pyrite

    with mo.status.spinner(title="Preparing PyRITE reference tables, warming JIT caches"):
        _ = pyrite.fetch_tables()  # Fetch data tables
        _ = pyrite.execution.warm_cache()
    return mo, np, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Beams, crystals and target geometry

    Change one design choice at a time and watch the PXR/CBS source respond:
    the **crystal orientation** moves the lines, while **target thickness**
    and the **beam spot** relative to the target footprint change how much
    radiation each incident electron produces.

    `TransverseSpot` sets a round Gaussian entrance spot by its **FWHM** in mm;
    `Slab` uses explicit Pint lengths and angles at the public boundary.
    `CrystalCut` fixes which lattice axis is normal to the surface.
    """)
    return


@app.cell
def _(mo, np):
    from pyrite import simulate
    from pyrite.beams import Beam, PointBunch, TransverseSpot
    from pyrite.config import CxrReflections, FixedSampling, Numerics, Physics, RadiationNumerics
    from pyrite.detectors import Detector
    from pyrite.geometry import CrystalCut, Slab

    band_eV = (600.0, 2_000.0)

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

    @mo.persistent_cache(pin_modules=True)
    def source(
        *,
        tilt_deg=30.0,
        thickness_nm=100.0,
        spot_fwhm_mm=0.45,
        cxr_histories=2**17,
        brem_histories=256,
    ):
        """PXR/CBS source for a 30 keV beam on a 2 mm × 2 mm HOPG (002) slab."""
        # Build unit-bearing objects inside: the cache cannot hash pint registries.
        from pyrite.units import ureg

        detector = Detector(observation_angle=135 * ureg.degree)
        beam = Beam(
            kinetic_energy=30 * ureg.keV,
            transverse=TransverseSpot(fwhm_x=spot_fwhm_mm * ureg.mm),
            longitudinal=PointBunch(),
        )
        target = Slab(
            "hopg",
            thickness=thickness_nm * ureg.nm,
            tilt=tilt_deg * ureg.degree,
            width=2 * ureg.mm,
            height=2 * ureg.mm,
            cut=CrystalCut(beam_uvw=(0, 0, 2)),
        )
        result = _tracked(
            f"Simulating {tilt_deg:g}° tilt, {thickness_nm:g} nm, {spot_fwhm_mm:g} mm spot",
            simulate,
            beam,
            target,
            detector,
            physics=Physics(brem_source="none"),  # isolate PXR/CBS
            numerics=Numerics(
                sampling=FixedSampling(cxr_histories=cxr_histories, brem_histories=brem_histories),
                radiation=RadiationNumerics(CxrReflections(n_families=3)),
            ),
        )
        return result.cxr.incoherent

    def band_yield(spectrum):
        """Photons / (incident electron · sr) in the band, with interpolated edges."""
        grid, lo, hi = spectrum.photon_energy_eV, *band_eV
        nodes = np.r_[lo, grid[(grid > lo) & (grid < hi)], hi]
        return float(np.trapezoid(np.interp(nodes, grid, spectrum.density), nodes))

    return band_eV, band_yield, source


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Crystal orientation moves the lines

    Simulate three tilts and mark the ideal (002) and (004) line centers from
    `photon_energies()` (notebook 03) on each spectrum.
    """)
    return


@app.cell
def _(np, source):
    from pyrite.tools import photon_energies

    tilts_deg = (20.0, 30.0, 40.0)
    tilt_spectra = [source(tilt_deg=_tilt) for _tilt in tilts_deg]
    predicted_eV = np.array(
        [
            photon_energies(
                "hopg", 30_000.0, tilt_deg=list(tilts_deg), theta_obs_deg=135.0, hkl=_hkl
            )[0]
            for _hkl in ((0, 0, 2), (0, 0, 4), (0, 0, 6))
        ]
    )  # shape: (reflection, tilt)
    return predicted_eV, tilt_spectra, tilts_deg


@app.cell
def _(plt, predicted_eV, tilt_spectra, tilts_deg):
    fig_tilt, _ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for _i, (_tilt, _spectrum) in enumerate(zip(tilts_deg, tilt_spectra, strict=True)):
        _ax.plot(
            _spectrum.photon_energy_eV / 1_000,
            _spectrum.density,
            color=f"C{_i}",
            label=f"{_tilt:g}°",
        )
        for _line_eV in predicted_eV[:, _i]:
            _ax.axvline(_line_eV / 1_000, color=f"C{_i}", ls=":", lw=1)
    _ax.set(
        xlabel="Photon energy (keV)",
        ylabel="Photons / (incident electron · eV · sr)",
        title="100 nm HOPG at 135°: dotted lines are ideal (002)/(004)/(006) centers",
        xlim=(0.3, 3.0),
        yscale="log",
    )
    _ax.legend(title="Sample tilt")
    _ax.grid(alpha=0.2)
    fig_tilt  # noqa: B018 - marimo renders the final expression
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Thickness and spot size set the yield

    Integrate the band yield for five thicknesses and two spots on the same
    2 mm footprint: a 0.45 mm spot that lands entirely on the crystal and a
    4 mm spot that overfills it.
    """)
    return


@app.cell
def _(band_yield, np, source):
    thicknesses_nm = np.array([25.0, 50.0, 100.0, 200.0, 400.0])
    spots_mm = (0.45, 4.0)
    thickness_yield = np.array(
        [
            [
                band_yield(source(thickness_nm=_t, spot_fwhm_mm=_spot, cxr_histories=2**12))
                for _t in thicknesses_nm
            ]
            for _spot in spots_mm
        ]
    )
    return spots_mm, thickness_yield, thicknesses_nm


@app.cell
def _(band_eV, plt, spots_mm, thickness_yield, thicknesses_nm):
    from matplotlib.ticker import NullFormatter

    fig_thickness, _ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for _spot, _yields in zip(spots_mm, thickness_yield, strict=True):
        _ax.plot(thicknesses_nm, _yields, "o-", label=f"{_spot:g} mm FWHM spot")
    _ax.set(
        xscale="log",
        yscale="log",
        xlabel="HOPG thickness (nm)",
        ylabel="Photons / (incident electron · sr)",
        title=f"PXR/CBS yield, {band_eV[0]:g}–{band_eV[1]:g} eV, 30° tilt",
        xticks=thicknesses_nm,
        xticklabels=[f"{_t:g}" for _t in thicknesses_nm],
    )
    _ax.xaxis.set_minor_formatter(NullFormatter())
    _ax.legend()
    _ax.grid(alpha=0.25, which="both")
    fig_thickness  # noqa: B018 - marimo renders the final expression
    return


@app.cell(hide_code=True)
def _(mo, spots_mm, thickness_yield):
    _ratio = thickness_yield[1] / thickness_yield[0]
    mo.md(
        f"The {spots_mm[1]:g} mm spot yields **{_ratio.min():.3f}× to {_ratio.max():.3f}×** "
        f"the {spots_mm[0]:g} mm yield per incident electron across these thicknesses."
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpretation

    Tilting the crystal rotates the reciprocal vector, so each line moves with
    tilt exactly as the analytic centers predict; transport and absorption shape
    the peaks but not their positions. Yield grows with thickness because each
    electron crosses more radiating lattice, but more slowly than linearly once
    multiple scattering, energy loss and photon self-absorption matter.

    Yields are normalized **per incident electron**, including electrons that
    miss the crystal. Only about one electron in six from the 4 mm spot lands
    on the tilted 2 mm footprint, so its yield falls by that same factor at
    every thickness: a geometric loss, not a change in emission physics. All runs use the default seed 1 and
    1,024–2,048 histories, so differences of a few percent are within sampling
    noise (notebook 07). Results are response-free source quantities, not counts.

    Try a different `material` (other crystals may need another `CrystalCut` and
    energy window) or rerun the tilt series at 60 keV.
    """)
    return


if __name__ == "__main__":
    app.run()
