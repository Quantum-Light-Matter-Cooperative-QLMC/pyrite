# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "endf-parserpy==0.17.0",
#     "marimo>=0.26.1",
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
    # Make Some Radiation

    Set up PyRITE, simulate a small crystalline target, and plot its X-ray spectrum.

    ## Environment and reference tables

    Locally, install the project environment and open this file with
    `pixi run marimo edit docs/notebooks/01-first-spectrum.py`.

    The first cell calls `pyrite.fetch_tables()` to install about 100 MB of
    pinned interaction data once; subsequent runs reuse the installed tables.
    Start on CPU. For NVIDIA execution, add `pyrite-mc[nvidia]`, select an
    available GPU in Molab (or use your local CUDA GPU), and set
    `PYRITE_MC_BACKEND` to `cuda` **before importing PyRITE**. Restart the
    kernel after changing the backend or installing CuPy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Crystals and Reciprocal Lattice Vectors

    In general, crystals are defined by planes of symmetry known as lattice planes.
    Lattice planes are generally defined by their [Miller indices](https://en.wikipedia.org/wiki/Miller_index) $(hkl)$,
    which describe their orientation in the unit cell. Taking the spatial Fourier transform of the lattice leads
    to the concept of a 'reciprocal lattice vector' $\mathbf{g}_{hkl}$, which is orthogonal in real space to its
    associated $(hkl)$ lattice plane. Its magnitude is related to the plane spacing by

    $$
    d = \frac{2 \pi}{|\mathbf{g}_{hkl}|}
    $$

    where $d$ is the spacing between two parallel $(hkl)$ lattice planes.

    Parametric X-ray Radiation (PXR) and Coherent Bremsstrahlung (CBS) are both generated through
    interactions which are fundamentally mediated by these reciprocal lattice vectors, as the lattice
    vectors define the momentum exchange which can occur between electrons and atoms in the lattice.
    For a given reciprocal lattice vector $\mathbf{g}_{hkl}$ and an incident electron with velocity $\mathbf{v}$,
    at an emission (or "observation") angle $\hat{n}$, both PXR and CBS produce photons with energy

    $$
    E_p = \hbar \frac{\mathbf{v} \cdot \mathbf{g}_{hkl}}{1 - (\mathbf{v} \cdot \hat{n})/c}
    $$

    A lattice which can exchange momentum $\mathbf{g}_{hkl}$ is also capable of exchanging $n\mathbf{g}_{hkl}$,
    meaning that photons can also be emitted at $nE_p$ for integer $n$.

    While an ideal crystal has an infinite number of reciprocal lattice vectors, not all contribute
    equally to X-ray emission. The strength of each contribution depends in part on the crystal's
    periodic structure, described by the Fourier coefficients of the X-ray dielectric susceptibility
    $\chi_{\mathbf{g}}$ for PXR, and the screened electrostatic crystal potential $U_{\mathbf{g}}$ for CBS.
    These coefficients depend on the arrangement of atoms within the unit cell: some reciprocal lattice vectors
    produce strong radiation amplitudes, while others are suppressed or even forbidden by destructive interference.

    Layered materials such as graphite, hexagonal boron nitride (hBN), and transition metal dichalcogenides (TMDs)
    are particularly interesting because of their pronounced structural anisotropy. In highly oriented pyrolytic graphite (HOPG),
    for example, the crystallites are preferentially aligned along the crystallographic $c$-axis (perpendicular to
    the basal planes), even though their in-plane orientations may vary. This makes reflections from the basal
    $\{00l\}$ planes particularly useful for generating well-defined X-ray spectral lines. Moreover, graphite's
    ABAB stacking produces systematic extinctions: the contributions from successive layers cancel for odd $l$,
    leaving $(002)$, $(004)$, etc., as the only allowed basal reflections.

    The resulting spectral intensity depends not only on the magnitudes of $\chi_{\mathbf{g}}$ and $U_{\mathbf{g}}$,
    but also on the emission geometry and interference between PXR and CBS. The linewidth additionally depends on
    factors such as crystal thickness, mosaic spread, electron-beam properties, and detector acceptance.
    These properties make suitably oriented layered crystals attractive candidates for tunable, narrow-linewidth soft-X-ray sources.

    We use the experimental `FiberAverage` model for HOPG. It samples one uniform
    roll angle per incident electron over graphite's 60° symmetry sector. The
    roll leaves basal reflections unchanged and rotates non-basal reflections
    about the $c$-axis, spreading their emission over photon energy. The $c$-axes
    are aligned in this example. We use a reciprocal-vector cutoff of
    $8\,\mathrm{\AA}^{-1}$ to bound the runtime. Quantitative results
    require checking convergence with the cutoff and the number of histories.

    This example uses 30 keV electrons incident upon a 400 nm HOPG slab.
    It's important to note that the sampled electron histories do _not_ represent
    a physical number of electrons in a bunch -- rather, they are simply the number
    of Monte Carlo trials that are simulated to produce these plots. The more histories,
    the less noisy the spectrum, with the statistical noise generally going down as $1/\sqrt{N}$.

    We use Pint quantities from `pyrite.units.ureg` for dimensional inputs,
    as we just learned in [Units and Quantities](https://pyrite.readthedocs.io/en/latest/notebooks/fundamentals/00a-units-and-quantities.html).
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

    # First, we define our electron beam:
    beam = Beam(
        kinetic_energy=30 * ureg.keV,  # 30 keV beam energy
        transverse=PointSpot(),  # point-like bunch (nonrealistic, of course),
        longitudinal=PointBunch(),
        repetition_rate=5.0 * ureg.kHz,
        bunch_charge=1.0 * ureg.pC,
    )

    # Next, our crystalline target: a 400 nm thick slab of Highly Oriented Pyrolytic Graphite
    target = Slab(
        "hopg",
        thickness=400 * ureg.nm,
        tilt=45 * ureg.degree,
        tilt_azimuth=180 * ureg.degree,
        width=5 * ureg.mm,
        height=5 * ureg.mm,
    )

    # Our detector: in this case, an ideal point-like detector sampling per steradian
    detector = Detector(observation_angle=135 * ureg.degree)

    # Numerical settings for the simulation: how many trials to score for PXR/CBS spectra,
    # and how many for the brem spectrum. Note that these spectra reuse the same electron trajectories,
    # so the total number of transported electrons is simply MAX(cxr_histories, brem_histories)
    numerics = Numerics(
        sampling=FixedSampling(cxr_histories=2**14, brem_histories=512),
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
    # 1 eV bins on the displayed energy window; never extrapolate.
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
        title=r"30 keV electrons $\rightarrow$ 400 nm HOPG",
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

    The blue PXR + CBS curve shows the basal $(002)$ and $(004)$ lines, with
    the second near twice the photon energy of the first. Non-basal reflections
    also contribute to this curve. Their photon energies vary with the sampled
    crystallite roll, so their contributions are spread across a wider range.

    In green, we see the _extremely_ dominant characteristic radiation line from the carbon atoms in the HOPG, at ~277 eV. Luckily, these
    characteristic X-rays are absorbed by a slight breeze (literally), so they shouldn't be too hard to filter out, leaving our
    soft-X-ray lines of interest.

    Lastly, in orange, we see our incoherent bremsstrahlung background, and, interestingly, we notice that it has a sharp drop right at the same energy
    as the characteristic line. This is because the absorption $K$-edge of carbon (i.e. the photon energy required to strip an inner-shell electron
    from the atom) is directly tied to the characteristic X-ray emission line, as this line is caused by excited conduction-band electrons decaying down
    into empty inner-shell states and emitting photons of very similar energy.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Now, together, and linear

    Plot components on their own native grids; they need no interpolation to
    share axes. To add them, `total_spectrum()` conservatively rebins all
    available families onto common 1 eV bins, preserving represented yield.
    `boundary="clip"` includes only supported emission; incomplete bins do
    not establish zero emission from missing families. The black curve is
    explicitly the represented sum, not extrapolation. Convert energy and
    density together with `to_energy("keV")`.
    The explicit mean current is bunch charge times repetition rate. Here we
    also acknowledge uniform directional density over the scalar detector's
    matching acceptance. The resulting curves are expected accepted photon
    rates before detector response or exposure.
    """)
    return


@app.cell
def _(beam, energy_edges_eV, plt, result):
    from scipy.constants import elementary_charge

    # Mean beam current in amperes.
    _current_A = beam.bunch_charge_pc * 1e-12 * beam.rep_rate_hz

    # Convert photons/(electron eV sr) to photons/(s keV).
    _scale = _current_A / elementary_charge * result.accepted_solid_angle_sr() * 1000

    _components = {
        "PXR + CBS": result.cxr.incoherent,
        "Bremsstrahlung": result.brem,
        "Characteristic Radiation": result.characteristic,
        "Channeling Radiation": result.channeling,
        "Transition Radiation": result.transition,
    }

    _lower, _upper = 700, 1000
    _figure, _axis = plt.subplots(figsize=(7, 3.8), layout="constrained")

    for _name, _component in _components.items():
        if _component is not None:
            _energies = _component.photon_energy_eV
            _visible = (_energies >= _lower) & (_energies <= _upper)
            _axis.plot(
                _component.photon_energy_eV[_visible] / 1000,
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
        _total.edges_eV / 1000,
        color="purple",
        linestyle="-.",
        linewidth=1.5,
        label="Total represented",
    )

    _axis.set(
        xlabel="Photon energy (keV)",
        ylabel=r"Photons / (s $\cdot$ keV)",
        title=r"30 keV electrons $\rightarrow$ 400 nm HOPG",
        xlim=(_lower / 1000, _upper / 1000),
        yscale="linear",
    )

    _axis.set_ylim(bottom=0)
    _axis.grid(alpha=0.25)
    _axis.legend()
    _figure  # noqa: B018
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Interpretation

    PXR and CBS are combined here because their amplitudes interfere. The electron bunch duration
    is, however, generally far longer than the wavelength of interest, meaning the interference
    is generally between many incoherent emitters which averages to the spectrum above.
    The last plot shows accepted components on native grids and their
    conservative common-bin represented sum. For an integrated total,
    `result.integrated_yield()` integrates each original component according
    to its node/bin-mean sampling before adding yields.
    Apply current and matching acceptance to those represented integrals; report
    uncovered windows rather than assuming missing emission is zero. Never sum
    alternative coherent and incoherent CXR modes.

    Try halving or doubling the history counts; see what happens to the spectrum, especially the CXR spectrum
    in the log plot. Then, change only the target thickness, or just the observation angle -- watch how the lines change.

    The fixed seed of 101 makes comparisons repeatable on the same backend.
    Continue to notebook 02
    to dive deeper into dissecting simulation results. Notebook 03 discusses how to predict CXR line
    energies; the [results how-to](https://pyrite.readthedocs.io/en/latest/guides/working-with-results.html)
    covers saved checkpoints, to keep from rerunning expensive simulations over and over. See
    [model limitations](https://pyrite.readthedocs.io/en/latest/physics/capabilities.html)
    and [validation status](https://pyrite.readthedocs.io/en/latest/validation/status-summary.html)
    before interpreting these small-sample results quantitatively.
    """)
    return


if __name__ == "__main__":
    app.run()
