"""Explore the experimental electron dose scorer from a PyRITE checkout."""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    from pyrite.beams import Beam, PointBunch, PointSpot
    from pyrite.config import FixedSampling, KernelTuning, Numerics, Physics
    from pyrite.geometry import Slab
    from pyrite.transport import score_dose, simulate_trajectories

    return (
        Beam,
        FixedSampling,
        KernelTuning,
        Numerics,
        Physics,
        PointBunch,
        PointSpot,
        Slab,
        mo,
        np,
        plt,
        score_dose,
        simulate_trajectories,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Where does a 20 keV electron deposit energy?

    Follow 256 sampled primaries into 10 µm of silicon on CPU with seed 488.
    The **experimental** scorer spreads continuous loss along each segment
    and deposits the 1 keV cutoff residual at the stopping point. This
    approximation omits photon transport and explicit secondary production.
    A point beam makes the near-surface peak sensitive to voxel size.
    """)
    return


@app.cell
def _(
    Beam,
    FixedSampling,
    KernelTuning,
    Numerics,
    Physics,
    PointBunch,
    PointSpot,
    Slab,
    simulate_trajectories,
):
    tracks = simulate_trajectories(
        Beam(20.0, transverse=PointSpot(), longitudinal=PointBunch()),
        Slab(
            "silicon", 100000.0, tilt_deg=0.0, allow_normal_incidence=True, width=None, height=None
        ),
        physics=Physics(
            radiative_model="uncoupled", inelastic_model="continuous", straggling=False
        ),
        numerics=Numerics(
            sampling=FixedSampling(256, 256),
            seed=488,
            execution=KernelTuning(transport_core="lockstep"),
        ),
        E_cut_keV=1.0,
    )
    return (tracks,)


@app.cell
def _(mo):
    width = mo.ui.slider(1, 10, value=4, label="Square aperture width (µm)", show_value=True)
    width  # noqa: B018 - Marimo display
    return (width,)


@app.cell
def _(np, score_dose, tracks, width):
    half = width.value * 5000.0
    depth = np.linspace(0.0, 100000.0, 101)
    score = score_dose(tracks, x_ang=[-half, half], y_ang=[-half, half], z_ang=depth)
    return depth, score


@app.cell
def _(depth, plt, score):
    _fig, _axes = plt.subplots(2, 1, sharex=True, figsize=(7, 5), layout="constrained")
    _axes[0].stairs(score.depth_keV, depth / 10000, color="teal")
    _axes[0].set_ylabel("keV / primary per bin")
    _axes[1].stairs(score.dose_Gy.ravel(), depth / 10000, color="indigo")
    _axes[1].set(ylabel="Gy / primary", xlabel="Depth in silicon (µm)", xlim=(0, 5))
    _fig  # noqa: B018 - Marimo display
    return


@app.cell(hide_code=True)
def _(mo, score):
    _totals = score.totals_keV
    _n = score.provenance["primaries"]
    mo.md(f"""
    Each primary deposits **{_totals["inside"] / _n:.3f} keV** inside this
    aperture and **{_totals["outside"] / _n:.3f} keV** outside it on average.
    Another **{_totals["escaped"] / _n:.3f} keV** escapes the slab.

    Widen the aperture without rerunning transport. Once most tracks fit,
    the captured energy levels off while the mass in each 0.1 µm bin
    keeps growing. The mean dose falls. These values describe one incident
    electron on average. A physical exposure needs its own charge.
    """)
    return


if __name__ == "__main__":
    app.run()
