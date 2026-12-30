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

    # Change the backend before the first PyRITE import; restart to change it.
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
    # Electron trajectories: where X-rays come from

    Before calculating a spectrum, PyRITE follows sampled electron histories
    through the target. Each electron's straight flight _segment_
    between scattering events has a defined position, direction, path length
    and changing kinetic energy. Elastic scattering changes the next flight's
    direction, while the material's _stopping power_ reduces the energy as
    the electron moves.

    Depending on the simulation mode, this stopping
    power is either treated as purely `continuous` (the "Continuous
    Slowing Down Approximation", or CSDA), or, if `shell-soft-hard` is enabled,
    inelastic energy losses are split between continuous low-energy stopping
    and discrete inelastic events above a cutoff, sampled directly
    via inelastic scattering cross sections from _BremsLib_. In this case,
    discrete inelastic events cause electrons to both lose energy and change
    direction.

    Here **65,536 sampled 30 keV electrons** enter a **4 µm HOPG slab** at
    normal incidence. We use a point beam, an infinite lateral slab and the
    tabulated ELSEPA elastic model. Collision stopping is continuous here;
    coupled radiative losses and atomic-electron deflection are disabled so
    the example isolates elastic scattering and continuous slowing down.

    This is the _transport_ part of a simulation, so no spectral calculations
    are conducted yet. The fixed `seed = 1` makes runs repeatable, but only
    for this particular combination of backend and transport core.
    """)
    return


@app.cell
def _(mo):
    from pyrite.beams import Beam, PointBunch, PointSpot
    from pyrite.config import FixedSampling, KernelTuning, Numerics, Physics
    from pyrite.geometry import Slab
    from pyrite.transport import simulate_trajectories
    from pyrite.units import ureg

    histories = 65_536
    seed = 1
    thickness_nm = (4 * ureg.um).to("nm").magnitude

    beam = Beam(kinetic_energy=30 * ureg.keV, transverse=PointSpot(), longitudinal=PointBunch())
    target = Slab(
        "hopg",
        thickness_nm * 10,
        tilt_deg=0.0,
        width=None,
        height=None,
        allow_normal_incidence=True,
    )
    physics = Physics(
        inelastic_model="continuous",
        straggling=False,
        elastic_model="elsepa",
        bremsstrahlung_model="eedl",
        radiative_model="uncoupled",
        atomic_electron_deflection="none",
    )
    numerics = Numerics(
        sampling=FixedSampling(histories, histories),
        seed=seed,
        execution=KernelTuning(transport_core="per-electron"),
    )

    def _transport(**kwargs):
        """Transport under a progress bar of finished electrons."""
        with mo.status.progress_bar(
            total=histories, title="Transporting electrons", remove_on_exit=True
        ) as bar:

            def report(done, total):
                bar.update(
                    increment=max(done - bar.current, 0), subtitle=f"{done:,}/{total:,} electrons"
                )

            return simulate_trajectories(transport_progress=report, **kwargs)

    # cache the results of expensive simulate_trajectories calls
    with mo.persistent_cache(name="simulate_trajectories_cache"):
        transport_result = _transport(
            beam=beam,
            target=target,
            physics=physics,
            numerics=numerics,
            E_cut_keV=(5 * ureg.keV).magnitude,
            max_steps=20_000,
        )
    return histories, thickness_nm, transport_result


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Follow the electrons

    `simulate_trajectories()` returns a `Trajectories` object whose
    `.segments` mapping contains NumPy arrays, **one entry per material
    segment**, not one entry per electron. Instead, each entry has an `electron_id`
    field which tags the electron it is associated with. The entry `r_mid` is
    the midpoint in **Å**, `v_hat` the direction unit vector, and `L_ang` the
    segment length in **Å**. Thus the two endpoints are

    $$\mathbf r_\pm = \mathbf r_{\rm mid} \pm \frac{L}{2}\hat{\mathbf v}.$$

    `E_start_keV` and `E_end_keV` describe the continuously slowing electron.
    We color each segment by its mean kinetic energy, not by photon energy.
    The plot shows **32 of the 65,536 histories** so individual turns remain visible.
    The entrance is at depth 0; the exit face is at 4,000 nm.
    """)
    return


@app.cell(hide_code=True)
def _(np, transport_result):
    rows = transport_result.segments
    midpoint = np.asarray(rows["r_mid"])
    direction = np.asarray(rows["v_hat"])
    length = np.asarray(rows["L_ang"])
    electron_ids = np.asarray(rows["electron_id"])
    energy_start_keV = np.asarray(rows["E_start_keV"])
    energy_end_keV = np.asarray(rows["E_end_keV"])
    event_codes = np.asarray(rows["event_kind"])
    return (
        direction,
        electron_ids,
        energy_end_keV,
        energy_start_keV,
        event_codes,
        length,
        midpoint,
        rows,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Array sorting

    Midpoint rows may be ordered by substep-ID rather than by electron ID. This means the last entry in an array doesn't necessarily correspond to the end of that electron's transport, and thus we must first sort the electrons into electron-major, substep-minor order.
    """)
    return


@app.cell
def _(
    direction,
    electron_ids,
    energy_end_keV,
    energy_start_keV,
    histories,
    length,
    midpoint,
    np,
    rows,
):
    order = np.lexsort((rows["substep_id"], rows["flight_id"], electron_ids))
    is_terminal = np.r_[np.diff(electron_ids[order]) != 0, True]
    last_rows = order[is_terminal]
    assert len(last_rows) == histories

    starts_nm = (midpoint - length[:, None] * direction / 2) / 10.0
    ends_nm = (midpoint + length[:, None] * direction / 2) / 10.0
    representative_keV = 0.5 * (energy_start_keV + energy_end_keV)
    displayed_rows = electron_ids < 32
    return displayed_rows, ends_nm, last_rows, representative_keV, starts_nm


@app.cell
def _(
    displayed_rows,
    ends_nm,
    event_codes,
    last_rows,
    np,
    plt,
    representative_keV,
    starts_nm,
    thickness_nm,
):
    from matplotlib.collections import LineCollection

    # Two-dimensional projection of the true three-dimensional segments.
    lines = np.stack(
        (starts_nm[displayed_rows][:, [0, 2]], ends_nm[displayed_rows][:, [0, 2]]), axis=1
    )
    fig_tracks, ax_tracks = plt.subplots(figsize=(6.5, 4.75), layout="constrained")
    ax_tracks.axhspan(0, thickness_nm, color="0.4", alpha=0.35, zorder=0)
    tracks = LineCollection(lines, cmap="turbo", linewidths=1.3)
    tracks.set_array(representative_keV[displayed_rows])
    tracks.set_clim(5, 30)
    ax_tracks.add_collection(tracks)

    # Mark visible terminal track endpoints, using row-end event codes:
    # 4 = exit through entrance (backscatter), 5 = exit through back face.
    fate_legend = (
        (4, "^", "Backscattered", "b"),
        (5, "v", "Transmitted", "g"),
        (7, "x", "Absorbed", "r"),
    )
    for code, symbol, label, color in fate_legend:
        selected = last_rows[
            (last_rows < len(displayed_rows))
            & displayed_rows[last_rows]
            & (event_codes[last_rows] == code)
        ]
        if selected.size:
            ax_tracks.scatter(
                ends_nm[selected, 0],
                ends_nm[selected, 2],
                marker=symbol,
                s=35,
                label=label,
                zorder=3,
                color=color,
            )
    extent = np.concatenate((starts_nm[displayed_rows, 0], ends_nm[displayed_rows, 0]))
    margin = max(80.0, 0.07 * np.ptp(extent))
    ax_tracks.set(
        xlim=(extent.min() - margin, extent.max() + margin),
        ylim=(thickness_nm + 80.0, -80.0),
        xlabel="Transverse position x (nm)",
        ylabel="Depth z (nm)",
        title="32 sampled primary tracks · 30 keV on HOPG",
    )
    ax_tracks.grid(alpha=0.2)
    if ax_tracks.get_legend_handles_labels()[0]:
        ax_tracks.legend(loc="lower right", fontsize=8)
    fig_tracks.colorbar(tracks, ax=ax_tracks, label="Electron kinetic energy (keV)")
    fig_tracks  # noqa: B018 - display the figure in marimo
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Depth, energy and exit outcomes

    We can see each individual electron's fate via the final `event_kind`
    of each primary history. `EXIT_TOP=4` means backscattered,
    `EXIT_BOTTOM=5` transmitted, `EXIT_SIDE=6` escaped laterally, and
    `CUTOFF=7` stopped at the 5 keV tracking threshold.
    """)
    return


@app.cell(hide_code=True)
def _(
    electron_ids,
    ends_nm,
    energy_end_keV,
    energy_start_keV,
    event_codes,
    histories,
    last_rows,
    np,
    starts_nm,
    thickness_nm,
    transport_result,
):
    depth_edges_nm = np.linspace(0, thickness_nm, 41)
    low = np.minimum(starts_nm[:, 2], ends_nm[:, 2])[:, None]
    high = np.maximum(starts_nm[:, 2], ends_nm[:, 2])[:, None]
    dz = high - low
    overlap = np.maximum(
        0, np.minimum(high, depth_edges_nm[1:]) - np.maximum(low, depth_edges_nm[:-1])
    )
    shares = np.divide(overlap, dz, out=np.zeros_like(overlap), where=dz > 1e-12)
    # Zero-depth-span (nearly transverse) rows deposit in their midpoint bin.
    flat = dz[:, 0] <= 1e-12
    if np.any(flat):
        index = np.searchsorted(depth_edges_nm, starts_nm[flat, 2], side="right") - 1
        valid = (index >= 0) & (index < len(depth_edges_nm) - 1)
        shares[np.flatnonzero(flat)[valid], index[valid]] = 1.0
    continuous_loss_keV = np.maximum(0, energy_start_keV - energy_end_keV)
    depth_loss_per_electron_nm = (
        np.sum(shares * continuous_loss_keV[:, None], axis=0) / histories / np.diff(depth_edges_nm)
    )

    fates = {
        "Backscatter": int(transport_result.segments["n_backscattered"]),
        "Transmission": int(transport_result.segments["n_transmitted"]),
        "Side exit": int(transport_result.segments["n_side_exited"]),
        "Cutoff stop": int(transport_result.segments["n_cutoff_stopped"]),
    }
    assert sum(fates.values()) + int(transport_result.segments.get("n_missed", 0)) == histories
    assert np.count_nonzero(event_codes[last_rows] == 4) == fates["Backscatter"]
    assert np.count_nonzero(event_codes[last_rows] == 5) == fates["Transmission"]
    escaped_top_keV = energy_end_keV[last_rows[event_codes[last_rows] == 4]]
    escaped_bottom_keV = energy_end_keV[last_rows[event_codes[last_rows] == 5]]
    # A cross-check of the unweighted history denominator (not the row count).
    assert len(np.unique(electron_ids)) == histories
    return (
        depth_edges_nm,
        depth_loss_per_electron_nm,
        escaped_bottom_keV,
        escaped_top_keV,
        fates,
    )


@app.cell
def _(depth_edges_nm, depth_loss_per_electron_nm, plt):
    fig_loss, axis_loss = plt.subplots(1, 1, figsize=(6.5, 4.75), layout="constrained")
    centers = 0.5 * (depth_edges_nm[1:] + depth_edges_nm[:-1])
    axis_loss.step(centers, depth_loss_per_electron_nm, where="mid")
    axis_loss.set(
        xlabel="Depth (nm)",
        ylabel="Continuous energy loss (keV / electron / nm)",
        title="Energy Loss Along Flights",
    )
    axis_loss.grid(alpha=0.2)
    fig_loss  # noqa: B018 - disp
    return


@app.cell
def _(escaped_bottom_keV, escaped_top_keV, np, plt):

    fig_escape_energies, axis_escape_energies = plt.subplots(
        1, 1, figsize=(6.5, 4.75), layout="constrained"
    )
    bins = np.linspace(0, 30, 61)
    axis_escape_energies.hist(
        [escaped_top_keV, escaped_bottom_keV],
        bins=bins,
        label=["Backscatter", "Transmission"],
        stacked=True,
    )
    axis_escape_energies.set(
        xlabel="Exit kinetic energy (keV)",
        ylabel="Sampled electrons",
        title="Escaped Electron Kinetic Energies",
        yscale="log",
    )
    axis_escape_energies.legend(fontsize=8)
    axis_escape_energies.grid(alpha=0.2)
    fig_escape_energies  # noqa: B018 - display the figure in marimo
    return


@app.cell
def _(fates, histories, plt):
    fig_outcomes, axis_outcomes = plt.subplots(1, 1, figsize=(6.5, 4.75), layout="constrained")
    labels = list(fates)
    percentages = [100.0 * count / histories for count in fates.values()]
    axis_outcomes.bar(range(len(labels)), percentages)
    axis_outcomes.set(
        xticks=range(len(labels)),
        xticklabels=labels,
        ylabel="Incident histories (%)",
        ylim=(0, 105),
        title="Terminal Outcomes",
    )
    axis_outcomes.tick_params(axis="x", labelrotation=35)
    fig_outcomes  # noqa: B018 - display the figure in marimo
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Measuring energy loss and outcomes

    The depth profile attributes the continuous loss `E_start_keV - E_end_keV`
    across the depth span of each straight segment,
    then divides by the number of **incident sampled electrons** and bin
    width. This is a **continuous energy-loss profile**. An electron can
    traverse the same depth bin more than once after scattering.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## How the tracks become X-ray predictions

    **Elastic collisions** kink the track. **Continuous inelastic losses**
    reduce its kinetic energy; this simplified call does not explicitly
    transport secondary electrons or sample individual hard bremsstrahlung
    photons. With `energy_model="midpoint"`, the row-end `event_kind` marks
    the interaction or boundary _after_ the straight segment.

    Downstream radiation calculations integrate contributions _along individual
    segments_. The bremsstrahlung continuum is produced by electron–atom
    interactions; PXR/CBS requires the electron's electromagnetic field to
    scatter from the periodic crystal. PXR/CBS contributions are phase- and
    observation-direction-dependent, so a high energy-loss bin is **not**
    necessarily a strong X-ray-emission bin. This public transport call does
    not return emission-weighted depth; we deliberately do not invent one.

    In a **thin** target, electrons usually have less opportunity to scatter
    and lose energy before leaving, preserving the incident direction and
    energy relevant to a narrow PXR resonance. More material can increase
    the total radiation opportunity, but also increases scattering,
    dephasing and photon attenuation; thinner is **not always brighter**.
    Change `thickness_nm` to 100, rerun, and compare the outcomes. More
    histories are needed for precise backscatter probabilities.

    Finally, **65,536 numerical histories are not 65,536 electrons in a bunch**.
    A physical beam usually contains many more electrons; radiation yields per
    incident electron are subsequently scaled using the physical beam
    current.

    Next, try [Units and quantities in PyRITE](https://pyrite.readthedocs.io/en/latest/notebooks/fundamentals/00a-units-and-quantities.html).
    Explore
    [How PyRITE works](https://pyrite.readthedocs.io/en/latest/physics/how-pyrite-works.html),
    [electron transport physics](https://pyrite.readthedocs.io/en/latest/physics/beam-transport/electron-transport.html),
    [transport row contract](https://pyrite.readthedocs.io/en/latest/physics/beam-transport/transport-outputs.html), and
    [transport validation ledger](https://pyrite.readthedocs.io/en/latest/validation/ledger-transport-background.html).
    """)
    return


if __name__ == "__main__":
    app.run()
