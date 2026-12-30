# Working with results

```{index} ! checkpoint, ! saved results
```

Open a **saved checkpoint**, plot its X-ray spectra and compare the
radiation components in a fixed energy band. Reading the checkpoint
does not rerun electron transport.

If you already have a Python `Result` in memory, follow
[Understanding simulation results](../notebooks/fundamentals/02-understanding-results.ipynb).
To create and resume checkpoints from Python, use
[Persisted parameter studies](../notebooks/designing/18-persisted-parameter-studies.ipynb).

## Plot one saved case

Start with the [CPU quickstart](getting-started.md#run-the-quickstart-profile).
To work entirely in the viewer, [open the saved dataset](#explore-and-export-interactively).
For Python, use an environment with `pyrite-mc[plots]` or `pyrite-mc[apps]`
installed. A standalone `uv tool` installation only supplies the command
to your shell. See the [pip instructions](getting-started.md#install-pyrite-on-cpu)
to set up a Python environment.

In the quickstart terminal, find the path to the saved case.

```bash
pyrite checkpoint list -o json
```

In `payload.checkpoints`, locate the entry whose `label` starts with
`hopg@quickstart-`. Look for `readable` set to `true` and `record_count` equal
to `1`. If the list is empty, [check the workspace](troubleshooting.md#analysis-cannot-find-output).

Download {download}`working_with_results.py <../examples/working_with_results.py>`.
From the folder containing that file, run the following command, replacing
`CHECKPOINT_PATH` with the full `path` from the entry. Keep the quotes around
the directory name.

<!-- verify: skip (downloadable script and a path chosen by the user) -->
```bash
python working_with_results.py "CHECKPOINT_PATH"
```

The script expects one saved case. The bundled example uses **30 keV**
electrons, a **2 µm** HOPG target, **45°** tilt and a **90°** observation
angle.

## Read the plot

The left panel shows the three source spectra. The right panel compares
two yields in the shaded energy band. This example uses a checkpoint
from **PyRITE 0.21.0** with seed **1** and **600** sampled histories.
Your version and adaptive stopping point can change the curves.

```{eval-rst}
.. plot::
   :alt: Three saved HOPG source components and a comparison of their PXR/CBS and characteristic yields in the 100 to 1000 eV band.
   :caption: Saved HOPG quickstart case from PyRITE 0.21.0. Each spectrum retains its own grid. The bar chart excludes bremsstrahlung.

   from _tutorials import working_with_results
   working_with_results()
```

The characteristic peak near 277 eV dominates the **100–1,000 eV** integral;
PXR/CBS produces separate narrow structure. The curves show density in
**photons/(incident electron · eV · sr)**. Integrating over energy removes
`/eV`, giving **photons/(incident electron · sr)**. `radiation_band_metrics`
interpolates band endpoints within the saved line grid and integrates its
additive line components; it excludes the continuum. The plotted `brem_wide`
uses its own wider grid, while the checkpoint's `brem` is already interpolated
onto the line grid. Do not add native arrays with different energy axes.

No current, acceptance, exposure, filter or detector-response factor has been
applied. These are simulated source components, not measured counts. The
checkpoint's `scale` and `source_current_na` support explicit flux conversion;
[detector-response recipes](../reference/python-scene-recipes.md#apply-detector-response-explicitly)
cover response folding.

The adaptive stopping decision alone cannot establish convergence of
every spectral bin or the carbon-line integral. Check sampling, grid and
reflection convergence before quantitative use; consult the
[model capability matrix](../physics/capabilities.md) and
[validation status](../validation/status-summary.md). The
{download}`stored arrays and provenance <../examples/data/working_with_results.json>`
retain resolved inputs, adaptive diagnostics, dataset identity and input-file
hashes. Normal documentation builds plot those arrays without simulation or
table downloads.

## Inspect the Python script

The script passes the dataset name and its parent directory to
[`load_checkpoint`](../reference/python-api/storage.md#component-checkpoints).
The loading and reduction functions below are **advanced-stable** APIs.

```{literalinclude} ../examples/working_with_results.py
:language: python
:start-after: tutorial-start
:end-before: tutorial-end
```

(checkpoint-layout-and-identity)=
(analyze-or-export)=
(stored-components)=
(pixel-detector-observations)=
(preserve-or-reduce-data)=

## Explore and export interactively

With `pyrite-mc[apps]` installed, open the saved-dataset picker:

```bash
pyrite app analysis launch hopg
```

Choose **Checkpoint**, then beam energy, thickness, tilt and azimuth. Inspect
source components before enabling detector response. Keep the dataset identity
with the figure: matching material names can hide different resolved inputs.

```bash
pyrite app analysis export hopg-analysis
```

This writes `pyrite-output/results/hopg-analysis.html`. Retain the component
checkpoint and record its identity, revision, selected coordinates, response
and post-processing settings; exported HTML is a presentation artifact.

## Other checkpoint workflows

Use the [checkpoint and app reference](../reference/results-and-apps.md) for
component files, dataset identity, interactive analysis, pixel observations,
comparison, export and archiving.

(save-electron-trajectories)=
(find-and-describe-captures)=
(export-segments-for-visualization)=
(score-spectra-from-saved-trajectories)=
(export-scene-geometry)=
(inspect-trajectories-in-paraview)=
(paraview-preset)=
(analyze-saved-trajectory-captures)=

## Saved electron histories

Checkpoints retain spectra. To keep and visualize the electron histories
behind them, follow [Save and inspect electron trajectories](saved-trajectories.md).

(planar-channeling-demo)=
(shaped-entry-wavefunctions-experimental)=

## Experimental quantum views

The [channeling app reference](../reference/results-and-apps.md#channeling-app)
and [planar channeling guide](experimental-planar-channeling.md) cover solver
visualization and the restrictions on entrance-state selection.
