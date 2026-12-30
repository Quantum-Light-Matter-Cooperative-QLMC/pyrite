# Interactive Tutorials

```{index} ! tutorials
```

[Trace an electron through a target](fundamentals/00-electron-trajectories.ipynb)
or go straight to [your first X-ray spectrum](fundamentals/01-first-spectrum.ipynb).
Every tutorial includes saved figures you can read without installing PyRITE.

## Choose a starting point

- **[Fundamentals](fundamentals/index.md).** Follow the five lessons in order
  to connect electron tracks and physical units to spectra, photon rates
  and line energies.
- **[Designing simulations](designing/index.md).** [Align apertures](designing/04a-aligning-3d-apertures.ipynb),
  [predict detector counts](designing/06-detector-counts.ipynb),
  [check convergence](designing/07-sampling-convergence-performance.ipynb) or
  [resume a parameter study](designing/18-persisted-parameter-studies.ipynb).
- **[Specialized workflows](specialized/index.md).** [Import a beam](specialized/09-importing-electron-beams.ipynb),
  explore transition radiation, optimize a source or tune CUDA execution.
- **[Quantum and channeling](quantum/index.md).** Explore experimental
  [transverse states](quantum/12-transverse-quantum-states.ipynb) before
  comparing planar and axial diagnostics.

## Run or change a notebook

Use **Open in Molab** at the top of a lesson to edit it online.
For local work, download the Marimo source and use a
[Python environment](../guides/getting-started.md#install-pyrite-on-cpu)
with the dependencies listed at the top of that file. For example, from
the folder containing the first spectrum notebook, run

<!-- verify: skip (user-downloaded source, starts an interactive editor) -->
```bash
marimo edit 01-first-spectrum.py
```

Allow time for the first table download and CPU compilation. Each page
identifies the PyRITE version and backend that produced its saved output.
Check the [specialized requirements](specialized/index.md) before running
optimization or GPU examples.

In a live notebook, try dragging a box around the density curve in
[Units and quantities](fundamentals/00a-units-and-quantities.ipynb).
Shift-drag to draw a lasso. The readout updates from the selected samples
without rerunning transport. Try the same gesture on the
[line energies](fundamentals/03-pxr-line-energies.ipynb), detector image or
beam phase space.

For a specific task, see the [how-to guides](../guides/index.md).
Look up inputs and results in the [Python API](../reference/python-api/index.md).

```{toctree}
:hidden:

Fundamentals <fundamentals/index>
Designing simulations <designing/index>
Specialized workflows <specialized/index>
Quantum and channeling (experimental) <quantum/index>
```
