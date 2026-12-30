---
myst:
  html_meta:
    description: >-
      PyRITE (pyrite-mc) is a Python Monte Carlo toolkit for electron transport
      and X-ray radiation simulation, including PXR and CBS in crystals.
---

# PyRITE — Electron transport and X-ray radiation simulation

PyRITE is a Python Monte Carlo library for modeling electron transport and
X-ray emission in solids. [Explore a saved example](#explore-results-in-the-browser)
without installing anything, or run your own simulation.

## First simulation

::::{grid} 1 2 2 2
:gutter: 2
:class-container: pyrite-start

:::{grid-item-card} Run the CPU quickstart
:link: guides/getting-started
:link-type: doc
:link-alt: Run the CPU quickstart

Install PyRITE, simulate graphite and open a saved spectrum.
:::

:::{grid-item-card} Plot your first spectrum
:link: notebooks/fundamentals/01-first-spectrum
:link-type: doc
:link-alt: Plot your first spectrum

Read the worked notebook or change the beam and detector in Molab.
:::

:::{grid-item-card} Run a scene in Python
:link: reference/python-scene-recipes
:link-type: doc
:link-alt: Run a scene in Python

Copy a short script and inspect the energy and density arrays in memory.
:::

:::{grid-item-card} Open saved results
:link: guides/working-with-results
:link-type: doc
:link-alt: Open saved results

Plot a checkpoint and integrate a photon energy band without rerunning transport.
:::
::::

Already installed? Run the example in a new workspace and look for one **quickstart** record.

```bash
pyrite tables fetch
pyrite run quickstart
pyrite checkpoint list
```

If a command fails, [check the data and output paths](guides/troubleshooting.md).

## Find your next task

- **Learn by example.** Follow the [interactive tutorials](notebooks/index.md)
  from the first track to [detector counts](notebooks/designing/06-detector-counts.ipynb).
- **Set up a study.** [Edit a profile](guides/configuration-cookbook.md),
  [choose a detector](guides/detector-observations.md) or browse the
  [how-to guides](guides/index.md).
- **[Browse the reference](reference/index.md).** Look up the
  [Python API](reference/python-api/index.md),
  [CLI commands](repo-design/cli/cli-reference.md),
  [configuration](reference/configuration/index.md) or
  [results and storage](reference/results/index.md).

## Models and evidence

Start with [how PyRITE works](physics/how-pyrite-works.md). The
[physical models](physics/index.md) explain how PyRITE treats emission in
crystals and amorphous solids, including parametric X-ray radiation (PXR)
and coherent bremsstrahlung (CBS).

**PyRITE is research software.** Before using a prediction, check
[model limits](physics/capabilities.md), [numerical convergence](physics/numerical-methods/index.md)
and the [validation status](validation/status-summary.md). Follow an individual
[claim to its evidence](validation/index.md#trace-a-claim).
When publishing, cite the [version you ran](project-readme.md#citing-pyrite)
and the relevant [scientific sources](references.md).

## Explore results in the browser

Switch between **1 mm bulk graphite** and a **29 nm film** to compare
spectra, then open **Transport** to rotate the electron tracks. The
saved PyRITE 0.15.2 example follows the setup of Zhai et al., Fig. 1c
{cite:p}`zhai2025`. Opening the demo downloads a Python runtime and
packages, which can take a minute. The 3D view requires WebGL. Without
it, use **Spectrum** or see the bulk graphite tracks in the preview below.

```{button-link} demo/index.html
:color: primary

Open the interactive demo
```

```{image} _static/demo/results-demo-preview.png
:alt: Open the interactive demo showing X-ray spectra and electron tracks in 1 mm of graphite
:target: demo/index.html
:width: 100%
```

## Contribute

See [development setup](repo-design/development-workspace.md) and the
[contributor documentation](development/index.md). Find the
[source and issues](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite)
and [license](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/blob/main/LICENSE.txt)
on GitHub.

```{toctree}
:maxdepth: 4
:hidden:

Getting Started <guides/getting-started>
Interactive Tutorials <notebooks/index>
How-to Guides <guides/index>
Physics <physics/index>
Validation <validation/index>
Reference <reference/index>
Development <development/index>
```
