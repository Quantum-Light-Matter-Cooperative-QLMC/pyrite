# Designing simulations

Start from a [single spectrum](../fundamentals/01-first-spectrum.ipynb).
Choose the question you want to answer, then vary one part of the setup.

## Where do particles travel?

Separate beam phase space, target geometry and crystal orientation.
Then trace a ray through two drilled plates or follow photons in an
imported STL or STEP model.

```{toctree}
:maxdepth: 1

04-beams-crystals-target-geometry
04a-aligning-3d-apertures
04b-cad-photon-transport
```

## What reaches the detector?

Explore emission by direction before adding the detector. Compare
expected and acquired pixel counts, then check whether an X-ray line
stands out against background after filtering and detector response.

```{toctree}
:maxdepth: 1

05-angular-radiation-distributions
06-detector-counts
15-pxr-signal-background
```

## How many histories and cases do you need?

Check statistical variation before interpreting a trend. Map the response
to two parameters in memory, then save a longer study and resume it.

```{toctree}
:maxdepth: 1

07-sampling-convergence-performance
08-parameter-sweeps
18-persisted-parameter-studies
```

For more [specialized workflows](../specialized/index.md), choose a
particular source, radiation model or compute backend.
