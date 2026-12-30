# Python API reference

```{index} ! Python API, ! API
```

Look up {py:func}`pyrite.simulate`, {py:class}`pyrite.Scene` or
{py:class}`pyrite.Result`, or choose a topic below. Each topic links to
generated signatures, docstrings and source code.

For runnable examples, [build one scene](../python-scene-recipes.md#run-one-scene-in-memory)
or [plot a first spectrum](../../notebooks/fundamentals/01-first-spectrum.ipynb).
The [API policy](../../development/api-policy.md) describes compatibility.
Check [model limits](../../physics/capabilities.md) and
[validation status](../../validation/status-summary.md) separately.

| Reference | Purpose |
| --- | --- |
| [Core simulation](core.md) | Scene construction and simulation entry points |
| [Beams and particle distributions](beams.md) | Spots, bunch timing and imported particles |
| [Geometry and targets](geometry.md) | Slabs, stacks, bodies, cuts and filters |
| [Scientific calculators](calculators.md) | Deterministic calculations, numeric units and Pint pairs |
| [Materials and crystallography](materials.md) | Catalogs, authoring and material response |
| [Detectors and response](detectors.md) | Acceptance, pixel geometry and response |
| [Observations and acquisitions](observations.md) | Measurement requests and acquisition |
| [Physics and numerical configuration](config.md) | Models, sampling and integration controls |
| [Results and analysis](results.md) | Spectra, counts, provenance and reductions |
| [Quantum and channeling](quantum.md) | Portable settings and bounded solver diagnostics |
| [Electron transport](transport.md) | Trajectory simulation and saved-capture reductions |
| [Radiation sources](radiation.md) | Source spectra, units and normalization |
| [Experimental and provisional interfaces](experimental.md) | Provisional optimization, photon and optical interfaces |
| [Execution and scheduling](execution.md) | Executors and scheduling policies |
| [Remote compute targets](remote.md) | Experimental SSH/SLURM submission and job handles |
| [Units and quantities](units.md) | Pint and canonical units |
| [Persistence and storage](storage.md) | `pyrite.storage` |
| [Compatibility](compatibility.md) | Root aliases and migration paths |

```{toctree}
:hidden:

core
beams
geometry
materials
calculators
detectors
observations
config
results
quantum
transport
radiation
experimental
execution
remote
units
storage
compatibility
Legacy section links <../../api>
```

See [legacy section links](../../api.md) for the earlier reference layout.

## Supplementary reference contracts

```{toctree}
:maxdepth: 1

../quantum-api
../experimental-api
../directional-sources
../gdf-beams
```
