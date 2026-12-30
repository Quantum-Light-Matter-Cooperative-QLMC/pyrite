# Physical Models

```{index} ! physics
```

[Follow a simulation from beam to detector](how-pyrite-works.md) to see
where each model enters. For a particular calculation, check the
[capability matrix](capabilities.md) for defaults and restrictions, then
[trace a claim to its evidence](../validation/index.md#trace-a-claim).
For the difference between a spectrum, a yield and a count, start with
[spectral observables](radiation-physics/spectral-observables.md).

```{toctree}
:hidden:

capabilities
```

(reference-pages)=
## Explore the models

```{toctree}
:maxdepth: 1

how-pyrite-works
atomic-physics/index
beam-transport/index
radiation-physics/index
geometry/index
detectors/index
materials/index
numerical-methods/index
```

## Model at a glance

### Beam and electron transport

The [beam](beam-transport/beam-phase-space.md) specifies position, direction,
energy and arrival time at the target. Upstream beamline dynamics and
space charge are outside this model. Follow [one electron](beam-transport/electron-transport.md)
between elastic collisions and material boundaries. [Elastic scattering](beam-transport/elastic-scattering.md)
changes the direction, while [stopping power](beam-transport/stopping-power.md)
describes mean energy loss. The [inelastic model](beam-transport/inelastic-scattering-events.md)
explains when PyRITE samples individual shell collisions and when it uses
continuous loss. Secondary tracking is optional.

### Crystal and coherent emission

[Crystal structure](materials/crystal-structure.md) and the
[structure factor](materials/structure-factor.md) determine which reflections
can contribute. [Reflection selection](materials/reflection-selection.md)
sets the calculation's scope. [Mosaicity](materials/crystal-mosaicity.md)
describes the spread of crystal orientations.

For each reflection, the amplitudes of [parametric X-ray radiation and
coherent bremsstrahlung](radiation-physics/coherent-radiation.md) interfere.
The kinematic model excludes dynamical diffraction. Separate flights and
electrons normally add as intensities. See [phase tracking](radiation-physics/coherent-emission.md)
and the [temporal intensity profile](radiation-physics/temporal-intensity-profile.md)
for other observables. Experimental planar and axial channeling runs have
separate [admission rules](../reference/quantum-api.md#admission-and-the-unadmitted-opt-in).

### Incoherent emission

- **Continuum.** The default [bremsstrahlung model](radiation-physics/bremsstrahlung.md)
  requires direction-resolved BremsLib tables. A campaign stops if a required
  table is missing. [Explicit fallback](../guides/physics-fallbacks.md)
  changes the model and the saved run identity. The coupled mode accounts for
  [hard photon emission](radiation-physics/hard-bremsstrahlung-events.md)
  during electron transport.
- **Characteristic lines.** By default, EEDL supplies electron-impact
  ionization cross sections. EADL supplies the radiative and nonradiative
  transitions in the [vacancy cascade](radiation-physics/characteristic-radiation.md#relaxation-cascade).
  See the [measured line comparisons](../validation/radiation-physics/characteristic-radiation.md#cascade-and-measured-line-comparisons)
  for the tests and their limits.

### Photon and detector transport

[Photon escape and dispersion](radiation-physics/photon-escape-and-dispersion.md)
explain attenuation along straight rays and shifts in line resonance.
For planar interfaces, check the [transition radiation model and omission
criteria](radiation-physics/transition-radiation.md) or
[compare TR and CTR](../guides/transition-radiation-demo.md).

To turn an emitted spectrum into a detector prediction, distinguish
[angular acceptance](detectors/detector-solid-angle.md) from
[efficiency and energy redistribution](detectors/detector-response.md).
The [detector tutorial](../notebooks/designing/06-detector-counts.ipynb)
shows how those choices affect pixel counts.
