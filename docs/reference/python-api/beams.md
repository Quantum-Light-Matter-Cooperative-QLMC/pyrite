# Beams and particle distributions

Describe incident beams, particle distributions, and bunch-front tilt. The public `pyrite.beams` interface preserves the established object identities.

The entries below use generated docstrings, signatures, and source links. API support and scientific validation are separate contracts.

## Beam descriptions

Use `pyrite.beams.Beam` with these transverse and longitudinal descriptions. Its existing generated page is linked from [core simulation](core.md).

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.beams.TransverseSpot
   pyrite.beams.BunchFrontTilt
   pyrite.beams.PointSpot
   pyrite.beams.PointBunch
   pyrite.beams.LongitudinalDistribution
   pyrite.beams.Offsets
   pyrite.beams.GdfSource
```

(openpmd-beams)=
## Import an accelerator bunch

Install `pyrite-mc[openpmd]` for the [BeamPhysics particle format](https://christophermayes.github.io/openPMD-beamphysics/api/particles/).
When a beamline model returns a `beamphysics.ParticleGroup`, pass that
object directly. To reuse a saved bunch, load its BeamPhysics HDF5 file.

```python
from pyrite import Beam

# The target origin in this example is 0.1 m along the input lab z axis.
beam = Beam.from_particle_group(particles, z_origin_m=0.1, rep_rate_hz=1e6)
saved = Beam.from_openpmd("beam.h5", z_origin_m=0.1, rep_rate_hz=1e6)
```

Use either beam in [a scalar simulation](../python-scene-recipes.md#run-one-scene-in-memory).
For a file with multiple particle groups, add e.g.
`group="/particles/screen_1/electron"` to select one. The reader expects
explicit status and weight records, SI conversion factors and compatible unit
dimensions. It applies position and momentum offsets and retains relative
timing across time offsets. General particle-in-cell series are outside this
interface.

Check the input before transporting it.

- Supply lab coordinates aligned with PyRITE. The target tilt is applied
  during entrance projection. There is no automatic centering or tracking
  through upstream optics.
- Only live electrons (`status == 1`) enter the distribution. They must
  share one time or one z coordinate. If both vary, first obtain a
  simultaneous snapshot or a screen from the upstream model.
- With the default `source_charge`, a retained 1 pC at 1 MHz gives 1 µA.
  Set the **repetition rate** explicitly for your experiment. The
  ParticleGroup current over the bunch duration is a different quantity.
  To supply your own charge, pass `normalization="pyrite_current"` and
  `bunch_charge_pc=...`. Both modes sample whole rows in proportion to
  their weights without a second multiplier.
- Both factories snapshot the selected data in memory. Reload after editing
  a file or particle group. Saved trajectories record a compact source
  digest and selection. They can be rescored without the original beam.
  Supply the original beam to rebind a scene or launch a new transport.

The first release supports local simulation without an explicit executor,
fixed history counts, flat entrances and incoherent emission, within the usual
[transport energy limits](../../physics/capabilities.md#beam-energy-validity).
See the [injection derivation](../../validation/beam-transport/openpmd-beam-injection.md)
and the separate [native GPT/GDF workflow](../../guides/gpt-gdf-beams.md).

## Advanced saved diagnostics

Use the advanced-stable domain alias below. The existing concrete path remains a supported same-object alias; other beam-metrics leaf exports are not promoted.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.beams.capture_beam_metrics
```


## Compatibility spellings

`Spot` is the supported compatibility alias for `TransverseSpot`.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :template: autosummary/public-alias.rst
   :nosignatures:

   pyrite.beams.Spot
```

## Transverse spot dimensions with units

`TransverseSpot` (or `Spot`) accepts explicit, keyword-only Pint lengths as
`fwhm_x` and `fwhm_y`, or the existing numeric `fwhm_x_mm` and `fwhm_y_mm`
fields. The spellings for *each axis* are mutually exclusive. A missing y
width means the spot is round; `fwhm_y` reads the effective width even when
the numeric `fwhm_y_mm` field is `None`.

```python
from pyrite.beams import Spot
from pyrite.units import Q_

spot = Spot(fwhm_x=Q_(200, "micrometer"))  # round: 0.2 mm on both axes
x_um = spot.fwhm_x.to("micrometer")
y_um = spot.fwhm_y.to("micrometer")
wider = spot.with_fwhm_x(Q_(0.3, "mm"))  # stays round
elliptical = spot.with_fwhm_y(Q_(400, "micrometer"))
round_again = elliptical.with_fwhm_y(None)
```

Read-back returns fresh quantities in mm. Semantic inputs require positive,
finite scalar lengths; bare numbers and dimensionally incompatible quantities
are refused. Legacy positional construction, `Spot` identity, numeric
`dataclasses.replace`, beam lowering and saved specifications do not change.
`dataclasses.replace(spot, fwhm_x=...)` is **not** supported because numeric
fields are forwarded; use `with_fwhm_x` / `with_fwhm_y` instead.

## Electron bunch-front tilt

`BunchFrontTilt` adds a position-dependent arrival time without rotating the
beam. A front parallel to the target entrance face need not phase-match
radiation in the observation direction. `Scene.phase_matched_bunch_front_tilt`
returns a front for one explicit reflection and direction on a flat single slab.
See [front timing, supported sources and examples](../../reference/python-scene-recipes.md#tilt-the-bunch-front-and-crystal-cut).

## Bunch timing with units

Construct `LongitudinalDistribution("gaussian", rms_duration=quantity)` (or
`envelope_rms=quantity`) with a finite positive scalar time quantity; add
`shape="uniform"` for a flat top of the same RMS. Construct `Offsets(arrival_offsets=quantity)` with a nonempty
one-dimensional time array; signed offsets and zero are valid.

```python
from dataclasses import replace

from pyrite.beams import LongitudinalDistribution, Offsets
from pyrite.units import Q_

bunch = LongitudinalDistribution("gaussian", rms_duration=Q_(0.25, "ps"))
duration_ps = bunch.rms_duration.to("ps")
longer = replace(bunch, envelope_rms_fs=500.0)
timed = Offsets(arrival_offsets=Q_([-125, 0, 250], "fs"))
offsets_ps = timed.arrival_offsets.to("ps")
retimed = timed.with_arrival_offsets(Q_([-250, 0, 500], "fs"))
```

Read-back uses the shared Pint registry and canonical fs; offset magnitudes
are fresh arrays. The legacy `envelope_rms_fs` and `offsets_fs` fields, positional
constructors and `shape` labels remain supported. Passing both numeric and
semantic spellings raises `TypeError`, including with equivalent values.
`dataclasses.replace` and nested numeric sweep paths continue to use the
numeric field names; use the methods above for quantity-aware replacement.
For a beam, replace its `longitudinal` descriptor with the new timing object.

Beam lowering and saved records contain numeric fs values. Reading quantities
after loading neither samples arrival times nor changes RNG state. See the
[timing boundary contract](../../repo-design/physical-units.md#bunch-timing-quantity-interfaces)
for shapes, representability, replacement and compatibility.

## Repetition rate and bunch charge with units

`Beam(repetition_rate=..., bunch_charge=...)` accepts finite, nonnegative
scalar frequency and charge quantities. They set the same flux normalization
as `rep_rate_hz` / `bunch_charge_pc`.

```python
from pyrite.beams import Beam, PointBunch, Spot
from pyrite.units import Q_

beam = Beam(
    60,
    transverse=Spot(),
    longitudinal=PointBunch(),
    repetition_rate=Q_(5, "kHz"),
    bunch_charge=Q_(2, "pC"),
)
rate_khz = beam.repetition_rate.to("kHz")
brighter = beam.with_bunch_charge(Q_(0.5, "nC"))
```

Read-back returns fresh quantities in Hz and pC. Bare numbers, strings,
arrays and incompatible dimensions are refused on the semantic spellings;
passing a numeric and a semantic spelling together raises `TypeError`. The
numeric fields, positional calls, `BeamSpec` lowering and saved cases are
unchanged. Sweep and optimization paths `beam.repetition_rate` and
`beam.bunch_charge` take quantities through `with_repetition_rate` /
`with_bunch_charge`.

## Saved beam diagnostics

| Entry | Owner / status | Scientific contract and effects |
| --- | --- | --- |
| `capture_beam_metrics` | Beam diagnostics, advanced-stable | Reads a bounded deterministic prefix of stored initial particles (including missed entries); returns beam metrics plus sampled/available counts. Metric field units follow `BeamMetrics`; invalid prefix limits or missing artifact data raise. No new transport. |

The original campaign import and {py:func}`pyrite.beams.capture_beam_metrics`
refer to the same function.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.campaign.beam_metrics.capture_beam_metrics
```
