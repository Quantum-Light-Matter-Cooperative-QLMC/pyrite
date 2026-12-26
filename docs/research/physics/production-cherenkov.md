# Production Cherenkov integration contract

Proposed production boundary for [#692](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/692).
The implementation checklist and stage acceptance live in that issue. This
page defines the physical and data contracts to test before enabling a public
selector. Production Cherenkov transport, escape and observations are not yet
implemented. The [bulk Frank–Tamm source](../../physics/radiation-physics/cherenkov-radiation.md)
remains an internal homogeneous-medium diagnostic.

## Supported first geometry

Start with one homogeneous, isotropic, nonmagnetic weak-loss dielectric
rectangular slab, vacuum on both flat faces, and explicit thickness, width,
height and pose. The dielectric is a separate, explicit response associated
with that medium. A composition or material name cannot infer optical data.
The charged-particle transport material must describe the same physical
sample; a crystalline quartz transport description cannot silently stand in
for isotropic fused silica.

Electron and positron histories may change speed and direction inside the
slab. First support downstream finite scalar apertures and planar observation
cells in vacuum. The current coherent scorer assumes infinite transverse
extent. No finite width, height or beam clearance is qualified. A track
that crosses both faces well inside the edges can excite guided fields and
repeated reflections that later reach a sidewall. The perfect-conductor
screen reference cannot establish a dielectric edge bound.
Grooves, coatings, multilayers, anisotropy, resonant/strong-loss media, focusing
optics and secondary optical cascades remain outside this boundary.

Sum amplitudes coherently within a passage and intensities across independent
histories. Use deterministic quadrature without consuming transport random
draws. Photon counting noise belongs to a later observation operation.

## Source, escape and instrument are different observables

| Quantity | Normalization and meaning |
| --- | --- |
| `cherenkov_internal` | photons/(incident primary eV), integrated over the entire emission cone and in-material paths |
| `optical_joint` (downstream) | photons/(incident primary eV), after absorption and flat-face boundary propagation, before detector acceptance |
| Collected | photons/(incident primary eV), integrated over an explicitly finite aperture or planar cell |
| `optical_detected` | calibrated photoelectrons/counts, or energy/readout per pulse according to the explicitly selected detector model |

Each quantity retains its own photon-energy coordinates and records whether
values are node densities or bin integrals. Preserve polarization until the
last polarization-dependent boundary or detector factor. Optical attenuation
is derived from the explicit optical response; atomic attenuation and X-ray QE
cannot be substituted. Calibration/support must cover the whole requested
band, including integration intervals, even where the source happens to be zero.

A delta cone has no finite pointwise angular density. Existing scalar and
directional per-steradian spectra cannot receive a cone by sampling a single
direction or inserting an arbitrary angular width. Use finite angular cells
or physical aperture-integrated observations, with their own units and
identity. An average per steradian, if offered, must name and retain the
solid angle used in that average. Reapplying acceptance to collected photons
would count it twice.

Track normalization uses the original incident-primary denominator, including
zero-yield primaries. Secondary electron/positron contributions keep their
parent-history weights; the number of emitted tracks is not a replacement
denominator. A physical pulse population multiplies this expectation once;
there is no coherent population-square factor.

## Internal source and comparison rays

Reuse the anchored Frank–Tamm equation for the internal bulk source. Integrate
actual in-material arclength and instantaneous speed/direction, splitting at
medium changes and resolving dispersive threshold crossings. Never use slab
thickness as path length for an oblique or scattered track. Flight/substep
representations must not count the same passage twice. Resolve both numerical
segmentation convergence and errors in the underlying transported path.

[Geant4's Cherenkov reference](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/xray_production/cerenkov.html)
provides an independent bulk-yield comparison. It cannot alone validate the
finite-boundary field or the local-source approximation in this geometry.

The delta-cone bulk limit is not a uniformly local approximation at a boundary.
A wavelength-to-thickness ratio alone does not establish its accuracy at the
Cherenkov pole. Establish a quantitative validity envelope by comparing
integrated finite-acceptance predictions against an independent finite-track,
finite-slab electromagnetic reference. Vary thickness, energy, track angle,
acceptance and speed near threshold. Record numerical convergence separately
from physical-model discrepancy. A production gate must refuse outside that
envelope; neither a free user assertion nor discarding an arbitrary layer near
each face establishes the missing boundary contribution.

Track-scored optical radiation is initially a perturbative tally. Integrate
its emitted energy over the declared full source band and compare against the
charged-history energy budget before detector loss. Specify and validate the
maximum neglected feedback, along with single-photon recoil validity. An
accepted detector may see little energy while the total emitted energy is
large; collected energy cannot justify neglecting feedback. Refuse unsupported
feedback regimes rather than subtracting an unvalidated mean loss.

## Joint field and the 5% study target

The [joint field](../../validation/radiation-physics/cherenkov-joint-slab-field.md)
retains both vacuum legs, velocity changes, polarization, complex propagation
and repeated reflections. First-pass rays are a comparison tool only. Their
photon partition cannot normalize the joint field, which can radiate below
the bulk threshold.

For resolved positive reference yields compare the absolute difference in
accepted photons divided by the matched reference yield. Use the same
histories, band and aperture. Report sampling spread and refinement changes
separately. The 5% target applies to the combined prediction. Agreement
between two solvers with the same omissions cannot certify that target.

For one seed-29 primary at 230 keV in 25 µm silica, the 2 eV rectangle
spanning 4–24 µm in x and ±20 µm in y, 12 µm beyond the exit, collects
0.015489 photons/eV with the 256-node joint calculation and 0.015450 with
the 576-node reciprocal calculation. Both propagate only outgoing modes
with the same FFT. The 384-to-576 refinement changes the latter by less
than 0.05%. Replacing the rectangle by its solid angle at the exit origin
returns only 54.54% of the plane result. Refuse this far-field shortcut
there. One history gives no sampling uncertainty estimate. Neither
calculation bounds evanescent or particle-bound fields.

A finite-slab qualification needs a reference with dielectric sidewalls,
matched passage and acceptance, and convergence in lateral dimensions and
detector distance. Keep finite geometries disabled until those residuals
fit within the error allowance. The 4 mm transport width in the benchmark
has no effect on the optical boundary conditions.

### Finite disk comparison

The [axisymmetric Maxwell reference](../../validation/radiation-physics/cherenkov-finite-disk.md)
resolves a circular rim and both flat faces. It subtracts the uniform vacuum
charge field before computing signed axial flux through an annulus.
This flux can include evanescent interference. It has no detector calibration.

Run `python -m checks.cherenkov_joint_692 --disk` in the remote default
environment with one BLAS thread. At 2 eV, a straight axial electron at
$0.8c$ crosses a lossless film one vacuum wavelength thick with index
1.46. The aperture spans radii 0.5 to 2 wavelengths, at distances 1 and 2
wavelengths from the exit. Hold this aperture fixed as the disk radius
changes. Compare three calculations on each plane.

- The propagating reference uses the complete reciprocal field. Its
  complex amplitudes are checked against the joint scorer.
- The Maxwell control (`radius_wavelengths=null`) continues the film
  through the radial absorber. Its difference from the propagating result
  includes omitted near fields and numerical error.
- Disks of radius 1, 2, 4 and 8 wavelengths include fields from the rim.
  Compare each with the control after refining the mesh and varying the
  absorbing layer. Compare directly with the propagating reference for
  the combined discrepancy.

These comparisons isolate one normal passage. They give no rectangular
clearance rule or broadband guarantee for transported trajectories.

## TR combination policy

The [current integral](../../validation/radiation-physics/cherenkov-joint-slab-field.md)
already includes the planar interfaces. Reject history, bunch and two-beam
TR before transport and at replay, even with different grids. Two-beam
scoring can also place a signed correction in the line spectrum. Removing
only the standalone TR array cannot undo it.

Count the full outgoing joint signal once. Keep its own grid outside
`LINE_COMPONENT_KEYS`. Internal Frank–Tamm yield, aperture projections and
detector counts add nothing to the radiated-energy total. Require disjoint
physical support for continuum bremsstrahlung (including external data),
PXR/CBS, channeling and characteristic lines. Require uncoupled radiative
transport pending separation of soft bremsstrahlung losses from the
velocity-change field. Reject unresolved supports.

The private accounting checks screen each passage before averaging. Sum
full-band upstream and downstream outward energy over the complete faces
in eV. Add a conservative bound on the remaining lateral, stored and
dissipated energy and numerical error for the feedback check only. An
aperture yield cannot supply the full-face terms. The private scorer integrates both
faces of an infinite film. For an explicitly lossless infinite film, the
[analytic envelope](../../validation/radiation-physics/cherenkov-film-feedback.md)
bounds the complete in-band energy including guided modes without numerical
face integrals. The [finite disk study](../../validation/radiation-physics/cherenkov-bent-disk.md)
measures the effect of a rim on six transported paths. Its integrated
dispersive energy estimates have no certified remainder.
For a separate [constant-index disk](../../validation/radiation-physics/cherenkov-disk-feedback.md),
a 4.60 eV continuum ceiling covers both vacuum legs and all escape channels
at 1.5–3 eV. It requires 1 µm thickness, 1.92 µm rim clearance, a constant
lossless index of 1.45–1.47 and restricted speeds and directions. The
ceiling replaces the numerical energy sum. It gives no bound on the error
in a detector window. Missing bounds fail the check. The provisional screens reuse
the internal study limits of 1% of continuous loss and photon energy at
most 0.1% of the minimum passage kinetic energy. Passing them alone gives
no production accuracy guarantee. These checks have no public selector.

The [point-charge heating integral](../../validation/radiation-physics/cherenkov-finite-disk.md#why-local-loss-does-not-bound-total-heating)
diverges logarithmically for positive local dielectric loss, however small.
A grid cutoff would make a heating estimate depend on the mesh. To account
for total loss, specify a microscopic response or a physical separation
between energy already included in charged stopping and additional optical
loss. In an explicitly lossless model the local heating term vanishes,
but guided propagation and lateral scattering remain.

## Energy through both faces

For upstream collection, reflect the observation geometry about the
midplane. The outward axial direction changes sign. The transverse
directions, particle clock and order of integration stay fixed. Keep the
same s axis and choose p with positive tangential projection. On the
observed side the reciprocal vacuum field contains incident and reflected
waves. On the opposite side it contains the transmitted wave. A particle
that returns through the entrance samples the same half-space on both
exterior legs, with opposite endpoint signs.

For each face, sum the squared s and p amplitudes, multiply by photon
energy and integrate over the full band and the outward hemisphere.
The private scorer uses trapezoids in eV, Gauss–Legendre integration in
the outward direction cosine and uniform azimuths. The [independent derivation](../../validation/radiation-physics/cherenkov-joint-face-energy.md)
covers propagating modes. The [accounting review](../../validation/radiation-physics/cherenkov-tr-component-accounting.md)
assumes complete source supports and an independent bound on the remaining
energy. The following checks exercise the face integrals.

- For a 250 nm film with complex index 1.46 + 0.00001i, a straight electron
  at 0.92 times the speed of light and transverse direction cosine 0.28
  gives 0.00596551 eV downstream and 0.00052143 eV upstream over 1.4–3.2 eV
  (33 energies, 48 polar and 64 azimuthal nodes). A separate planar-stack
  calculation using 64 nodes each in energy, polar angle and azimuth
  gives 0.00596514 and 0.00052145 eV respectively.
- For one 230 keV primary in 1 µm of silica (seed 11, four rows), the
  1.5–3 eV study gives 0.00628180 eV downstream and 0.00025712 eV upstream
  at 65 energies, 64 polar and 64 azimuthal nodes and four clock cells per
  row. The two faces together account for about 0.00135% of the 485.4 eV
  continuous loss on this history. No bound on total feedback follows
  from this ratio. A transparent film can still retain guided radiation.

The [finite-rim comparison](../../validation/radiation-physics/cherenkov-joint-face-energy.md#hemisphere-comparison-with-a-finite-rim)
on six constant-index paths found 1.94% fewer downstream photons and
60.91% fewer upstream photons in the infinite-film approximation.
Counting guided energy once in the film brought total energy within
0.021% of the disk. Keep this energy comparison separate from predicted
hemisphere yields and from finite detector windows.

## CPU and GPU scoring design

Run `pixi run --locked python -m checks.cherenkov_joint_692` for the warm
CPU baseline. The first of four seed-29 histories has 94 rows. At 2 eV
and two cells per row the 33 and 65 node square grids give 0.07523 and
0.07677 photons/eV over slopes ±2. On an i7-13620H with NumPy 2.5.5,
median times were 42 and 123 ms. Doubling cells at 65 nodes took 240 ms
and changed the yield by less than 0.001%. Three energies took 360 ms.
Peak traced allocations grew from 0.75 to 2.85 MB with angular refinement.
The field routine used 104 ms exclusive of its helpers in a 124 ms profile.

Keep the CPU calculation as the FP64 reference. Stream energies and tile
directions so temporary storage scales with tile size. For CUDA, test one
thread per history, energy and direction with a coherent ordered loop over
cells and both polarizations in registers. Reduce independent histories
after squaring, or after plane propagation for finite apertures. Compare
complex amplitudes and integrated flux on identical rows before accepting
a speedup. Device throughput and transfer costs remain unmeasured.

## Identity and portable response records

Every selected medium needs explicit photon bands, optical data, source
provenance, convention, interpolation rule and response digest. Geometry,
component model, local-validity policy, reflection mode, source normalization,
grid semantics and observation calibration also participate in their owning
case/result/observation identities. Disabled defaults must preserve existing
numerical behavior and case identities.

{source}`src/pyrite/materials/optical.py::OpticalResponse.to_record` and
{source}`src/pyrite/materials/optical.py::OpticalResponse.from_record` provide
a provisional self-contained `pyrite.optical-response-v1` JSON record. Each
segment stores energy nodes in eV and separate real/imaginary relative
permittivity columns. Its endpoints define one closed supported band; gaps
remain gaps. Metadata and arrays retain the existing response digest.
Restoration validates schema, interpolation policy, metadata, passivity,
support and content digest without fetching source URLs or reading catalog
files. The digest detects stale/corrupt content, not malicious replacement
of both data and digest. This is a response record, not a production Case or
checkpoint schema.

### Fused-silica reference input

{source}`src/pyrite/materials/optical.py::fused_silica_franta_response` supplies
the pinned CC0 [Franta complex-index record](https://github.com/polyanskiy/refractiveindex.info-database/blob/c5c2f188e848453def5970e347399d653df2ffc2/database/data/main/SiO2/nk/Franta.yml)
(SHA-256 `89e3065c48040e9347fb8707371d5528ab45ff4e05be5fd6644658b588ce458e`).
The source describes a fitted fused-silica plate, 0.405 mm thick, at room
temperature without a numeric temperature. It combines measurements and
published optical data; the reference is
[Franta et al., Proc. SPIE 9890, 989014 (2016)](https://doi.org/10.1117/12.2227580).
Its tabulated extinction is retained, including tiny and zero fitted values;
these are not measured absorption bounds. The broad table also includes
absorbing regimes and is not wholly a valid weak-loss Cherenkov band.

The existing scalar index conversion and linear-epsilon interpolation apply.
`OpticalResponse.require_band(lower_eV, upper_eV)` checks an entire closed
interval inside one supported segment, including its endpoints. Checking only
grid nodes would permit integration across a gap. Coverage alone establishes
neither weak loss nor source/escape/detector validity. For example:

```python
from pyrite.materials.optical import fused_silica_franta_response

response = fused_silica_franta_response()
response.require_band(1.5, 3.0)  # response coverage only, energies in eV
portable_response = response.to_record()
```

This is a portable reference input, not a production configuration.

### Per-medium binding

{source}`src/pyrite/materials/optical_media.py::CherenkovMedium` binds one
response to the amorphous catalog medium that the charged transport uses for
the same sample, plus one explicit closed photon band in eV. There is no
default band. Construction fails closed when:

- the band crosses unsupported response data or a gap;
- the loss tangent `Im ε / Re ε` exceeds `max_loss_tangent` (default `1e-3`)
  at either band endpoint or at any response node inside the band, or
  `Re ε <= 0`;
- the transport key is a crystal or catalog material, or is not a catalog
  medium, so crystalline quartz cannot stand in for fused silica;
- the transport composition's mass density differs from the declared sample
  density by more than 1 %.

`absorption_basis` makes absorption provenance explicit.
`"tabulated-extinction"` uses the response's own imaginary part.
`"assumed-lossless"` is accepted only for index-only data with `Im ε = 0`
across the band, and records zero absorption as an assumption. Its
`require_photon_band` and `require_detector_support` methods reject source or
escape intervals outside the bound band, and detector calibrations that do not
cover the whole band. A zero source in part of the band does not waive
detector coverage. The `pyrite.cherenkov-medium-v1` record embeds the response
record, transport composition, density provenance, band and policies. Its
digest detects drift in any of them.

{source}`src/pyrite/materials/optical_media.py::fused_silica_cherenkov_medium`
binds the Franta response to catalog `sio2`. That is stoichiometric SiO2 at
2.20 g/cm³, the nominal amorphous fused-silica density; Franta states no
density. In 1.5–6 eV the tabulated loss tangent is below `1e-7`. Above about
8 eV it exceeds `1e-3`, so the binding refuses such a band. The fitted
extinction remains a fit, not a measured absorption bound:

```python
from pyrite.materials.optical_media import fused_silica_cherenkov_medium

medium = fused_silica_cherenkov_medium((1.5, 3.5))  # eV, explicit band
medium.require_detector_support(detector)  # calibration must span 1.5-3.5 eV
record = medium.to_record()
```

These are input contracts. They enable no production scorer, and the binding
validates no new production physics claim.

## Integration owners and evidence boundary

Paths below are relative to `src/pyrite/`. They identify current seams, not
existing Cherenkov support.

| Concern | Existing owners and required extension |
| --- | --- |
| Public selection and grids | `_numerics.py::Physics`, `energy_grid/component_support.py`: opt-in configuration and an independent supported optical grid; retain the shared X-ray floor |
| Response | `materials/optical.py`: serializable per-medium response and pinned transparent reference; existing Au data are not that radiator |
| Case lowering/identity | `montecarlo/case.py`, `campaign/transition_cases.py`, `campaign/identity_options.py`: validate supported combinations, record optical inputs and model pins; follow the existing optional-component seam |
| Track scoring | `montecarlo/spectrum/cherenkov.py`, `montecarlo/runner/emission.py`, `montecarlo/runner/transition_emission.py`: use one retained transport, explicit history populations and a separate source/escape scorer |
| Angular observations | `montecarlo/runner/directions.py`, `montecarlo/runner/directional_source.py`, `results/spatial.py`, `results/directional.py`: finite acceptance and cone-compatible units, not a pointwise cone density |
| Component results | `_spectral_components.py`, `results/model.py`, `results/radiation.py`: distinct optical component/grid; never append it blindly to line-grid additive keys |
| Optical detector | `detectors/optical_energy.py`, `observations/plan.py`, `observations/store.py`, `instrument/`: calibrated response after collected photons; preserve response identity and prohibit X-ray fallback |
| Stored/replayed runs | `checkpoints/_result_v2.py`, `checkpoints/trajectory_scoring.py`, `montecarlo/trajectories.py`, `checkpoints/recompute.py`: store all scorer inputs and reject captures missing required path/population information |
| Campaign/remote/backend | `campaign/`, `runs/`, `cli/`, `remote/transport.py`, CPU/CUDA transport and scoring: one resolved case contract, portable data records, device-resident scoring and real-hardware evidence |

### Transported-track source (stage 2)

{source}`src/pyrite/montecarlo/spectrum/cherenkov_tracks.py::cherenkov_track_source`
integrates the Frank–Tamm law along the midpoint rows of one transport layer
bound to a `CherenkovMedium`. Kinetic energy is taken linear in path length
within each row, and the dispersive threshold is resolved exactly. The
result is the internal source in photons/(eV incident primary); see
[integration along transported tracks](../../physics/radiation-physics/cherenkov-radiation.md#integration-along-transported-tracks).
Stored rows supply everything the source needs: start point, constant
direction, length, continuous-loss endpoints, layer, primary history, track,
generation, and (through `secondary_tracks.launch_kind`) the charge. Frozen,
grooved and channeling-zone rows are refused. Rows are analog, and transport
carries no statistical weights. The source adds no transport random draws,
and identical rows give identical results in any order or batching. It is
not yet wired into a case, campaign, checkpoint or replay path. Its claim,
`cherenkov-track-integration`, is anchored: a fresh-context review
rederived it, and the Geant4 slowing-electron comparison
(`checks/cherenkov_geant4`, `silica_e_stop`) agrees on identical steps
within 0.13 %. That validates the internal source only. The selector, escape
and observations remain open.

### First-pass slab optics (stage 3)

The internal first-pass operator propagates a prescribed local bulk cone to a
flat face. It checks the entire cone for sidewall hits before sampling
azimuth, tracks loss and retained reflection, and can test rays against a
finite downstream rectangle. An internal CPU scorer integrates these
outcomes over midpoint transport rows and reports source, first-pass loss,
escape and uncalibrated aperture counts per incident primary. The validation
record documents the numerical refinement and the matched native-history
comparison.

[Finite-slab comparisons](../../validation/radiation-physics/cherenkov-optical-escape.md)
show that formation error depends on the aperture as well as the slab
thickness. In a published normal-incidence aerogel example, a 1 mm slab
agrees within 0.8% over the forward hemisphere. At 600 nm, a matched
annulus with a 2 mrad polar half-width gives an 11% excess with the local
source. The published inclined case still differs by 8.2% over the
hemisphere. A production gate requires a validity envelope covering the
intended transport and observation geometry and fresh-context verification.

Live, batched, directional and replay paths must call the same scorer.
Replay must refuse captures missing the required path and population fields
identified in stage 2. CPU/CUDA parity requires identical stored rows as well
as a bounded native production smoke. Existing optical/TR hardware evidence
does not establish Cherenkov parity. Human sign-off is tracked in #277.
