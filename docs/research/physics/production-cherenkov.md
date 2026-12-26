# Production Cherenkov integration contract

The experimental [silica disk workflow](../../guides/cherenkov-observation.md)
uses one transport for a bulk diagnostic, a coherent downstream estimate
and a calibrated pulse. `Physics.cherenkov` defaults to `None`. The
[validation record](../../validation/radiation-physics/cherenkov-bent-disk.md#production-elsepa-crossings)
defines the scope of the detector prediction.

## Supported first geometry

The radiator is a homogeneous, isotropic, nonmagnetic disk of amorphous
`sio2` in vacuum. The optical calculation uses a **lossless nondispersive
model**, $n=1.46$ over 1.5–3 eV. Its two flat faces are 1 µm apart and
the radius is 2 µm. The transport material has density 2.20 g/cm³. A
4 × 4 µm square encloses the disk for charged transport. The path screen
ensures every scored segment lies inside the actual material.

| Input | Admitted values |
| --- | --- |
| Beam | 175 or 230 keV primary electrons, centered point source at normal incidence, fixed sampling |
| Path | Forward through both faces, continuous energy loss and midpoint rows, $1.37\le c/v\le1.52$ throughout |
| Lateral limits | Magnitude of transverse direction cosine ≤ 0.30 and radius ≤ 0.20 µm at both endpoints of every row |
| Window | $x\in[0.25,2.25]$ µm and $y\in[-2,2]$ µm at 1 or 2 µm beyond the exit |
| Detector | Scalar request or the matching unpixelated plane with no intervening filter, assembly or X-ray response |
| Calibration | Isolated-pulse energy detector with whole-band absorptance, gain in V/J and optional noise and saturation. In-band breakpoints must be among the 33 nodes. |

Here $c$ is the vacuum speed of light and $v$ the instantaneous primary
speed. The lateral limits give at least 1.80 µm clearance. A missing,
grazing, returning or unqualified passage fails the run before results
are published. No accepted-only average is formed. The screen defines a
narrow test geometry. It gives no error bound for a population conditioned
on passing. Do not discard seeds that fail it.

The general internal diagnostic accepts analog electron and positron rows,
including tracked secondaries. Only primary electron crossings have joint
field and finite-window evidence here. Grooves, coatings, multilayers,
dispersive and absorbing production media, bunch coherence, focusing optics
and optical secondary cascades are outside this selector.

## Source, escape and instrument are different observables

Each `Result.optical` has its own 33 equally spaced energy nodes including
both endpoints. The spectra are densities per eV per incident primary.
Integrate on `energy_eV` with the trapezoid rule.

| Key | Meaning |
| --- | --- |
| `cherenkov_internal` | Bulk Frank–Tamm yield over the in-material path and full cone |
| `optical_joint` | Downstream propagating hemisphere, infinite-film estimate including both interfaces and the trajectory |
| `collected` | Signed normal energy flux through the rectangle divided by photon energy |
| `optical_detected` | Collected photons per pulse, incident and absorbed joules per pulse, expected and reported voltage, noise, saturation and mean powers |
| `downstream_eV_per_primary` | First energy moment of `optical_joint` only |

The denominator includes every incident primary, even with zero bulk
yield. Each history contributes an intensity after coherent field
summation within that passage. Physical population is the pulse charge
divided by elementary charge. Apply it once to the window spectrum.
The repetition rate scales average power only.

A delta cone has no finite pointwise density per steradian. Scalar and
directional X-ray grids remain independent. Requested directions share
one optical score. For a physical plane `Result.spatial.optical` points
to that same window. Neither pixel solid angle nor an X-ray efficiency
applies to the collected photons.

## Internal source and comparison rays

The internal source integrates the anchored Frank–Tamm law over actual
in-material arclength, using the changing speed and direction. Each row
belongs to one medium. The integral resolves dispersive threshold crossings
and counts each segment once. The track study checks both subdivision of
the integral and refinement of the underlying transport.

[Geant4's Cherenkov reference](https://geant4.web.cern.ch/documentation/dev/prm_html/PhysicsReferenceManual/electromagnetic/xray_production/cerenkov.html)
provides an independent bulk-yield comparison. It cannot alone validate the
finite-boundary field or the local-source approximation in this geometry.

At a boundary, the wavelength-to-thickness ratio alone cannot establish
the accuracy of a local cone near the Cherenkov pole. The comparisons below
match the aperture, track and dielectric to an independent electromagnetic
reference. They report numerical convergence separately from model error.
The selector refuses untested geometries.

Scoring leaves the charged history unchanged. The feedback check uses
the whole source band before any detector loss. A detector may see
little energy even when the total emitted energy is large. Each
passage must therefore pass the emission and recoil limits below.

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

For the production window, the
[bent-path disk study](../../validation/radiation-physics/cherenkov-bent-disk.md#window-accuracy-below-and-above-threshold)
resolves both the rim and the finite observation plane. The 28-path
comparison includes individual stress paths outside the selected cuts.
Within the cuts the largest broadband error was 1.043% and the largest
sampled spectral error was 3.194%. The separate
[native ELSEPA comparison](../../validation/radiation-physics/cherenkov-bent-disk.md#production-elsepa-crossings)
uses four fixed seeds at each of two energies and both distances. Its worst
individual broadband error was 0.842% and its largest 17-to-33-node
change in the photon comparison was below 0.029 percentage points.
Four independent seeds per energy allow paired sampling errors, with
no distribution-free tail guarantee.

**Only the tested accepted broadband yields carry the 5% study target.**
The full downstream hemisphere estimate was up to 7.56% low in the native
study. An unqualified aperture can be more sensitive to formation, rim
radiation or omitted evanescent modes. The 4 mm transport width used in
the earlier thick-film benchmark has no effect on its optical boundary conditions.

### Finite disk comparison

The [axisymmetric Maxwell reference](../../validation/radiation-physics/cherenkov-finite-disk.md)
resolves a circular rim and both flat faces. It subtracts the uniform vacuum
charge field before computing signed axial flux through an annulus.
This flux can include evanescent interference. It has no detector calibration.

Run `pixi run --locked python -m checks.cherenkov_joint_692 --disk` in the remote default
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

The [ownership check](../../validation/radiation-physics/cherenkov-tr-component-accounting.md)
includes the outer edges of characteristic bins as well as the continuum
nodes. It runs before transport, when combining components, when planning
grid repairs and at replay. CXR and channeling are disabled for this
geometry. The shared X-ray floor is unchanged.

A detector sees only part of the energy. For a general slab, checking
feedback would require both outward face energies and a conservative
bound on the remaining lateral, stored and dissipated energy. The
[film envelope](../../validation/radiation-physics/cherenkov-film-feedback.md)
covers an ideal infinite film. For the finite disk use the
[4.60 eV ceiling](../../validation/radiation-physics/cherenkov-disk-feedback.md)
instead. It bounds **all** in-band radiation per primary, including
guided contributions and both vacuum legs. The analytic construction
needs 1.75 µm rim clearance, transverse direction cosine magnitude at
most 0.40 and index 1.45–1.47. The window limits are tighter.

Require this ceiling to be at most 1% of the continuous energy loss on
each passage (at least 460 eV loss) and the highest photon energy to be
at most 0.1% of the minimum passage kinetic energy. Do not add the
downstream estimate to the ceiling. The bound screens possible missing
feedback without proving a detector tolerance. Dispersive disk estimates
have no matching certified remainder.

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

The implemented path uses NumPy on CPU and CuPy on CUDA. Geometry and
complete-history admission run on the host. For each accepted passage,
the active array backend evaluates the bulk integral, retains the two
polarizations through both interfaces and reduces the field on energy
tiles. The hemisphere uses 64 polar and 24 azimuthal nodes. The window
uses a 128 × 128 propagating-mode grid with fourfold zero padding,
two clock cells per transport row, and signed Poynting flux with edge
pixel overlap weights. Keep the sums on the device until the final
normalization and calibration. Live transport needs complete joined
rows. Stored replay reads whole-electron blocks even for a one-row
block target. No scoring step draws transport random numbers.

Job 25707 on `2dba86202626` compared CPU captures with CUDA scoring
on an RTX 5080 (driver 610.47) using 64-bit transport. Each energy,
distance and count of one or two primaries used seed 11. The 175 keV
test used a plane and the 230 keV test a scalar detector. Maximum
relative differences were $1.12\times10^{-16}$ for the internal density,
$1.31\times10^{-15}$ downstream, $7.50\times10^{-16}$ in the window
and $4.14\times10^{-16}$ for voltage. Subthreshold internal zeros
were exact. The regression tolerance on identical stored rows is
$10^{-11}$ relative with zero absolute tolerance. Repeated live runs
and full versus one-row-block replay agreed exactly on each backend.
Native CUDA defaults were also checked at two primaries and 2 µm.
These checks do not require different backends to draw identical random paths.

Warm two-primary simulations in that job took 1.65–1.68 s on CPU and
0.25–0.35 s on CUDA, including native transport. The CuPy pool retained
225 MB at the end of the FP64 process. This reading measures retained
allocations only. The small timings include setup per simulation and
should not be extrapolated to large batches. The original CPU benchmark
above isolates angular, energy and row refinement.

## Identity and portable response records

`pyrite.config.Cherenkov.to_record()` embeds the dielectric, band,
disk, aperture, calibration and the joint and track model identifiers.
`from_record` reconstructs and verifies all of them. Population, seed,
repetition rate and transport parameters also enter the resolved source
identity. A change in an optical input cannot reuse a previous signal.
The default disabled configuration adds no optical case or result payload.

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

This dispersive input supports studies of the source and film response.
The public measurement uses `Cherenkov.silica` to select the synthetic
lossless reference with its own provenance.

## Integration owners and evidence boundary

| Concern | Implementation |
| --- | --- |
| Selection and identity | `pyrite.config.Cherenkov`, `Physics.cherenkov`, `campaign/cherenkov_cases.py` and `campaign/profiles.py` validate the geometry, descriptor, inputs and resolved case keys. |
| Scoring | {source}`src/pyrite/montecarlo/runner/cherenkov_emission.py::OpticalScorer` owns the three spectra and pulse. Directions share the score of one transport. |
| Observation | `pyrite.storage.ObservationStore.put_optical` stores the full calibration, spectra, measurement and source identity. `load_optical` checks the record before recalibration. |
| Persistence | `optical.h5` carries the independent grid. The result store, component cache, checkpoint joins and repairs validate source ownership and the detector projection. |
| Replay | `pyrite.score_spectra` and `pyrite trajectories score` share the recorded passage scorer. Run captures restore checkpoints. API captures export NPZ replay products. |
| Remote | `pyrite run --cherenkov FILE --remote` stages a complete JSON measurement and checks the campaign digest on the worker. `--wait` pulls its checkpoint. |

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
and the closed-form row integral is additive. The public scorer uses the
same integral on each admitted path in incident order. Independent
verification and the [Geant4 comparison](../../validation/radiation-physics/cherenkov-track-integration.md#geant4-anchor)
anchor the internal yield. The difference on identical slowing-electron
steps was 0.13%. Escape and detector acceptance have their own references.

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

The production selector uses the joint field throughout. First-pass
comparisons carry no production qualification. Human validation sign-off
remains a separate review tracked in [#277](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/277).
