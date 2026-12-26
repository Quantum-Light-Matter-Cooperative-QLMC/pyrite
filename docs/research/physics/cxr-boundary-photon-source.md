# PXR/CBS boundary photon source: flight sampling and boundary limits (#411)

**Research decision for [#411](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/411).**
Keep continuous angular scoring for the small vacuum apertures studied here.
Weighted flight samples estimate escaped means. They supply neither exit
positions for the photon tracker nor an electron energy debit.

- **A. Downstream transport.** The [single-flight counterexample](#one-h-bn-flight-rules-out-sharp-wigner-crossings-2078)
  excludes sharp positive crossings under the stated coherence requirement.
  A restricted smoothing model would need its own aperture error bound.
  The same blurs changed the large disk count by 0.0012% and multiplied
  the weak-direct count by 6.25. For phase-sensitive counts propagate the
  field to the aperture. For that flight the
  [slab-face field](#refraction-and-diffraction-through-the-slab-face)
  raised the large disk counts by at most 0.49% and the weak one by 0.60%.
  Over [32 held-out primaries](#slab-face-and-distance-terms-over-held-out-primaries)
  the homogeneous index terms raised the broadband disk counts by 0.50% at 119°
  and 0.54% at 165°. Lattice terms of the same order are only roughly estimated. The [carbon comparison](cxr-carbon-first-interaction-411.md#synthetic-disk-comparison-2080)
  supports conditional scoring of redistributed photons for one synthetic
  interaction only. At 160 nodes the redistributed band figure of merit
  rose about 1500-fold while median time rose 24%. Physical CXR counts
  still require a joint source and a multiple-interaction comparison.
- **B. Inside the radiator.** The [h-BN length scales](cxr-intrinsic-event-feedback.md#length-scales-in-the-benchmark)
  support a local line-integrated number rate. Retain the complete flight
  for spectral shape. Near Bragg directions, which exist only above 1861 eV
  and so not in the 250–1500 eV band, the (002) extinction length
  is shorter than the slab thickness and absorption length. Independent-atom
  scattering cannot replace coherent lattice propagation there.
- **C. Electron feedback.** Keep recoil disabled. In the eight-primary
  [energy budget](cxr-intrinsic-event-feedback.md), intrinsic (00l) radiation
  carried about 0.014 eV per primary against 2785 eV of collision loss.
  Coupled stopping already includes orientation-averaged CBS. A correlated
  event needs a final-state law, a treatment of reabsorption and a stopping
  partition that avoids duplicate debits.

## Decision for the first slice

The **escaped** source can be transported from a boundary in an *intensity-only*
model for linear downstream **mean-count** observables when the boundary field
admits a nonnegative coarse-grained radiance. It is not yet possible to
construct that source from the existing PXR/CBS angular spectrum without an
additional, validated spatial/coherence model. In particular, **do not**
interpret a numerical electron segment, a radiation formation substep, or the
midpoint of a physical flight as an independently sampled local photon birth.

`mc_cxr_spectrum` currently returns an already attenuated escaped marginal
$d^2N/(dE\,d\Omega\,dN_e)$ in photons/(eV sr incident electron), for one
sample-frame observation direction. `mc_cxr_spectrum_solid_angle` integrates
that marginal over angular tiles; it does not recover a position or polarization
distribution. A new intensity-only surface handoff would require a measure

$$
 d\nu_S(\mathbf x,E,\hat{\mathbf n})
 = B_S(\mathbf x,E,\hat{\mathbf n})\,dA\,dE\,d\Omega,
 \qquad \hat{\mathbf n}\cdot\hat{\mathbf n}_S(\mathbf x)>0,
$$

where $B_S$ is the **outward crossing** density, in
photons/(incident electron Å² eV sr). Here $dA$ is the physical surface area,
not projected area; the outward normal and crossing direction are both in the
lab frame. If expressed instead as conventional radiance $L_S$ per projected
area, $B_S=L_S(\hat{\mathbf n}\cdot\hat{\mathbf n}_S)$: the cosine factor is
present **once**, not applied again by the downstream tracker.

For any angular/energy cell $C$ in the far-field regime, the new spatial
marginal must satisfy

$$
 \int_S B_S(\mathbf x,E,\hat{\mathbf n})\,dA
 \stackrel{\mathrm{tested\ limit}}{=}
 \left.\frac{d^2N}{dE\,d\Omega\,dN_e}\right|_{\rm escaped,\,combined}.
$$

This equality is a **required closure test**, not yet an established
capability; finite detector distance, wavefront curvature and diffraction may
invalidate a naive transfer of an asymptotic angular spectrum to a nearby
surface. Sum over *all* relevant outward faces of a closed reference surface.
A plane intercepting only one exit hemisphere is not a full-source closure.

### Couplings, polarization and coherence

Within one physical interference group and one transverse polarization,
$A_s=A_{\mathrm{PXR},s}+A_{\mathrm{CBS},s}$ and the intensity is
$\sum_s|A_s|^2$. The separately useful PXR/CBS diagonals **cannot** be
added as photon populations: that loses
$2\operatorname{Re}(A_{\mathrm{PXR},s} A^*_{\mathrm{CBS},s})$.
Likewise `coherent` and flight-incoherent are **alternative** reductions, not
independent components. The existing model sums distinct reflections as
intensities (with their documented omitted cross-reflection terms); a proposed
sampler must reproduce the **same** selected reduction, not silently add
cross-reflection interference.

For polarization-dependent downstream response, the boundary must carry a
Hermitian positive-semidefinite $2\times2$ transverse coherency matrix
$J_S$ with $\operatorname{tr}J_S=B_S$ in a declared common polarization basis.
The existing scalar spectrum has already traced over the polarization basis;
no polarization state can be inferred from that scalar alone. The proposed
analysis scaffold allows either explicit cell-integrated $J$ or explicit
**trace-only** samples. It does not label absent $J$ as unpolarized.

An even more demanding observable (interferometry, diffraction or
phase-sensitive imaging) requires mutual coherence
$W_S(\mathbf x_1,\mathbf x_2,E,\ldots)$ or complex outgoing modes, not just
local $J_S$. At finite formation/diffraction scales even a flight-incoherent
ensemble need not possess a unique positive local photon-ray distribution.
A verified coarse-graining/decoherence prescription is therefore a **gate**.
No negative Wigner-like quasidensity may be silently clipped into a ray source.

### Reference-surface and tracker boundary

1. Choose a closed convex surface **outside the emitting crystal** and all
   modeled in-radiator formation/attenuation, intersecting each escaping ray
   once. Start with a finite rectangular slab footprint plus a small vacuum
   clearance. Store crossing position and outward normal in lab Å, photon
   direction as lab unit vector, energy in eV, physical source/case identity,
   and statistical weight in photons per incident electron.
2. Preserve the joint $(\mathbf x,E,\hat{\mathbf n})$ measure (and $J$ if a
   polarization-sensitive result is required), not independently sampled
   position/energy/angle marginals. Do not construct surface positions from
   `mc_cxr_spectrum` by applying an unverified uniform-face prior. In a
   computationally convenient discretization, each quadrature cell carries
   $w_j=\int_{C_j}d\nu_S\ge0$. Sampling cell $j$ with $p_j=w_j/W$ and $M$
   draws gives constant history weight $W/M$ **per incident electron**, with
   $W=\sum_jw_j$. Samples at nodes are not continuous within-cell draws.
3. The source is already escaped. Photon tracking begins in **vacuum** outside
   the reference surface: the radiator's narrow-beam escape factor is not
   applied a second time, and the radiator is not re-entered in this first
   downstream-only level. EPDL independent-atom scattering in filters is a
   modeled approximation, not Bragg/dynamical diffraction in the crystal.
4. Do not debit electron energy when creating **weighted mean-response**
   histories; physical, correlated photon events and electron recoil belong
   to a separate feedback decision (coordinate with #527). Surface histories
   must not also be scored through the original direct CXR estimator. The
   tracker and a separately derived direct estimator can coexist only with a
   disjoint or conditionally corrected partition.
5. A tally in photons/(incident electron eV) integrates the **detector
   aperture** exactly once. The current directional `mc_cxr_spectrum` has an
   additional sr$^{-1}$ and is not directly interchangeable. Any existing
   photon-tracker denominator based on `n_primaries` requires a deliberate
   conversion from already-per-primary surface weights; do not divide twice.

These requirements extend [ADR-0008](../../adr/0008-no-arbitrary-target-geometry.md)
and respect [ADR-0020](../../adr/0020-photon-transport-source-and-scoring.md).
The current [#341 photon tracker](photon-scene-handoff.md) supports opt-in
physical-aperture scoring for **other** source types; this page does not
claim that it can consume CXR events or preserve their polarization.

## Sampling a completed flight before discarding its rows

The [#2073 driver](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2073)
can discard most electron steps when scoring hard bremsstrahlung. CXR has
support even on flights without such an event. Evaluate the CXR contribution
**before** that filter. For constant velocity at resonance the formation
amplitude scales with duration, hence peak intensity scales with duration
squared (Validation: finite-time-lineshape). Two independent half-flight
intensities would give only half the peak. A local rate proportional to
length cannot reproduce this spectral observable in general.

### First-moment estimator

For one primary, let $s_{fjk}$ be the existing combined, flight-incoherent
escaped density of complete flight $f$ in direction $j$ at energy midpoint
$k$, multiplied by bin width in eV. Its units are photons/sr. For positive
solid-angle weights $a_j$, set $A=\sum_j a_j$ and $S_{fj}=\sum_k s_{fjk}$.
Keep the flight with probability $p$ before any spectral evaluation.
On survival draw one direction with probability $a_j/A$, evaluate only
that spectrum and skip zero mass. Draw one energy bin with probability
$s_{fjk}/S_{fj}$ and record weight $A S_{fj}/p$. For each cell,

$$
 p\frac{a_j}{A}\frac{s_{fjk}}{S_{fj}}\frac{A S_{fj}}{p}
 = a_j s_{fjk}.
$$

For independent flight streams the variance of total band weight is
$\sum_f[(A/p)\sum_j a_j S_{fj}^2-(\sum_j a_j S_{fj})^2]$.
Thinning reduces evaluations and increases variance. The count of retained
records has no physical multiplicity interpretation. In particular a mean
spectrum alone cannot distinguish Poisson emission from other count laws.
No positions, polarization states, incident electron debits, secondary
photons or extra escape factors enter this estimator.

### CPU pilot

Run `pixi run --locked python checks/cxr_flight_sampling_411.py` on CPU.
The fixture uses the first four unsplit flights of one lockstep primary
(seed 411, midpoint energy, uncoupled radiation) in the tilted h-BN slab
below. It uses the catalog reflections, 5,000 midpoint bins of 0.25 eV
from 250 to 1500 eV and a full-sphere product rule in sample coordinates
(Gauss–Legendre polar cosine, uniform azimuth). The disk and plate are
absent. Each grid gets a warm-up and five alternating FP64 timings with
$p=1$, Philox seeds 41101–41105 keyed by flight. Times exclude transport,
flight slicing and the separate exhaustive check. Peak RSS for the whole
command including the check was 283224 KiB.

| Directions | Prefix photons | Weighted energy (eV) | Conditional SD (photons) | Full median [range] ms | Sample median [range] ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.31733e-6 | 8.994e-4 | 6.024e-7 | 19.90 [19.77, 21.23] | 9.62 [9.54, 10.09] |
| 32 | 1.06404e-6 | 7.475e-4 | 6.244e-7 | 82.71 [78.26, 84.26] | 9.64 [9.50, 10.47] |
| 128 | 9.71778e-7 | 6.940e-4 | 5.764e-7 | 318.78 [310.74, 523.23] | 9.92 [8.64, 12.19] |

Summing the individual flight spectra with the quadrature weights matched
`mc_cxr_spectrum_solid_angle` in each bin at relative tolerance $10^{-10}$
on these grids. This checks the mean algebra against the same physical
kernel. A separate trial with 1 eV `bin-mean` on eight directions differed
by up to $7.2\times10^{-15}$ photons per bin between separate and batched
calls with the default host Fourier reduction. The same 1 eV comparison
passed with the dense host evaluator (`bin_reduction_override("auto")`),
which yielded 1.317327e-6 photons. The timings above use midpoint scoring
throughout to avoid mixing reduction methods.

The 32 to 128 direction change is about 9%. Angular convergence is open.
Even ignoring grid error, 10% relative standard error for the 128-direction
band sum requires about 36 independent passes on this fixed prefix, roughly
357 ms at the measured median. Full quadrature wins that comparison.
Neither electron population uncertainty nor detector precision was measured.
The energy moment covers only the escaped band of this prefix and cannot
bound the total recoil.

### Sampling resonances without a dense spectrum

Run `pixi run --locked python checks/cxr_flight_sampling_411.py --resonance`.
This second CPU experiment samples a completed **single-primary** trajectory
with replacement. It uses the same unsplit fixture and band as above.
The target now integrates each 0.25 eV bin using the scorer's finite-time
line profile (Validation: sinc-bin-integration). The midpoint pilot above
is a distinct numerical reference.

For each flight $f$ and direction $j$, let $M_{fj}$ be the band integral
in photons/sr of the combined escaped lines, and $m_{fj}=a_j M_{fj}$.
The proposal estimates $M$ from eight scorer calls on all flights. For
each of four Gauss–Legendre polar cosines it averages the two opposite
azimuths in the sample x-z plane. Linear interpolation in polar cosine,
constant beyond the extreme nodes, gives $H_{fj}$. For $F$ flights use

$$
 q_{fj}=0.9\frac{a_j H_{fj}}{\sum_{g,l}a_l H_{gl}}
       +0.1\frac{a_j}{F\sum_l a_l}.
$$

Use the second distribution alone with unit mixture weight if the pilot
is dark. The support floor covers resonances the sparse scan misses.
The diagnostic temporarily indexes the scorer's raw per-owner mass array
by flight. It never takes a per-primary normalized spectrum from that view.
On the 128-direction grid the sum over flights agrees with a direct band
audit using the original primary IDs at every direction (relative tolerance
$10^{-10}$).

For each of $N$ independent draws, select $(f,j)$ with probability $q_{fj}$.
Collect only that pair's production resonance centers, first-zero widths
and combined coefficients. Choose a line by its exact in-band mass,
including tails from centers outside the band. Invert the selected line's
truncated cumulative integral by bisecting the energy-bin edges. This takes
at most 13 comparisons for 5,000 bins. An empty pair contributes zero and
still counts toward $N$. Each retained record carries $m_{fj}/(Nq_{fj})$
photons. Multiplying by the pair, line and conditional bin probabilities
recovers that line's quadrature mass in the bin. The relative standard
error (RSE) for the band sum $Y=\sum_{fj}m_{fj}$ follows from

$$
 \mathrm{Var}(\widehat Y)=
 \frac{1}{N}\sum_{fj}\frac{(m_{fj}-Yq_{fj})^2}{q_{fj}}.
$$

The exhaustive array is used only to evaluate this variance and grid
sensitivity. The timed sampler builds its own pilot. Draw budgets were
calibrated on this same trajectory. The table gives CPU FP64 medians
and ranges in ms for five alternating warm repeats (Philox seeds
41101–41105 after warm-up 41100). Both arms exclude primary transport.
Direct scoring integrates all 128 directions without building an energy
grid and has zero sampling variance conditional on these flights and nodes.
Peak RSS for the entire diagnostic including reference scans was 244828 KiB.

| Flights | Draws | Conditional RSE | Pilot median | Sample including pilot | Direct band |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 32 | 8.97% | 16.95 | 161.88 [156.51, 172.41] | 266.31 [259.00, 276.09] |
| 177 | 48 | 9.72% | 22.39 | 242.74 [236.92, 245.00] | 344.13 [342.27, 361.65] |

For a common 10% conditional RSE target, the uniform one-direction-per-flight
rule would require 36 passes of four flights or four passes of 177 flights
using the same integrated masses. These are 144 and 708 flight evaluations
respectively, excluding any batching benefit. The guided costs above
include eight extra batched scans. A tighter target can favor direct scoring.

| Flights | 32 directions | 128 | 512 | 2,048 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 1.06404e-6 | 9.71778e-7 | 9.47868e-7 | 9.40579e-7 |
| 177 | 7.30523e-6 | 6.78647e-6 | 6.60461e-6 | 6.53152e-6 |

These are escaped photons for the selected flights. For the complete
primary, refinement from 512 to 2,048 directions changes the integral by
1.1%. The 128-direction value exceeds the finest by 3.9%. The conditional
RSE excludes angular bias, spectral-bin precision and population uncertainty.
The experiment establishes neither a 10% total error bound nor a general
throughput advantage.

### Batched scoring efficiency

Run `pixi run --locked python -m checks.cxr_batch_411` for two independent
batches of 16 h-BN primaries. Both methods reuse the same complete
trajectories and 128-direction grid. Direct scoring evaluates the continuous
band integral at every direction for all primaries together. Sampling
shares the eight pilot calls across primaries, normalizes the proposal
separately for each primary, then groups draws by occupied direction.
A temporary draw ID keeps repeated selections of one flight distinct.
Each draw gets its own combined-line cumulative distribution. Vectorized
bisection converts the selected resonances to energy bins.

For primary $i$, let $Y_i$ be the direct band yield and $V_i$ the conditional
variance of one importance draw, evaluated by exhaustive quadrature outside
the timed region. With $N$ independent draws per primary, the estimated
relative figure of merit for the **total escaped band yield** is

$$
 \frac{\mathrm{FOM}_{\rm sampled}}{\mathrm{FOM}_{\rm direct}}
 =\frac{t_{\rm direct}}{t_{\rm sampled}}
  \frac{s_Y^2}{s_Y^2+\overline V/N}.
$$

Here $s_Y^2$ is the sample variance across primaries. This uses total
variance at equal primary count. The repeats measure runtime spread.
They do not add independent electron histories. Philox uses the primary
seed, repeat index and 411. The check compares each sampled weight times
its proposal probability against the selected quadrature mass and the
direct band integral against the sum over flights, both at relative
tolerance $10^{-10}$. Reversing primary order must reproduce the flight,
direction, energy bin and weight exactly for the 48-draw replay.

CPU FP64 scoring times below are ms per batch, median [min, max] for five
rotated warm repeats after one warm-up. Sampling includes the pilot, joint
draws, line evaluation, energy sampling and per-primary mean. Both methods
exclude transport, initial packing, diagnostic reference construction
and checks. Seed sets A (421–436) and B (437–452) had primary yield
coefficients of variation of 30.5% and 12.1% respectively.

| Draws per primary | A time | A relative FOM | B time | B relative FOM |
| ---: | ---: | ---: | ---: | ---: |
| Direct | 658 [654, 754] | 1.00 | 640 [632, 645] | 1.00 |
| 12 | 239 [226, 296] | 2.10 | 243 [233, 277] | 0.97 |
| 24 | 291 [286, 310] | 1.96 | 291 [281, 301] | 1.19 |
| 48 | 322 [313, 353] | 1.90 | 321 [313, 329] | 1.39 |
| 96 | 363 [340, 379] | 1.75 | 343 [334, 351] | 1.54 |
| 192 | 363 [356, 407] | 1.78 | 356 [351, 370] | 1.63 |

Peak RSS was 275068 KiB for the entire command. With lower primary variance
in B, sampling noise consumed more of the variance budget. The 12-draw
result crossed below parity. The 48-draw setting beat direct scoring in
both batches and keeps fewer records than the 192-draw setting. The
[streaming comparison](#streaming-constraint-for-2073) used both budgets. Two small batches cannot establish
an optimal budget. The calculation assumes the same fixed angular grid
and says nothing about per-bin or detector FOM, GPU throughput or physical
photon multiplicities. All rows and proposal arrays remain resident.

### How detector acceptance changes scoring efficiency

Run `pixi run --locked python -m checks.cxr_aperture_411`. This uses the
same two batches, CPU FP64, 48 draws per primary and the 250–1500 eV
escaped band. The observable is photons per incident electron within a
**vacuum angular cone** about the 119° lab ray, transformed to sample
coordinates with the 17° tilt and 130° azimuth. The 0.066 sr cone
corresponds to the proposed disk viewed from the origin. No position,
plate, detector efficiency, diffraction or redistribution is modeled.

Use three estimates on the same nodes inside each cone.

- **Direct** evaluates the continuous spectrum's band integral at just
  the nodes inside the aperture. Its relative FOM is one.
- **Targeted** restricts the joint proposal to those nodes, normalizes it
  per primary and generates weighted energy and direction records. This is
  sufficient for direct angular acceptance. Restricting an initial photon
  population this way would omit potential scatter-in.
- **Full-sphere hits** generates one set of records over all directions,
  scoring zero for every miss. Each comparison charges the entire run
  including all five tallies. This measures the cost of using that source
  for one specified aperture. There is no division by the number of hits.

Use the preceding FOM formula with the angular response applied to each
quadrature mass. For the full-sphere proposal the conditional variance
includes $Y_i^2 P_i(\mathrm{miss})$ in addition to the in-cone terms.
The exhaustive variance calculation is outside the timed region. Timings
include proposal preparation, draws and scoring, excluding shared transport
and packing. The diagnostic prints all five warm timings after one warm-up.

The nested grid places every cone edge on an annulus boundary. Successive
annuli use 1×4, 2×4, 2×10, 4×9 and 5×12 nodes in polar cosine and azimuth.
This gives the same total node count as the earlier full-sphere study with
a different orientation and spacing. Doubling both orders gives the
512-node refinement check. A and B are the seed sets above.

| Solid angle (sr) | Nodes | Direct ms A / B | Targeted FOM A / B | Full-sphere hit FOM A / B |
| ---: | ---: | ---: | ---: | ---: |
| 0.0066 | 4 | 20 / 19 | 0.35 / 0.35 | 0.00035 / 0.000072 |
| 0.066 | 12 | 59 / 57 | 0.77 / 0.79 | 0.0098 / 0.0021 |
| 0.66 | 32 | 162 / 153 | 1.38 / 1.32 | 0.196 / 0.050 |
| $2\pi$ | 68 | 343 / 317 | 1.81 / 1.37 | 0.93 / 0.40 |
| $4\pi$ | 128 | 642 / 585 | 2.03 / 1.44 | 2.03 / 1.44 |

At 0.066 sr the cone contains about 0.83% of the integrated escaped yield
in each batch (4.78 and 4.44 times $10^{-8}$ photons per primary).
Only 0.51% of full-sphere proposals point into it, about four of 768 draws
per batch in expectation. Weighted draws need not follow the physical
angular histogram. Median targeted times were 76 and 71 ms versus 290
and 278 ms for the full-sphere run. For this aperture the nested-grid
mean changed by less than 0.03% on refinement. The largest relative
difference across all apertures was about 2.05% for the hemisphere.
Peak RSS for the diagnostic was 275404 KiB.

**Separate aperture from quadrature cost.** Repeat with a single cap rule
at both solid angles. The rows below use the same angular orders across
the two apertures, with direct and targeted timings alternated.

| Polar × azimuthal nodes | Targeted FOM at 0.066 sr A / B | Targeted FOM at 0.66 sr A / B |
| --- | ---: | ---: |
| 1 × 4 | 0.36 / 0.34 | 0.35 / 0.36 |
| 2 × 6 | 0.80 / 0.79 | 0.80 / 0.77 |
| 4 × 8 | 1.34 / 1.33 | 1.33 / 1.29 |

In these two batches even the four-node mean differed by less than 0.1%
from the refined nested result for both caps. Prefer direct integration
for this small-aperture band tally. The apparent crossover depends on
how many directions the observable needs. Neither these batch-mean
differences nor the FOM establish convergence of individual spectral
bins. Scattered contributions require separate off-cone support and
disjoint accounting of the direct term.

### Streaming constraint for #2073

Sparse hard-photon records cannot recover discarded flights.
The [bounded reservoir experiment](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2077)
evaluated the pilot before discard and retained selected completed flights
across continuation yields. The archived prototype (tag
`archive/issue-2077-cxr-streaming`) reproduced seeded draws across flush
schedules. At 16 rows per block the lane arrays occupied 10,736 and
35,504 bytes for 48 and 192 draws respectively. Across CPU batches
421–452 and 1421–1452 the mean errors stayed within 0.72 conditional
standard errors. Partial coherent formation and NVIDIA parity remain untested.

On Radeon 8060S (ROCm, revision `34be9c184`), 1,024 primaries produced
51,221 rows. Times are median seconds for transport, selection and scoring
over five warm rotated repeats. Memory is the device pool total after each
arm. Streaming here uses 16-row device pilot blocks.

| Draws per primary | Retained (s) | Streaming (s) | Retained (MiB) | Streaming (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 48 | 1.369 | 4.610 | 111.5 | 83.2 |
| 192 | 1.686 | 5.107 | 113.1 | 102.2 |

### Driver decision

Keep the direct bremsstrahlung path unchanged. Streaming saved up to
28 MiB at 3.0–3.4 times the request time here. Increasing the block to
128 rows cut pilot calls from 15–16 to two and pilot time from
0.79–1.03 s to 0.11–0.28 s across the measured requests. It lost the
memory advantage and still trailed retained rows. Reconsider only if
retained rows limit device memory and selection can run across lanes
within a bounded staging budget.

## Fixed benchmark for the next derived source

Use a deliberately bounded case rather than a generic source immediately:

| Parameter | First benchmark choice | Reason |
| --- | --- | --- |
| Radiator | h-BN slab, thickness 921 nm | Existing [Zhai h-BN comparison](../../validation/radiation-physics/zhai-hbn-921-detected.md) |
| Electron | 20 keV, fixed seed and population | Existing reference conditions; avoid MeV extrapolation |
| Crystal pose | tilt 17°, azimuth 130° | Existing reference orientation |
| Radiation | combined PXR/CBS, initially flight-incoherent | Baseline model; no artificial PXR/CBS populations |
| Source spectrum | 0.25–1.5 keV, grid refined near the existing resonances | Includes possible lower-energy scattered/fluorescence contributions |
| Surface | six faces of a finite slab, e.g. 1 mm × 1 mm lateral footprint; record beam footprint separately | Single-crossing closed surface; size is a **proposed** simulation choice, not a reported Zhai dimension |
| Detector | ideal absorbing disk, normal to the central 119° viewing ray, 20 mm from origin, radius 2.922 mm | Approximately 0.066 sr **for a point source at the origin**; finite-position acceptance must be ray-tested |
| External object | 0.5 µm carbon plate, perpendicular to the central detector ray, between surface and detector | Simple EPDL scattering/absorption/fluorescence test; not assumed optically thin |
| Control | vacuum; then plate with all collisions disabled; then fully tracked plate | Separates source normalization, geometry and collision contributions |

The detector distance, area, foil and footprint above are **new test fixtures**,
not extracted dimensions from the Zhai paper. Before interpreting any scatter
yield, compute the EPDL total optical depth $\tau(E)=\sum_i n_i\sigma_{i,\rm
 tot}(E)\,t/|\hat n\cdot\hat n_{\rm foil}|$ and check energy coverage and
entrance geometry. The first-interaction scattering probability along a
homogeneous path is

$$
 P_{\rm scatter,first}(E)=
 \frac{\mu_{\rm Rayleigh}(E)+\mu_{\rm Compton}(E)}{\mu_{\rm total}(E)}
 [1-e^{-\tau(E)}],
$$

**not** a predicted fraction of detector photons. The detected redistributed
count needs the differential angular kernels, fluorescence daughters and the
actual transport geometry. Off-cone and weak-direct benchmarks must not
restrict the source proposal to the detector cone. For a clean shadowed case,
add an explicit reviewed absorbing occluder in a *later* slice, rather than
pretending that a passive attenuation coefficient accounts for re-direction.

## What can be inferred at finite distance?

**Decision for the exact handoff.** Reject reconstruction from the escaped
spectrum alone, even for a polarization-blind vacuum disk. Two different
obstructions matter. A positive classical coupling is underdetermined.
A universal positive coupling with exact sharp wave marginals can even be
impossible. Neither argument excludes an approximate source for a restricted
ensemble of flights.

### Missing information after formation

At fixed energy, absorb normalization and quadrature factors into outgoing
mode amplitudes $a_{gs}(q)$ for direction cell $q$, transverse channel $s$
and incoherent group $g$. In the flight-grouped case each amplitude contains
the sum of the combined PXR/CBS formation integrals over pieces of one flight
and reflection, including escape damping (see
`mc_cxr_spectrum`, Validation: coherent-formation-absorption).
For a common polarization convention, form the hypothetical outgoing matrix

$$
 W_{qs,rt}=\sum_g a_{gs}(q)a_{gt}(r)^*,\qquad
 I_q=\sum_s W_{qs,qs}.
$$

The scorer supplies the equivalent of $I_q$ after angular integration over
the cell. Constructing $W$ would additionally require a common phase origin
across directions. Even complete per-direction polarization blocks are
invariant under $a_{gs}(q)\mapsto e^{i\phi(q)}a_{gs}(q)$. A linear field
transfer $U$ to a detector patch gives intensity $(UWU^\dagger)_{jj}$
in output channel $j$, generally sensitive to those phases. For example,
one polarization and two equal angular amplitudes $(1,\pm1)/\sqrt{2}$
give the same angular counts but unit and zero counts respectively in
the symmetric output mode. Incoherence *between* flights leaves this
within-flight ambiguity intact.

For a precise impossibility result, suppose a rule applies to **all** two-mode
states, respects statistical mixtures, and reproduces sharp angular and
symmetric/antisymmetric output probabilities as marginals. Each joint cell
then has probability $\mathrm{tr}(G_{ij}W)$ for a positive matrix $G_{ij}$
(extend the affine rule on unit-trace states by scaling to all positive
matrices, then by linearity to Hermitian matrices). Its angular row sums
to the projector $P_i$ onto angular mode $i$. Since $0\le G_{ij}\le P_i$,
it vanishes on the kernel of $P_i$, so every cell is diagonal in the angular
basis. No column sum can equal the symmetric projector, which has off-diagonal
entries $1/2$. This excludes that universal sharp joint measurement.
It does **not** establish which modes the h-BN radiator populates or that
its disk implements this two-mode measurement.

### Even ray marginals do not fix the disk count

Use local coordinates along the detector axis. On a synthetic outward plane
at $z=0$, place equal 500 eV weights at $x=\pm0.25$ mm. Assign slopes
$dx/dz=\pm R/D$ with the same signs as the positions. At the disk plane
$z=D$ both radii are $R+0.25$ mm. Swap the slopes and both radii become
$R-0.25$ mm. The spatial, angular and energy histograms agree exactly.
The vacuum acceptance changes from zero to unity, even with collisions
disabled. This is an identifiability test, independent of wave interference
and of any proposed distribution on the tilted slab.

A useful conditional bound needs only a support radius $b$ about the sample
center. For a forward ray at angle $\theta$ to the axis, projecting an
origin offset $(x,y,z)$ onto the disk shifts the nominal intercept by
$(x-z\tan\theta,y)$ in axes aligned with the ray's transverse projection.
The largest displacement in a ball of radius $b$ is $b/\cos\theta$,
attained in the radial direction. With $b<\min(R,D)$, solving
$D\sin\theta-R\cos\theta=\pm b$ gives

$$
 \theta_\pm=\arctan(R/D)\pm\arcsin\left(b/\sqrt{D^2+R^2}\right).
$$

Every ray through $\theta_-$ hits and every ray beyond $\theta_+$ misses.
For **any** positive ray coupling supported there, integrate the escaped
angular density over the inner and outer cones separately to bracket the
vacuum count per electron per eV. The integral over the intervening annulus
bounds the absolute error of using the center cone. No isotropy is assumed.
The bounds coincide for $b=0$. They also apply to uncollided transmission
if every possible hit crosses both foil faces and the integrand includes
the external transmission at that direction exactly once. For this fixture
the transverse radius anywhere between origin and disk is at most
$\max(b,R)<4$ mm by convexity, and both foil planes lie between them.

For the slab alone, $b=\sqrt{0.5^2+0.5^2+0.0004605^2}$ mm encloses all
six faces under any rotation. The inner, center and outer half-angles are
6.30726°, 8.31211° and 10.31695°. Increase the radius for any additional
clearance unless straight vacuum rays can be traced back to that support.
These geometric bounds quantify neither diffraction nor the actual photon
mass in the annulus. The [carbon diagnostic](cxr-carbon-first-interaction-411.md)
prints the limits and its tests check both tangencies and the swapped slopes.

### How much escaped yield lies in the uncertain annulus?

Run `pixi run --locked python -m checks.cxr_aperture_411 --support`.
Use the same 32 complete h-BN primaries (seeds 421–452), combined
flight-incoherent angular marginal and 250–1500 eV band as the acceptance
study. The 119° vacuum disk has radius 2.922 mm at 20 mm. The table gives
band photons per incident electron in units of $10^{-8}$. The annulus
is outer minus inner, with one standard error computed from paired
differences across primaries.

| Assumed support radius (µm) | Guaranteed cone | Center cone | Possible cone | Annulus ± SE |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 4.5792 | 4.6102 | 4.6413 | 0.06205 ± 0.00423 |
| 50 | 4.4562 | 4.6100 | 4.7664 | 0.3102 ± 0.0212 |
| 707.107 (whole slab) | 2.6697 | 4.6102 | 7.0515 | 4.382 ± 0.299 |

With only slab support, the endpoints lie 42% below and 53% above the
center estimate. A verified 10 µm support would bring both within 0.68%
of the center estimate for this sample. The two smaller balls are
hypothetical. A narrow electron beam alone does not confine the outgoing
field. These are conditional geometric bounds on the sampled angular
integral. They neither prove a positive ray law nor bound diffraction,
population uncertainty or individual spectral bins.

Integrate three disjoint regions split at the inner, center and outer
edges using 4×12 nodes per region in polar cosine and azimuth. Halving
both orders changed each annular mean by less than 0.007%. Moving the
inner split slightly changes center quadrature. All cumulative sums
agreed with direct scoring using original primary labels to relative
tolerance $10^{-10}$. One CPU run took 19.27 s with 469120 KiB peak RSS.

The next physical input is a phase-referenced outgoing field or independently
justified joint crossing law. Test any proposed spatial and angular smoothing
against finite-aperture field propagation and the escaped angular bins at
the same resolution before sampling. Until then the disk response, scattered
yield and benefit of tracking remain undetermined. The closed
[#527](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/527)
line-kinematics results supply no correlated event law or stopping partition.
The [event and recoil decision](cxr-intrinsic-event-feedback.md) covers both.

## One h-BN flight rules out sharp Wigner crossings (#2078)

**Scope of the obstruction.** Require a positive outward measure whose
straight vacuum projection preserves the full equal-energy angular
correlation in the transverse Wigner convention below. Even one populated
reflection of one flight fails this requirement. The result depends on the
assumed within-flight coherence. It leaves open a positive fit to a limited
set of counts, or a separately justified loss of coherence. The proposed
claim `cxr-boundary-photon-source` remains unverified.

### A common phase for the trial field

Use the sample entrance center and the transport clock for every direction,
with no random offset subtraction or direction-dependent rephasing. Rotate
sample vectors by the same sample-to-lab rotation $R$ as the beam. For one
flight, one reflection and one orientation, extend the
[formation integral](../../validation/radiation-physics/coherent-formation-absorption.md)
to an angular amplitude. Put $k=E/(\hbar c)$ in Å$^{-1}$ and use transport
time in Å ($ct$). On piece $j$ write the phase and half optical depth as
affine functions of normalized flight time $u\in[-1,1]$. Integrating the
exponential gives

$$
 \mathbf a(\hat n)=\sum_j
 \sqrt{\frac{\alpha k_{rj}}{4\pi^2\hbar c}}\,T_j
 \sum_{s=\sigma,\pi} R\mathbf e_{js}
 (A^{\rm PXR}_{js}+A^{\rm CBS}_{js})
 e^{i\Phi_j-\tau_j/2}
 \frac{\sinh(i v_j-q_j)}{i v_j-q_j}.
$$

Here $k_{rj}$ is the coupling's resonant vacuum wavenumber, $T_j$ is
piece length divided by speed in units of $c$, and $\tau_j$ is midpoint
optical depth at resonance. In sample axes let $m=R^T\hat n$. The midpoint
phase is

$$
 \Phi_j=k(ct_j-m\cdot r_j+d_{\rm shift})
 -(\mathbf g\cdot r_j+g_{\rm shift})
 -\sum_l k\delta_l(E)L_{jl}.
$$

Use the scorer's recoil shifts and slopes together. With endpoint
differences taken end minus start, $q_j=\Delta\tau_j/4$ and
$v_j=a_{\rm vac}(E-E_{\rm vac})-\sum_l k\delta_l\Delta L_{jl}/2$
use the recoil-adjusted line parameters from the same piece.
These are the coefficients captured before reduction in
`cxr._per_hkl`. The ratio tends to one at zero argument and to
$\sin(v_j)/v_j$ without absorption. Splitting an affine piece just
partitions the integral. Zero duration gives zero field. Sum pieces and
channels first, then add outer products across independent flights,
reflections and mosaic orientations with their intensity weights.
The trace gives photons per primary per eV per sr after primary normalization.
Only the single-flight case is exercised here. Treating these amplitudes as
mutually coherent across directions is an additional hypothesis.

For [#1341](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1341)
use a right-handed lab frame $(b,\hat n\times b,\hat n)$, with $b$ the
normalized transverse projection of lab $+x$ (use $+y$ at the pole).
Project the **vector** onto these axes before forming $J=aa^\dagger$.
The kernel uses $\pi=\sigma\times m$, so choosing $b=R\sigma$ gives
components $(a_\sigma,-a_\pi)$. The sign matters for off-diagonal entries.
The trace is invariant. The probe uses Cartesian vectors across directions.

### A necessary inequality on any exit face

For the rectangular fixture take sample bounds $[-5,5]\,10^6$ Å on
each lateral axis and $[0,9210]$ Å in depth. From each integration point
$r$ select the first forward plane by minimizing $(b_i-r_i)/m_i$ over
nonzero components, using the upper bound for positive components and
the lower otherwise. Split where the minimizing face changes. This gives
the escape lengths for all six faces, with outward lab normal
$N=R\,{\rm sign}(m_i)\mathbf e_i$ and crossing cosine $|m_i|$.
Count edge ties once. This construction supplies optical paths only.
For a candidate radiance multiply by that cosine once as above and
project every forward crossing $x$ to the plane through the origin
normal to the 119° axis $h$ via $x-\hat n(h\cdot x)/(h\cdot\hat n)$.
This pushforward preserves positivity regardless of face assignments.

Let $p$ be the two transverse direction cosines, $\mu=h\cdot\hat n>0$,
and $f(p)=\mathbf a(\hat n)/\sqrt{\mu}$ since $d\Omega=d^2p/\mu$.
Require the projected transverse measure $B_p$ per $d^2p$ and eV to
represent the traced correlation by

$$
 \int e^{-ik d\cdot x_\perp}\,dB_p(x_\perp)
 = f(p-d/2)^\dagger f(p+d/2).
$$

This is the sharp Wigner requirement, stronger than matching both
marginals. At $d=0$ the mass is $\|f(p)\|^2$. By the triangle inequality
the magnitude at **every** separation must be at most that mass.
This test needs no inversion, spatial grid or choice of exit positions.

Run `pixi run --locked python -m checks.cxr_crossings_2078` on CPU FP64.
Take the first 606.91 Å flight from the 20 keV seed-411 benchmark,
(002) alone, 850.6 eV near a formation minimum, $p=0$ and
$d=(0.02,0)$ along increasing lab polar angle. The correlation magnitude
is $1.26014\,10^{-9}$ against mass $5.56757\,10^{-13}$, a factor of
**2263** too large. The violation persists in a neighborhood by continuity.
Even rephasing the three vectors cannot change these magnitudes.
The probe uses the coherent coefficient hook for the isolated flight,
integrates 48 Gauss points in $u$, and checks the plane trace against
the production spectrum at every sampled direction. No pilot photons
or independent PXR and CBS weights enter.

### Finite-aperture fallback and smoothing sensitivity

For this short flight compare with a spherical field integral. At a disk
point $P=L\hat n$, set $\ell=|P-Rr(u)|$ and multiply the plane integrand by

$$
 \frac{L}{\ell}\exp[ik(\ell-L+m\cdot r(u))].
$$

This replaces the vacuum plane phase by the path phase up to a common
factor. It tends to one as $L$ grows. Keep the directional coupling,
polarization, escape damping and refractive delay fixed at the sightline
from the origin. This is a short-source approximation ($|r|/L$ about
$3\,10^{-6}$ or less), with no bound on relative error near a null.
It is neither a Maxwell interface solution nor a second attenuation pass.
Integrate the squared vector norm times $D/L^3$ over physical disk area
at $D=20$ mm, using consistent lengths and converting mm to Å for phase.

Test independent symmetric two-point shifts along the polar tangent in
position ($\pm10$ µm) and transverse slope ($\pm0.0005$). Under straight
propagation each shifts the screen by the same $\pm10$ µm. Together they
give offsets $-20,0,20$ µm with weights $1/4,1/2,1/4$. These are response
sensitivity tests, without a claim of positivity after smoothing.

| 119° disk radius | Interpolation order per axis | Sharp | Either blur | Both |
| --- | ---: | ---: | ---: | ---: |
| 2.922 mm | 36 | 1.0390867e-10 | 1.0390808e-10 | 1.0390746e-10 |
| 2.922 mm | 48 | 1.0390873e-10 | 1.0390810e-10 | 1.0390747e-10 |
| 10 µm | 6 | 1.2768600e-18 | 4.6312398e-18 | 7.9842038e-18 |
| 10 µm | 10 | 1.2768638e-18 | 4.6312384e-18 | 7.9842050e-18 |

Entries are photons per eV from the selected flight of one primary.
Integrate the tensor Chebyshev interpolant in squared radius and azimuth.
Refinement tests screen interpolation only. Both blurs change the large
disk by about 0.0012% but fill the weak-direct aperture by a factor of
6.25. Agreement on the large disk alone cannot justify sampling.
For phase-sensitive measurements retain the complex field through the
aperture and trace there. No sampled boundary source, ensemble error bound
or scattered yield follows from this example.

### Does the spherical correction survive disk integration?

Run `pixi run --locked python -m checks.cxr_crossings_2078 --propagation`.
Use the same seed-411 first flight, coherent combined (002) amplitude and
850.6 eV point as the Fourier test. At each disk direction compare the
production angular spectrum with the squared spherical field above.
Integrate both with the same solid-angle weights. These already include
the projected-area factor $D/L^3$, where $L=D/(h\cdot\hat n)$ for disk
axis $h$. Increase both radius and distance tenfold to hold acceptance
fixed while testing approach to the plane limit.

Counts are photons per eV from this flight at 20 mm. The last columns
give spherical divided by angular count minus one in parts per million.

| Axis | Radius at 20 mm | Angular | Spherical | 20 mm (ppm) | 200 mm (ppm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 119° | 2.922 mm | 1.03908867e-10 | 1.03908719e-10 | −1.417 | −0.142 |
| 165° | 2.922 mm | 1.88130361e-14 | 1.88129940e-14 | −2.238 | −0.224 |
| 119° | 10 µm | 1.27628219e-18 | 1.27686379e-18 | +455.70 | +43.67 |

The small disk near the formation minimum is more sensitive to the path
correction than either large disk. The two 119° spherical counts also
agree with the separate screen-area calculation above to within one
part per million. This tests numerical integration of the same trial
field. It cannot bound changes in the directional coupling, interface
diffraction or intensity tails. In particular, the 165° result for one
line and flight cannot predict the broadband contrast across primaries.

Increasing the polar-cosine and azimuth orders from 12×48 to 24×96
and the flight order from 64 to 96 changed all counts by less than
0.06 ppm. At the 165° axis the original 48-point flight rule missed
the production trace by 0.039 ppm. Both higher orders passed the
unchanged pointwise trace check at all integration nodes. One CPU FP64
run took 57.46 s with 241072 KiB peak RSS.

### Varying the sightline along one flight

Run `pixi run --locked python -m checks.cxr_crossings_2078 --direction`
to isolate the effect of freezing the direction in the spherical trial.
Keep the same seed-411 flight, coherent (002) line and 850.6 eV energy.
At each flight node recompute the combined vector coupling, escape and
delay along the straight ray $m_u=(Lm-r(u))/\ell$ in sample coordinates.
The captured integrand already includes $-k m_u\cdot r(u)$ in its phase.
Add $k[\ell-L+m_u\cdot r(u)]$ and multiply by $L/\ell$ before summing
vectors. This leaves the same vacuum path phase as the frozen calculation.
As $L$ grows, $m_u$ tends to $m$. A constant vector envelope gives the
same field in both calculations at any distance.

The table gives the fractional change in **point intensity** relative
to the frozen spherical field, in parts per million.

| Axis | 20 mm | 200 mm |
|---|---:|---:|
| 119° | −23.883 | −1.982 |
| 165° | −0.328 | −0.033 |

The larger change occurs near the 119° formation minimum. Increasing the
flight order from 64 to 96 moved each ratio by less than 0.00001 ppm.
Each recaptured plane integral passed the angular trace check. One CPU
FP64 run took 3.20 s with 241484 KiB peak RSS. These two points give no
disk or ensemble error bound. Both trials assume straight propagation
and omit interface diffraction and polarization mixing at the surface.
The [slab-face calculation](#refraction-and-diffraction-through-the-slab-face)
adds both for a homogeneous slab.

### Refraction and diffraction through the slab face

Run `pixi run --locked python -m checks.cxr_interface_411` to replace the
straight escape path by a solution for a homogeneous absorbing slab with
flat faces. Keep the seed-411 first flight, coherent (002) and 850.6 eV.
The captured medium gives $k\delta=2.855\times10^{-4}$ Å$^{-1}$ and
$\mu=8.63\times10^{-5}$ Å$^{-1}$, so $\tilde n=1-\delta+i\mu/2k$.

Two earlier versions were wrong. The first evaluated the scorer at the
refracted direction. The scorer already evaluates its coupling at the
first-order Snell wavevector $\mathbf k=\omega(\hat n+\delta\nabla L)$, so that
refracted the photon twice. The second omitted the factor $1/\varepsilon_0$
on the PXR amplitude described below. Independent validation found it.

**Far field.** By reciprocity, the amplitude along $\hat n$ is the overlap
of the source with the field that a distant dipole at $\hat n$ produces in
the slab. That field is one refracted plane wave with conserved tangential
wavevector $\mathbf q=k\mathbf m_t$, plus face reflections. For vacuum
exit cosine $c=|m_z|$ and $\kappa=\sqrt{\tilde n^2k^2-q^2}$ the inward
transmission factors for the electric field are

$$
 t_s=\frac{2kc}{kc+\kappa},\qquad
 t_p=\frac{2\tilde n kc}{\tilde n^2kc+\kappa}.
$$

Evaluate the scorer's coupling for the vacuum direction $\mathbf m$, remove its
vacuum and straight-path escape factors, then apply $e^{i\kappa z}$ at depth
$z$. The scorer projects the current on axes transverse to $\mathbf m$.
Inside the slab the $p$ axis is transverse to the refracted ray, so restore
the current component along $\mathbf m$ from the same line coupling before
projecting onto $s$ and $p$. The electron field that drives PXR in the mean
medium is, with $\mathbf q=\mathbf k+\mathbf g$ and $\mathbf q\cdot\mathbf v=\omega$,

$$
 \mathbf E_{\mathbf q}\propto
 \frac{\omega\mathbf v-\mathbf q/\varepsilon_0}{q^2-\varepsilon_0\omega^2}
 =\frac{1}{\varepsilon_0\omega}\,
 \frac{\varepsilon_0\omega^2\mathbf v-\omega\mathbf q}{q^2-\varepsilon_0\omega^2}.
$$

The scorer has the last fraction but not the prefactor
([noted earlier](../../validation/radiation-physics/cbs-amplitude.md) as an
open detail), so multiply its PXR current by $1/\varepsilon_0\approx1+2\delta$ at
the photon energy. CBS is a direct electron current and gets no such factor.
Multiply by $t$ and rebuild the vector
with the vacuum $p$ axis. The back face adds emission for the mirrored
direction times the internal reflection factor and $e^{i\kappa(2d-z)}$ for
thickness $d$. Further reflections are omitted. For small $\delta$ both
transmission factors tend to $1+\delta/2c^2$, and with no contrast the
scorer amplitude returns exactly.

**Finite distance.** Outside the slab each Cartesian component obeys the
vacuum Helmholtz equation. Write it as
$e^{ikL}L^{-1}(\mathbf A_0+\mathbf A_1/L+\dots)$ away from grazing exit.
The equation fixes the next term from the angular pattern alone,

$$
 \mathbf A_1=\frac{1}{2ik}\Delta_\Omega\mathbf A_0 ,
$$

with $\Delta_\Omega$ the Laplacian on the sphere of directions. This contains
path curvature, spreading, changing direction and leading diffraction
together. The first-order change in intensity is a divergence on the sphere,
so the change in the count of a disk with half-angle $\theta_0$ follows from
its rim. With $L$ the distance from the origin to the rim,

$$
 \delta N=\frac{\sin\theta_0}{kL}\oint
 \operatorname{Im}(\mathbf A_0^*\cdot\partial_\theta\mathbf A_0)\,d\phi .
$$

The table gives cumulative far-field changes relative to the angular scorer
and then the change on moving to 20 mm, all in parts per million.

| Observable | Medium field and internal wave | + transmission | + back face | 20 mm over far |
| --- | ---: | ---: | ---: | ---: |
| 119° point | +6392.7 | +8086.3 | +8137.0 | +1812.2 |
| 165° point | +3301.0 | +4004.2 | +4021.6 | −24.3 |
| 119° disk, 2.922 mm | +3112.0 | +4930.4 | +4930.4 | −2.20 |
| 165° disk, 2.922 mm | +3306.5 | +4029.5 | +4029.6 | −2.88 |
| 119° disk, 10 µm | +4345.1 | +6035.5 | +6028.4 | +420.1 |

For this flight the index terms matter more than the finite distance. They
raise the large disk counts by 0.49% and 0.40%. The $1/\varepsilon_0$ factor
contributes most, about 0.23% on each. At the 119° minimum they raise the
point intensity by 0.81% and the 10 µm disk count by 0.60%. Both exceed the
24 ppm effect of the
[frozen sightline](#varying-the-sightline-along-one-flight). The minimum
is sensitive because the vector sum there nearly cancels.

Four comparisons test the calculation.

- With the scorer pattern in place of the slab field, the Helmholtz term
  gives +1869.4 and −23.22 ppm at the two points. The separate straight-ray
  calculation gives +1873.1 and −23.35 ppm. At 200 mm the pairs are
  +181.95 and +182.18, then −2.322 and −2.335 ppm.
- On a cone of 0.02 rad half-angle at 20 mm the rim formula gives −181.01
  and −19.13 ppm at 119° and 165°. Integrating straight-ray intensities over
  the cap gives −180.98 and −19.25 ppm.
- Focused tests compare the slab amplitude in both polarizations with a
  four-equation boundary solution for a prescribed current, and
  $\mathbf A_1$ with the exact field of a displaced dipole. A separate test
  on the h-BN line checks that the scorer coupling uses the refracted
  wavevector. The boundary solution cannot detect double refraction or a
  wrong driving field, because its current is prescribed.
- For PXR, a direct integration of Maxwell's equations through a weakly
  modulated half space crossed by a uniform charge gives intensity changes of
  $6.5\delta$ to $7.6\delta$ at $c=0.63$ and $5.1\delta$ to $6.2\delta$ at
  $c=0.95$. The terms here match to second order in $\delta$. Without
  $1/\varepsilon_0$ they fall short by $4\delta$. Adding the radiation of a
  charge deflected by a weak potential extends the test to CBS and its
  interference with PXR, with the same level of agreement.

The large-disk shifts here differ from the −1.417 and −2.238 ppm of the
[frozen spherical trial](#does-the-spherical-correction-survive-disk-integration),
which held the coupling direction fixed and used the origin sightline to
project flux onto the flat screen.
Raising the polar order from 12 to 18 for the large 119° disk and from
8 to 12 for the others moved every direct-face entry by less than 0.01 ppm.
The back-face entries moved by up to 1.6 ppm because that interference
oscillates rapidly with angle. The 64 and 96 point flight rules agreed to
0.00001 ppm in the far field at both points. One run took 44 s on four CPU
processes with 261528 KiB peak RSS in the largest process.

**Scope.** This supplies a phase-referenced vacuum field and a disk count for
one flight, line and energy. It retains the scorer's coupling, evaluated at
the line resonance. The mirrored emission lies about 150 rad off resonance
along the flight, so the back-face column is an estimate of size only.
The homogeneous index leaves out Bragg diffraction of the emitted wave,
surface roughness and the longitudinal source component, which enters at
order $\mu/2k$. The disk counts trace the field at the aperture and need no
positive ray law. They neither supply one nor bound the ensemble.

### Slab-face and distance terms over held-out primaries

Run `pixi run --locked python -m checks.cxr_interface_411 --ensemble` to sum
the same corrections over every flight and combined line of primaries 453–484.
Keep the 2.922 mm disk at 20 mm, the flight-incoherent policy and the five
250 eV bands. Each line keeps the scorer's resonance energy and coupling.
With $\cos\theta=|m_z|$, the relative changes to first order in $\delta$ are

$$
 \underbrace{4\delta\,\frac{\operatorname{Re}\sum_{s,p}a^*a_{\rm PXR}}
 {|a_s|^2+|a_p|^2}}_{\text{medium field}},\qquad
 \underbrace{-2\delta\tan\theta\,
 \frac{\operatorname{Re}(a_p^*a_m)}{|a_s|^2+|a_p|^2}}_{\text{internal }p\text{ axis}},\qquad
 \underbrace{-\delta\tan^2\theta\,\frac{\mu\bar z}{\cos\theta}}_{\text{longer absorbing path}},\qquad
 \underbrace{\frac{\delta}{\cos^2\theta}}_{\text{transmission}} .
$$

Here $a_s,a_p$ use vacuum axes, $a_m$ is the coupling along $\mathbf m$ and
$\bar z$ is the transmission-weighted mean depth on the flight. The
transmission change is the same for $s$ and $p$ at this order. Each term is
integrated over the line with $\delta(E)$ at the photon energy. This matters
because tails of lines centered below 250 eV contribute 4% of the 119° disk
count at 250–500 eV and 2% at 165°.

The scorer also freezes $\delta$ at the resonance when it forms the line
width. The dispersion column replaces the phase mismatch by the one that uses
$\delta(E)$ and integrates both line shapes on a 0.5 eV grid. For slowly
varying dispersion this is the ratio $D/J$ of the
[resonance derivation](../../validation/radiation-physics/xray-in-medium-resonance.md).

For the distance term, integrate the rim formula over energy. By Parseval's
theorem the phase gradient of one line reduces to $-k\bar{\mathbf r}$, with
$\bar{\mathbf r}$ the transmission-weighted centroid of its flight. Hence

$$
 \delta N=-\frac{\sin\theta_0}{L}\sum_\ell\oint
 \frac{dN_\ell}{d\Omega}\,\bar{\mathbf r}_\ell\cdot\hat\theta\,d\phi .
$$

To first order in $1/L$ this equals the count from straight rays leaving the
flight centroid. The equality holds for energy-integrated flight-incoherent
counts only. It assigns no exit position and does not apply at fixed energy.
Refraction corrections to the distance term are of order $\delta$ smaller
and are omitted.

The table gives changes in ppm of the angular count with one paired standard
error over primaries.

| Disk and band (eV) | Medium field | Internal axis | Absorbing path | Transmission | Dispersion | 20 mm | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 119°, 250–500 | +8494 | +6930 | −6112 | +9003 | −2 | −31 | +18282 ± 1914 |
| 119°, 500–750 | +3335 | +1737 | −2086 | +2753 | −430 | +14 | +5323 ± 298 |
| 119°, 750–1000 | +2355 | +1006 | −577 | +1862 | −475 | −31 | +4141 ± 33 |
| 119°, 1000–1250 | +842 | +690 | −245 | +1014 | −210 | −37 | +2053 ± 53 |
| 119°, 1250–1500 | +546 | +420 | −88 | +642 | −130 | −37 | +1353 ± 26 |
| 119°, 250–1500 | +2769 | +1425 | −1091 | +2346 | −427 | −25 | +4996 ± 671 |
| 165°, 250–500 | +6923 | +5024 | −294 | +3277 | −100 | +159 | +14988 ± 970 |
| 165°, 500–750 | +3318 | +1518 | −63 | +1084 | −348 | −39 | +5469 ± 90 |
| 165°, 750–1000 | +2723 | +1248 | −21 | +868 | −303 | −26 | +4488 ± 43 |
| 165°, 1000–1250 | +815 | +611 | −9 | +424 | −81 | −19 | +1740 ± 134 |
| 165°, 1250–1500 | +589 | +367 | −2 | +264 | −95 | −43 | +1079 ± 14 |
| 165°, 250–1500 | +3135 | +1575 | −58 | +1094 | −294 | −20 | +5432 ± 440 |

The broadband counts rise by 0.50 ± 0.07% and 0.54 ± 0.04%. Against the
illustrative 1% budget used above, both disks exceed it at 250–500 eV, with
1.83 ± 0.19% at 119° and 1.50 ± 0.10% at 165°. No other band does. The finite
distance contributes at most 0.016% in any band. For these two disks the
angular scorer is therefore limited by its treatment of the medium before
it needs a position law.

Five comparisons test the sums.

- The line records reproduce the band scorer to rounding, and the
  reconstructed $|a_s|^2+|a_p|^2$ matches the scorer to $10^{-5}$ per line.
- For the seed-411 flight with the (002) line on resonance, near 117.4°, the
  field, axis and path terms together agree with the full slab amplitude to
  within 0.5% of their sum and the transmission term to within 1%.
- A separate implementation written during validation gives the same
  broadband index terms to within 1.2 ppm. It also reproduces the direct-face
  changes of the single flight to 0.1 ppm. Both use the scorer's line records.
- For one flight displaced by 36 µm, the distance term matches a count over
  rays from the centroid to within 1%.
- Doubling the angular orders moved broadband totals by less than 0.3 ppm
  and every band total by less than 7 ppm. Halving the energy step moved
  broadband sums by less than 1 ppm on the disk axes.

The second-order remainder of $|t|^2$ at 250 eV is 0.03% for $\cos\theta=0.63$
and up to 0.07% for $\cos\theta=0.5$. It is far smaller at higher energies.
One run took 29 s on four CPU processes with 421964 KiB peak RSS in the
largest process.

**Scope.** These are corrections to the mean, not a bound on the model error.
The slab is homogeneous with flat faces. Roughness, back-face interference
and interference between flights are omitted. The single flight above puts
back-face interference below 2 ppm on the large disks. Terms of order
$\mu/2k$ from complex $\varepsilon_0$ are also omitted. Validation estimated
them at −39 and −51 ppm broadband and about −430 ppm at 250–500 eV on both
disks. The scorer also holds the PXR coupling at its resonance value across
each line. A crude $\chi\propto E^{-2}$ rescaling would move the 250–500 eV
count itself by roughly 20% to 30%, so the relative changes in that band rest
on a much less certain baseline.

Two-beam Bragg exchange cannot occur in this band. It needs a photon energy
of at least $\hbar c|\mathbf g|/2$, which is 1861 eV for (002), the shortest
allowed reflection. Waves scattered through other reflections without meeting
a Bragg condition are different. They change the amplitude by terms such as
$\chi_{\mathbf g'}\chi_{\mathbf g-\mathbf g'}/\chi_{\mathbf g}$, which are of the same
order as the index terms kept here.

### Why the medium factor stays separate

The [nonresonant multiwave calculation](../../validation/radiation-physics/cxr-nonresonant-multiwave.md)
for [#2185](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/2185)
supersedes the rough estimate that cut off small $\mathbf v\cdot\mathbf g$
and omitted $UU$. It retains the recoil gaps for both electron legs and
counts every placement of the two scatterings. It tests a smooth dielectric
and a model in which isolated atoms already include their own optical response.

For the 20 keV central ray, the h-BN (002) vacuum roots are 846.90 and
760.32 eV at 119° and 165°. At 50.25° crystal roll the real mean term
alone gives +2274 and +2865 ppm. Including virtual-field loss and the
two optical scatterings gives +8621 and +10096 ppm for a smooth medium,
or +1569 and +1912 ppm with the same atom removed. The atomic tables do
not determine which continuation to use for virtual photons. These are
line coefficients at fixed geometry, separate from the band averages above.

The mixed and static terms can reverse the change. For example, the
119° total in the isolated-site model changes from −23725 to +14291 ppm
between 23° and 41.5° roll. At zero roll a single outgoing diffraction
component exceeds the central component by a factor of 3.65. There the
nondegenerate expansion cannot supply a total.

Keep the medium-field comparison in {source}`checks/cxr_interface_411.py`.
The scorer still omits the prefactor, so the comparison counts it once.
A default change needs a matched atomic response, supported transverse
displacements and a coupled treatment where recoil gaps are small.
The finite-distance estimate above remains a separate effect.

### Sensitivity to a displaced image

How much weight in a displaced copy of this single-flight screen image
would change a disk count by 1%? Run
`pixi run --locked python -m checks.cxr_crossings_2078 --tails`.
Keep the same 850.6 eV field and translate the integration disk in its
plane. This is equivalent to shifting the intensity image the opposite
way. Mix intensities incoherently with weights $1-f$ and $f$. For a
shifted-to-centered count ratio $r$, the fractional change is $f(r-1)$.
The last column uses the largest absolute change among 32 equally
spaced shift directions starting along the polar tangent. A dash means
even complete replacement fell short of 1% on this grid.

| Disk radius | Shift (µm) | Sampled range of $r$ | Smallest $f$ for 1% |
| --- | ---: | ---: | ---: |
| 10 µm | 10 | 0.99773–4.1475 | 0.003177 |
| 10 µm | 50 | 0.99140–80.416 | 0.0001259 |
| 10 µm | 500 | 1.0252–8048 | 0.000001243 |
| 2.922 mm | 10 | 0.99941–1.00058 | — |
| 2.922 mm | 50 | 0.99695–1.00276 | — |
| 2.922 mm | 500 | 0.95452–1.01633 | 0.2199 |

For the 10 µm disk, evaluate the spherical field directly at each disk's
quadrature nodes to resolve the minimum. Increase squared-radius and
azimuth orders from 2×4 to 4×8. For the large disk increase the shared
Chebyshev order from 40 to 56 per axis. With the simultaneous increase
from 16 to 32 shift directions, the finite thresholds changed by less
than 0.05% relative. One CPU FP64 run took 18.90 s and 282788 KiB peak RSS including the sightline checks below.

At 500 µm, about 1.24 parts per million of displaced image weight can
change the weak-direct count by 1% in a tested direction. The large disk
would barely register that mixture. The 1% level is an illustrative
sensitivity target. These sampled directions give no continuous extremum
guarantee. The test supplies no probability of displacement, source
support, or bound on propagation error near the minimum. Translating
an image also leaves out changes in attenuation and formation that can
accompany changing the electron trajectory. Do not apply these thresholds
to the 32-primary band integral.

### Does the weak center persist across energies and primaries?

The same `--tails` run samples the production (002) angular spectrum
along the center and the sightlines through polar offsets of ±0.5 mm
at 20 mm. Entries are photons per incident electron per eV per sr.
Only the second column is monochromatic. The last three average
850.1–851.1 eV at 64 midpoints. The 250 and 1500 eV endpoints preserve
the original scorer's line selection and contribute no weight to the
average. Doubling the midpoint count from 32 changed each mean by less
than 0.08%.

| History and scoring policy | Center at 850.6 eV | Mean at −0.5 mm | Center mean | Mean at +0.5 mm |
| --- | ---: | ---: | ---: | ---: |
| First flight, coherent | 5.568e-13 | 1.296e-8 | 4.677e-11 | 5.861e-11 |
| First flight, flight-incoherent | 4.158e-14 | 1.296e-8 | 4.637e-11 | 5.924e-11 |
| Seed 411, flight-incoherent | 3.049e-12 | 1.297e-8 | 4.937e-11 | 6.249e-11 |
| Seeds 421–436, flight-incoherent | 5.028e-9 | 1.178e-8 | 5.061e-9 | 2.633e-9 |
| Seeds 437–452, flight-incoherent | 9.471e-9 | 8.972e-9 | 9.508e-9 | 5.474e-9 |

The coherent point reproduces the Fourier witness. The two scoring
policies differ strongly at the isolated minimum, so compare added
flights only within the flight-incoherent rows. Energy averaging alone
raises the coherent center by a factor of 84. In seed 411 the negative
offset still exceeds the center mean by a factor of 263. In the two
independent batches the ratios are 2.33 and 0.94. Neither batch has a
center minimum among these three directions. The single-flight example
remains a stress test. These small samples cannot establish population
contrast, a finite-disk response or an ensemble tail tolerance.

### A broadband weak-direct control on independent primaries

Use **165° at lab azimuth zero** as a low-yield angular control against
119° for the combined flight-incoherent h-BN benchmark. Run
`pixi run --locked python -m checks.cxr_aperture_411 --weak-direct`.
On seeds 421–436, scan polar angles from 15° through 165° in 15° steps
at fixed 0.066 sr. Select the lowest mean over 250–1500 eV before
evaluating either held-out batch. The winner is an endpoint of this
grid. No continuous optimum is implied.

The first two yield columns use identical angular acceptance. The next
two use the [slab support bounds](#even-ray-marginals-do-not-fix-the-disk-count)
for a 2.922 mm disk at 20 mm facing each axis. All yields are in units
of $10^{-9}$ photons per incident electron. The final column subtracts
the inner 119° cone from the outer 165° cone within each primary and
reports the mean and one standard error.

| Held-out seeds | 165° | 119° | Outer 165° | Inner 119° | Outer minus inner ± SE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 453–468 | 7.084 | 41.41 | 11.61 | 23.97 | −12.37 ± 0.48 |
| 469–484 | 7.739 | 44.33 | 12.60 | 25.67 | −13.08 ± 1.85 |

The 165° cone received 17.1% and 17.5% of the 119° yield. Even the
outer-to-inner ratios stayed below 0.50 in these samples, conditional
on positive straight rays from the slab. The contrast comes mainly from
750–1000 eV. In 500–750 eV the outer-minus-inner differences were
positive (+2.95 and +0.66 in the same units), so the geometric argument
cannot establish suppression in every band. This comparison establishes
neither a shadow nor a scattered yield.

Use 2×6 nodes in polar cosine and azimuth for selection. Increasing to
4×12 on held-out primaries changed each of the four full-band means by
less than 0.02%. The five adjacent 250 eV integrals summed over primaries
matched the full-band integral at each node within relative tolerance
$10^{-10}$. One CPU run took 7.69 s with 283792 KiB peak RSS.

### How tightly would the rays need to be confined?

Run `pixi run --locked python -m checks.cxr_aperture_411 --tolerance`.
Pool the same 32 held-out primaries (453–484) and fix both disk axes.
Use 1% of the centered disk count as an illustrative geometric error
budget. Under the [positive straight-ray assumption](#even-ray-marginals-do-not-fix-the-disk-count),
a centered 10 µm ball suffices for both sample means in each of the five
250 eV bands. At 15 µm the bounds cannot certify 1% in any of them.
A wider bound alone does not imply a larger actual error.

Loss and gain divide the mean inner shortfall and outer excess by the
mean center count, respectively, over 250–1500 eV. The last column gives
the mean and one paired standard error of outer minus 1.01 times center,
in $10^{-12}$ photons per incident electron. Negative values indicate
room left in the upper budget.

| Axis | Radius (µm) | Loss | Gain | Upper budget excess ± SE |
| ---: | ---: | ---: | ---: | ---: |
| 119° | 10 | 0.672% | 0.674% | −139.66 ± 8.62 |
| 119° | 15 | 1.007% | 1.012% | +5.20 ± 0.38 |
| 165° | 10 | 0.756% | 0.760% | −17.79 ± 1.06 |
| 165° | 15 | 1.133% | 1.141% | +10.47 ± 0.45 |

The largest 10 µm gain was 0.782% at 165° in 750–1000 eV.
Refining each disjoint angular region from 2×6 to 4×12 nodes changed
each band’s loss and gain by less than 0.013 percentage points.
One CPU run took 19.78 s with 289552 KiB peak RSS. Neither radius is a
measured source extent. A field calculation would still need to account
for tails outside the ball and diffraction before using this budget.

## Executable bookkeeping probe

`checks/cxr_boundary_contract_411.py` supplies an **analysis-only** discrete
surface representation and Philox cell sampler. Its checks in
`tests/checks/test_cxr_boundary_contract_411.py` cover outward crossings,
nonnegative measure, per-primary conservation, correlated cell sampling,
PXR/CBS interference as an algebraic counterexample, trace-preserving optional
polarization, and fail-closed inputs. It deliberately **does not** generate
CXR boundary cells, execute #341 photon transport, approximate internal
formation, or assign a validation-ledger status. The simple synthetic source
cannot establish that a physical positive boundary radiance exists.

## Gates and next slices

| Gate | Required evidence / decision | Current state |
| --- | --- | --- |
| `cxr-boundary-photon-source` | Derive actual outgoing surface intensity/coherency for a physical flight; prove positivity in the admitted coarse-grained regime; reproduce all-face angular marginal in vacuum and single-flight limits | **Proposed, unverified**; sharp Wigner law excluded for the trial field, [slab-face field](#refraction-and-diffraction-through-the-slab-face) computed for one flight, [first-order disk corrections](#slab-face-and-distance-terms-over-held-out-primaries) for 32 primaries, coarse graining open |
| PXR/CBS polarization | Retain the combined per-polarization amplitude before reduction; basis-rotation and trace-to-scalar checks | [Angular Stokes parameters](../../validation/radiation-physics/cxr-stokes-output.md) do not determine surface coherency |
| Downstream-scatter increment | Fixed foil optical depths, ordinary-hit direct/redistributed/fluorescence tallies, off-cone injection and aperture-normalization comparison | [Axial optical depths measured](cxr-carbon-first-interaction-411.md), physical redistribution open |
| `cxr-photon-detector-estimator` | Derive conditional estimator with proven no-overlap zero-collision partition; compare matched confidence intervals and wall time against ordinary hits | [Anchored for one synthetic interaction](../../validation/detectors/cxr-photon-detector-estimator.md) with [cost comparison](cxr-carbon-first-interaction-411.md#synthetic-disk-comparison-2080). Physical source open. |
| `cxr-internal-source-coarse-graining` | Compare formation length, attenuation and interaction lengths; demonstrate local/nonlocal wave-to-ray boundary, or explicitly decline | [Local number rate rederived](../../validation/radiation-physics/cxr-internal-source-coarse-graining.md). No local spectral birth law admitted. |
| Recoil/energy feedback | Integrate full-angle $\int E\,dN$ and compare with trajectory-sensitive observables, without duplicate weighted energy debits | [Conditional energy balance rederived](../../validation/radiation-physics/cxr-intrinsic-event-feedback.md). [Feedback disabled](cxr-intrinsic-event-feedback.md#missing-inputs). |

No physical boundary source can be promoted until a model and
independent derivation exist; future claim promotion follows the
[validation methodology](../../validation/methodology.md). Use measured
CPU/device runtime, electron/photons seeds and populations, warmup, elapsed
times, memory and uncertainty when claiming performance. The current
angular line evaluator repeats angular scoring, **not** electron transport,
so compare at matched uncertainty rather than counting M directions as M
full electron simulations.
