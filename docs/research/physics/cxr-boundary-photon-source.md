# PXR/CBS boundary photon source: flight sampling and boundary limits (#411)

**Status:** Research contract and escaped-yield pilot, not a physical CXR
sampler, photon-transport handoff, or physics validation. The first slice used
`main` at `e7a9c84f` (2026-11-09). No production defaults, spectral outputs,
validation statuses, or photon-tracker admissions change. This is the
reference-surface branch of [#411](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/411),
not a restart of [#341](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/341).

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

### Driver decision

Keep the direct bremsstrahlung path unchanged. A future opt-in implementation
would key a separate stream by run seed, global primary and physical flight,
carry the sampled direction and unfinished formation across yields, then
commit at most one weighted record per flight for this estimator. Reserve
capacity for coincident terminal and hard-photon records or resume with a
pending record exactly once. Test forced yields against full rows. Current
sparse records alone cannot recover discarded flights. The pilot rejects
substeps and uses one primary only. Before CUDA integration, compare a
resonance-aware proposal with full scoring at matched uncertainty. Physical
events additionally require an intrinsic emission law, a propagation model
and a validated stopping partition. The reference-surface analysis
remains relevant for finite-distance observables.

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

The next physical input is a phase-referenced outgoing field or independently
justified joint crossing law. Test any proposed spatial and angular smoothing
against finite-aperture field propagation and the escaped angular bins at
the same resolution before sampling. Until then the disk response, scattered
yield and benefit of tracking remain undetermined. The closed
[#527](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/527)
line-kinematics results supply no correlated event law or stopping partition.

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
| `cxr-boundary-photon-source` | Derive actual outgoing surface intensity/coherency for a physical flight; prove positivity in the admitted coarse-grained regime; reproduce all-face angular marginal in vacuum and single-flight limits | **Proposed, unverified**; synthetic bookkeeping only |
| PXR/CBS polarization | Retain the combined per-polarization amplitude before reduction; basis-rotation and trace-to-scalar checks | **Not implemented** |
| Downstream-scatter increment | Fixed foil optical depths, ordinary-hit direct/redistributed/fluorescence tallies, off-cone injection and aperture-normalization comparison | [Axial optical depths measured](cxr-carbon-first-interaction-411.md), redistribution open |
| `cxr-photon-detector-estimator` | Derive conditional estimator with proven no-overlap zero-collision partition; compare matched confidence intervals and wall time against ordinary hits | **Proposed, unverified** |
| `cxr-internal-source-coarse-graining` | Compare formation length, attenuation and interaction lengths; demonstrate local/nonlocal wave-to-ray boundary, or explicitly decline | **Deferred** |
| Recoil/energy feedback | Integrate full-angle $\int E\,dN$ and compare with trajectory-sensitive observables, without duplicate weighted energy debits | **Deferred**, coordinate with #527 |

No new physics validation record is added until a physical model and
independent derivation exist; future claim promotion follows the
[validation methodology](../../validation/methodology.md). Use measured
CPU/device runtime, electron/photons seeds and populations, warmup, elapsed
times, memory and uncertainty when claiming performance. The current
angular line evaluator repeats angular scoring, **not** electron transport,
so compare at matched uncertainty rather than counting M directions as M
full electron simulations.
