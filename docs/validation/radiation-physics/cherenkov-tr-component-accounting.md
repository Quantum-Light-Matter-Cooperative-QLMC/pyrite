# Optical source ownership and energy screening

Validation: cherenkov-tr-component-accounting

## Coherent ownership

Consider independent electrons crossing a transparent, reciprocal silica layer
of thickness $1\,\mu\mathrm{m}$ in vacuum, with $n=1.46$ over $1.5$–$3$ eV.
Treat each trajectory as a prescribed current, including its two exterior
legs. {cite:t}`chi2025`, Eq. (2), give the straight-path reciprocity integral. Strip off the common far-field
prefactor and normalize the reciprocal field $\mathbf f_m$ of each detected
mode $m$ to unit incident field. Substituting the point current gives a
length amplitude for path $h$. Here both the current and reciprocal
field use the conjugate phase convention relative to the
[joint-field derivation](cherenkov-joint-slab-field.md).

$$
a_{hm}=\int_{-\infty}^{\infty}
\mathbf f_m(\mathbf r_h(t),\omega)\cdot\mathbf v_h(t)
\,e^{-i\omega t}\,dt .
$$

For uniform axial speed $v$, a reciprocal plane-wave component with axial
projection $b_j e^{ik_{zj}z}$ contributes on $[z_j,z_{j+1}]$

$$
a_j=b_j\frac{e^{i q_j z_{j+1}}-e^{i q_j z_j}}{i q_j},
\qquad q_j=k_{zj}-\omega/v .
$$

The limit at phase matching is $b_j(z_{j+1}-z_j)$. Otherwise each internal
endpoint occurs twice with opposite signs. With adiabatic convergence on the
exterior legs, uniform subluminal motion in vacuum gives perfect cancellation.
At an interface the reciprocal wave coefficients and phase mismatches change.
Summing the incident, reflected and transmitted terms leaves precisely the
interface amplitudes of the straight planar problem. They can survive even
when $\beta n<1$, where $\beta=v/c$. For a bent trajectory the same integral
also contains contributions from velocity changes. Conjugating both wave
and current phases leaves every intensity unchanged.

To see the overlap, call the interface contribution $T$ and write the
remaining amplitude as $C$ in one mode. The observable contains
$\lvert C\rvert^2+\lvert T\rvert^2+2\operatorname{Re}(CT^*)$.
Adding standalone transition radiation (TR) counts $\lvert T\rvert^2$
twice. In the straight, purely interfacial limit the duplicated intensity
would give twice the correct signal and adding identical amplitudes would
give four times the signal. A finite disk changes the boundary solution,
but supplies no independent second current. Refusing separate TR even
on another grid is a conservative choice for this passage.

### Straight crossing below and above threshold

As a check, take a normally incident electron of fixed speed and a vacuum
observation direction $(0.6,0,0.8)$ at 2.25 eV. Only the in-plane
polarization contributes. At each face match tangential electric and
magnetic fields for the reciprocal unit incident wave, one reflected wave,
two film waves and one transmitted wave. For tangential electric
amplitude $b_x$ in a medium of relative permittivity $\epsilon$, use
$u=k_z/k=\pm\sqrt{\epsilon-0.6^2}$ and $k=\omega/c$. The axial electric
amplitude entering the primitive is $-0.6 b_x/u$. The tangential magnetic
amplitude in vacuum-impedance units is $\epsilon b_x/u$.

With photon energy $E=\hbar\omega$ and fine-structure constant $\alpha$,
the positive-frequency far-field flux from Chi's prefactor divided by
$E$ gives $\alpha k^2\lvert a\rvert^2/(4\pi^2 E)$ photons/(eV sr). Solving the
four matching equations and summing the endpoint primitives gives
$2.25860454\times10^{-4}$ at 175 keV and $7.22384994\times10^{-4}$
at 230 keV. The first case has $\beta n=0.97408$. Its finite signal
would be counted twice if one added the planar stack result.

The joint and standalone solvers agree with this calculation to within
$10^{-14}$ relative error when each uses its own rounded constants.
Using $hc=1239.84198$ eV nm for the joint field and
$\hbar c=197.3269804$ eV nm for the stack explains their
$1.1\times10^{-8}$ relative difference. These are fixed-speed field
checks only. A production history with zero continuous loss would fail
the disk energy screen.

## Normalization and acceptance

Let $w_{h,D}(E)$ be the outward spectral energy in eV per eV from the
coherent field of history $h$ in the downstream modes $D$. The photon
density per incident primary, for photon energy $E=\hbar\omega$ in eV, is

$$
S_D(E)=\frac{1}{N E}\sum_{h=1}^N w_{h,D}(E).
$$

The model drops cross terms between histories, as for independent random
arrival phases. It predicts no coherent enhancement across a bunch.
Two copies of a history give the same mean. Combining their amplitudes
before squaring would double that mean. Count all $N$ primaries, including
those with zero bulk yield. Repartitioning complete histories into blocks,
querying extra directions or reading the same passage from disk cannot
change this denominator.

Apply the local Frank–Tamm number yield in PDG Eq. (34.43){cite:p}`zyla2020passage`
to obtain the internal diagnostic,

$$
S_{\rm int}(E)=\frac{\alpha}{N\hbar c}
\sum_h\int_{\rm layer}\max\!\left(0,1-\frac{1}{\beta_h(s)^2 n(E)^2}\right)ds .
$$

Here $s$ is arc length.
With $\hbar c=197.327\,\mathrm{eV\,nm}$, straight $1000$ nm tracks at
$\beta=0.5$ and $0.8$ give zero and $0.0098733$ photons/eV, respectively.
This diagnostic supplies no additional outward flux and cannot gate TR.

Evaluate the same passage with the finite detector acceptance to get
$S_A$ in photons/eV per primary. For a bunch of charge magnitude $Q$ in C,
elementary charge $e$ in C, spectral absorptance $\eta$ and isolated-pulse
gain $G$ in V/J, the linear expected voltage is

$$
V=G\,\frac{Q}{e}\,(1.602176634\times10^{-19}\,\mathrm{J/eV})
\int_{1.5\,\mathrm{eV}}^{3\,\mathrm{eV}}\eta(E)\,E\,S_A(E)\,dE .
$$

Zero absorptance or zero charge gives zero voltage. Neither changes a
per-primary source spectrum. A repetition rate converts energy to average
power only. Both the aperture and detector project the same radiation.

## Passage budget

Integrate Poynting's theorem ({cite:t}`jackson1999classical`, §6.7)
over space and time. In a stationary passive system,
separate material work from the work of the prescribed current.
For a common frequency band, after consistent subtraction of the
charge's carried field, energy supplied by the current equals outgoing
flux plus energy retained or dissipated. For exact propagating vacuum
face energies $W_\pm$ and the remaining contribution $R$,

$$
W_{\rm supplied}=W_++W_-+R
\le \widehat W_+ + \widehat W_- + B = U,
\qquad
B\ge R+\sum_{\pm}\lvert W_\pm-\widehat W_\pm\rvert.
$$

The last condition suffices for numerical estimates $\widehat W_\pm$.
Use disjoint channels. Count guided energy once, whether retained or
escaping laterally. Even zero absorption leaves that channel open.
An internal production estimate and a detector projection describe
stages of the same radiation and supply no extra outward flux.

All terms are eV per passage. For study tolerances $f,g$, compare
$U\le f L_{\rm soft}$ and $E_{\max}\le g K_{\min}$ before averaging,
where $L_{\rm soft}$ is continuous loss, $E_{\max}$ the band ceiling
and $K_{\min}>0$ the minimum kinetic energy. Multiplication avoids
division by zero and permits zero bound at zero loss. These dimensionless
cuts screen energy and recoil scales. Poynting balance alone supplies
neither their values nor a proof of trajectory accuracy.

## Implementation comparison

{source}`src/pyrite/_numerics.py::Physics` rejects the history, bunch
and two-beam TR selections. At the resolved case boundary,
{source}`src/pyrite/montecarlo/runner/cherenkov_emission.py::validate_optical_case`
checks the characteristic and continuum supports through
{source}`src/pyrite/montecarlo/spectrum/_cherenkov_accounting.py::require_optical_ownership`.
CXR must be off. Coupled radiative stopping has unresolved support in
this band, so only uncoupled transport is admitted.

The optical band must be disjoint from the full support of other sources.
For a nodal continuum use the first and last nodes. For characteristic
bin means use the outer edges. With centers $E_0,E_1,\ldots,E_m$ these
are $\max(0,E_0-(E_1-E_0)/2)$ and $E_m+(E_m-E_{m-1})/2$.
The guard rejects even a shared endpoint. For example, centers of 4, 8
and 12 eV yield a first edge of 2 eV, and centers of 30, 100 and 200 eV
yield a first edge of zero. Both configurations failed before transport.
Centers of 4, 6 and 8 eV touched the band at 3 eV and failed too.
Centers of 4, 5 and 6 eV passed with a first edge of 3.5 eV.

`_joint_energy_bound_eV` requires finite nonnegative face energies,
residual bound and soft loss, then tests the sum and the photon ceiling
with $f=0.01$ and $g=0.001$. For the policy fixture the sum is
$0.5+0.125+0.375=1$ eV against 100 eV loss, and 3 eV against
3000 eV kinetic energy reaches the recoil cut exactly. Both equalities
pass. At 2999 eV the recoil limit falls to 2.999 eV and fails.
A missing residual bound raises even if both face energies are known.

In production the [finite disk screen](cherenkov-disk-feedback.md)
bounds the entire band by 4.60 eV per passage. It sets both explicit face
terms to zero and uses this bound as the entire remainder. The first cut
therefore requires at least 460 eV of continuous loss for **each** history.
The [infinite-film estimate](cherenkov-joint-slab-field.md) for downstream
propagating photons is a separate observable. Its hemisphere integral
excludes guided, evanescent and rim contributions. It is never added to
the disk bound.

{source}`src/pyrite/montecarlo/runner/cherenkov_emission.py::OpticalScorer.add`
checks consecutive primary IDs and complete crossings. It converts Å to
metres and kinetic keV to eV for the internal integral. The
[downstream integration](cherenkov-joint-face-energy.md) squares the
coherent field in each polarization and integrates over solid angle.
The aperture calculation propagates those modes before integrating
normal Poynting flux across a rectangle at 1 or 2 µm beyond the exit.
{source}`src/pyrite/montecarlo/runner/cherenkov_emission.py::OpticalScorer.result`
divides the three sums by the same incident count. Only `collected`
is multiplied by the physical bunch population. Only `optical_joint`
enters `downstream_eV_per_primary`.

## Numerical and workflow checks

For the two-leg fixture in
{source}`tests/montecarlo/spectrum/test_cherenkov_plane.py::_passage`,
use the 2 µm window, a 1 pC pulse, absorptance rising linearly from 0.25 to
0.75 and gain $10^8$ V/J. The table gives densities per incident primary
at 2.25 eV and voltage integrated over the full band.

| Incident energy (keV) | Internal (photons/eV) | Downstream (photons/eV) | Window (photons/eV) | Voltage (nV) |
| --- | --- | --- | --- | --- |
| 175 | 0 | 0.000497980 | 0.000170442 | 29.1159 |
| 230 | 0.00388384 | 0.00181648 | 0.000519702 | 96.6268 |

An independent weighted sum of the 33 window samples, half weight at
each endpoint and spacing $1.5/32$ eV, reproduced each voltage to
$10^{-14}$ relative precision, allowing for FP64 summation order.
At 230 keV two identical histories in separate blocks gave exactly
the same three densities and voltage as one history. Setting either
charge or absorptance to zero preserved the densities and gave zero
voltage. These checks exercise normalization with synthetic inputs.
They establish no experimental accuracy for the detector.

### Regression coverage

- {source}`tests/montecarlo/spectrum/test_cherenkov_field.py` compares
  polarized intensities with the planar stack and checks a subthreshold
  half-wave film.
- {source}`tests/campaign/test_cherenkov_production.py` checks preflight,
  the two-history and dark limits, and live versus saved spectra. Two
  observation directions share one optical score. Streaming complete
  primaries with a one-row block target preserves the content digest.
  Reuse of an exported NPZ fails if either the characteristic centers
  or bin edges enter the optical band.
- {source}`tests/checkpoint/test_optical.py` checks both the declared
  TR policy and an injected `spec_transition` companion. Full and
  selected checkpoint reads reject the companion after joining
  components. Results, cache reuse and partial merges enforce the same
  exclusion. Overlapping line and continuum repair targets fail before
  modifying the record.
- {source}`tests/observations/test_optical.py` checks that a spatial
  result shares the optical score, refuses a second TR spectrum and
  uses the stored window spectrum for recalibration.

**Verdict at `97bdb6ab4`.** Rederived for one coherent field per
passage and incoherent averaging across incident primaries. The
implementation preserves the source exclusions and counts the
downstream energy once across the tested workflows. The energy cuts
and the infinite-film approximation retain the limits stated above.
