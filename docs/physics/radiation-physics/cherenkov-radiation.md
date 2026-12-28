# Bulk Cherenkov radiation (Frank–Tamm)

Standalone internal source term for conventional Cherenkov emission of one
charged particle in a homogeneous, isotropic, weakly absorbing dielectric
(#587). The dielectric response is an explicit input. Entry point:
`pyrite.montecarlo.spectrum.cherenkov.frank_tamm_yield`. The internal source
along transported tracks is described in
[integration along transported tracks](#integration-along-transported-tracks).
For escape and detector response through a finite window, see the
[separate joint-field calculation](#scope-boundary).

## Source equation

`Validation: frank-tamm-homogeneous-dielectric`

A particle of charge $ze$ moves at constant speed $\beta c$ along a straight
line through an unbounded nonmagnetic medium with relative permittivity
$\varepsilon(E)$. With the passive $e^{-i\omega t}$ convention
($\operatorname{Im}\varepsilon\ge0$) the refractive index is
$n(E)=\operatorname{Re}\sqrt{\varepsilon(E)}$ (principal root). The photon
yield per unit path and photon energy is the Frank–Tamm result
(Frank and Tamm 1937; Jackson, *Classical Electrodynamics*, 3rd ed., §13.5):

$$
\frac{d^2N}{dx\,dE}=\frac{\alpha z^2}{\hbar c}
\left(1-\frac{1}{\beta^2n^2(E)}\right)\Theta\bigl(\beta n(E)-1\bigr),
\qquad
\cos\theta_C(E)=\frac{1}{\beta n(E)} .
$$

$\alpha/\hbar c=369.81\ \mathrm{eV^{-1}\,cm^{-1}}$. All photons of energy $E$
lie on the cone $\theta=\theta_C(E)$ about the velocity, so the angular
density is $d^3N/dx\,dE\,d\theta=(d^2N/dx\,dE)\,\delta(\theta-\theta_C)$.
The equivalent form $1-1/(\beta^2n^2)=\sin^2\theta_C$ is the usual one.

`frank_tamm_yield(passage, energy_eV, epsilon)` returns a
`BulkEmissionYield`: `yield_per_m_per_eV` (photons m⁻¹ eV⁻¹), the cone
`cos_theta`/`theta_rad` (NaN below threshold), `above_threshold`,
`photons_per_eV()` for the `ChargedPassage.path_length_m`, and
`angular_histogram(theta_edges_rad)`, which deposits each energy's yield in
the polar bin holding $\theta_C$. `epsilon` is an array broadcastable to the
energies or any object with an `epsilon(energy_eV)` method, such as
`materials.optical.OpticalResponse`.

## Threshold and dispersion

The threshold is local in energy: photons of energy $E$ are emitted only
where $\beta n(E)>1$, i.e. $\beta>\beta_t(E)=1/n(E)$
(`cherenkov_threshold_beta`). In a dispersive medium the emitted band is
therefore the set of energies where $n(E)>1/\beta$, not a single cut on
$\beta$. Exactly at $\beta n=1$ the yield is zero, and just above it rises
linearly, $\sin^2\theta_C\approx2(\beta n-1)$. Media with $n\le1$ (vacuum,
or X-ray energies where $\varepsilon=1-\delta$) never radiate.

## Assumptions and validity

- Unbounded homogeneous isotropic nonmagnetic medium ($\mu=1$), scalar
  local permittivity.
- Constant $\beta$ along a straight path, no recoil
  ($E\ll\beta\gamma mc^2$). Slowing down along transported rows is
  integrated as described in
  [integration along transported tracks](#integration-along-transported-tracks).
- Weak loss: the loss tangent $\operatorname{Im}\varepsilon/\operatorname{Re}\varepsilon$
  must not exceed `max_loss_tangent` (default $10^{-3}$). Absorption enters
  only through $n=\operatorname{Re}\sqrt\varepsilon$, which differs from
  $\sqrt{\operatorname{Re}\varepsilon}$ only at second order in the loss
  tangent. The absorptive corrections to the lossless Frank–Tamm form are
  not modelled; the gate bounds them to $O(\tan\delta)$ away from threshold.
  The sharp lossless threshold is kept, although loss smears it over
  $|\beta n-1|\lesssim\tan\delta$. Larger loss tangents, active media
  ($\operatorname{Im}\varepsilon<0$) and $\operatorname{Re}\varepsilon\le0$
  are refused.
- The result is an *internal source yield*. Photon absorption along the
  emission path, refraction or total internal reflection at the exit face,
  and detector response are not included.

## Integration along transported tracks

`Validation: cherenkov-track-integration`

`pyrite.montecarlo.spectrum.cherenkov_tracks.cherenkov_track_source` applies
the source equation along electron and positron histories transported with
`energy_model="midpoint"` (#692, stage 2). It is still an *internal* source:
no absorption, boundary or detector factor.

**Row model.** A midpoint transport row is a straight piece of track of length
$L$ along a constant direction. Its kinetic energy falls continuously from
`E_start_keV` to `E_end_keV`; hard collisions and radiative losses sit
between rows ([row events](../beam-transport/transport-outputs.md#row-events-and-physical-segments)).
The stored endpoints support only one interpolation inside a row, so kinetic
energy, and hence $\gamma=1+T/mc^2$, is taken linear in path length
$s\in[0,L]$. With $1/\beta^2=\gamma^2/(\gamma^2-1)$ the row yield is

$$
\frac{dN_r}{dE}=\frac{\alpha z^2}{\hbar c}\,\frac{L}{|\gamma_1-\gamma_0|}
\int_{\max(\gamma_{\rm lo},\gamma_t)}^{\gamma_{\rm hi}}
\left(1-\frac{\gamma^2}{(\gamma^2-1)\,n^2(E)}\right)d\gamma,
\qquad
\gamma_t(E)^2=\frac{n^2}{n^2-1},
$$

where $\gamma_{\rm lo},\gamma_{\rm hi}$ are the smaller and larger endpoint
values and $\gamma_t$ is the threshold Lorentz factor at that photon energy
($\beta n=1$). There is no emission where $n\le1$. Because
$\gamma^2/(\gamma^2-1)=1+1/(\gamma^2-1)$, the primitive is

$$
\int\left(1-\frac{\gamma^2}{(\gamma^2-1)n^2}\right)d\gamma
=\gamma-\frac{1}{n^2}\left(\gamma+\frac12\ln\frac{\gamma-1}{\gamma+1}\right).
$$

The code evaluates the mean of the integrand over the clipped interval with
`log1p`, so that short or nearly constant-speed rows lose no precision. The
$\gamma_0=\gamma_1$ limit is the constant-speed yield times $L$.

**Properties.** The threshold is resolved exactly inside a row, separately at
each photon energy. The integral is additive: splitting a row at any
interior point of its linear interpolation leaves the sum unchanged, so
numerical substeps (`SUBSTEP`/`DELTA` rows), row order and batching cannot
double count. Rows of other layers, zero-length rows and rows below every
in-band threshold contribute nothing.

**Population.** The result is in photons per eV per incident primary. The
denominator is the caller's incident count, including primaries that never
radiate. Secondary electrons (`generation > 0`) and transported positrons
(`launch_kind = 3`) are analog tracks of their primary's history; they add
with $z^2=1$ and are not separate denominators. The primary-only share is
kept separately. Only transported tracks radiate. Delta rays deposited
locally contribute no light: those below `secondary_threshold_eV`, or all of
them without secondary transport. For MeV electrons in thick radiators this
can underestimate the yield at the percent level.

**CSDA limit.** Under continuous slowing down a history that stops in the
medium travels $ds=dT/S(T)$, whatever its scattering, so its yield is
$\int Y(T)/S(T)\,dT$ with $Y$ the band-integrated constant-speed yield. A
thick fused-silica slab test reproduces this to $10^{-4}$ (observed
$4\times10^{-6}$) from real transported rows. The interpolation error of a
row is second order in its fractional energy loss, so the total error is
$O(L^2)$, the same order as the transport's midpoint-RK2 rows. Typical flights lose much less
than 1 %, and refining long lossy flights with `subdivide_flights`
converges monotonically.

**Gates.** The scorer refuses frozen-energy rows, which carry no
`E_end_keV`. It also refuses grooved and channeling-zone rows, and a photon
grid outside the medium's bound band ([per-medium binding](../../research/physics/production-cherenkov.md#per-medium-binding)).
Transport does not feed Cherenkov emission back into the charged track, so
the in-band optical energy may be at most `max_energy_fraction` (default
$10^{-2}$) of the soft loss of the scored rows. A typical value is
$2\times10^{-4}$ for fused silica at 1.5–3.5 eV. Single-photon recoil
requires the largest photon energy to be at most `max_recoil_fraction`
(default $10^{-3}$) of the smallest radiating kinetic energy. Optical bands
are about $10^{-5}$ of the ~0.18 MeV threshold. The scorer draws no random
numbers.

## Limiting cases

- Nondispersive medium: the yield is flat in energy,
  $369.81\,z^2\sin^2\theta_C$ photons eV⁻¹ cm⁻¹.
- $\beta\to1$: $\cos\theta_C\to1/n$, the maximum cone angle.
- $\beta\le1/n$ or $n\le1$: zero yield, no cone.
- Charge enters as $z^2$; its sign does not.

## Scope boundary

The local source above measures **internal production**. For an experimental
end-to-end prediction, use the [calibrated silica disk workflow](../../guides/cherenkov-observation.md).
A joint calculation treats both vacuum legs, interface and trajectory
radiation and repeated internal reflections coherently within a passage.
The detector receives the signed normal flux of the propagated field.
Above threshold the Cherenkov contribution interferes with the other
amplitudes. Below threshold the interfaces can still radiate.

The [ownership derivation](../../validation/radiation-physics/cherenkov-tr-component-accounting.md)
explains why the selector forbids standalone [planar TR](optical-transition-radiation.md)
and keeps the bulk diagnostic outside escaped totals. The
[domain and accuracy limits](../../research/physics/production-cherenkov.md)
restrict detector predictions to two windows on a lossless disk. Strong
absorption and resonant X-ray Cherenkov emission near absorption edges
require a different treatment of the complex susceptibility. See
[photon escape and dispersion](photon-escape-and-dispersion.md) and the
[Be and Si edge study](../../research/physics/xray-cherenkov.md) for the
separate research calculation.

## Validation

Analytic checks (`tests/montecarlo/spectrum/test_cherenkov.py`): prefactor,
nondispersive closed form and cone, $z^2$ scaling, threshold and linear
onset, vacuum and $n<1$, $\beta\to1$ cone, a dispersive closed-form band
integral, per-energy threshold, weak-loss continuity, and refusals.
Independent Monte Carlo reference: Geant4 11.4.2 `G4Cerenkov`
(`checks/cherenkov_geant4`, compared in
`tests/montecarlo/spectrum/test_cherenkov_geant4_reference.py`). Ledger:
[`frank-tamm-homogeneous-dielectric`](../../validation/ledger-core-coherent-physics.md#frank-tamm-homogeneous-dielectric).

Track integration (`tests/montecarlo/spectrum/test_cherenkov_tracks.py`):
the closed form against fine quadrature across a dispersive threshold, exact
split, permutation and batch additivity, zero-length, subthreshold,
other-layer and vacuum limits, positron charge and primary/secondary
population, the CSDA limit on transported fused-silica histories,
subdivision convergence, and refusals. Ledger:
[`cherenkov-track-integration`](../../validation/ledger-core-coherent-physics.md#cherenkov-track-integration).
