# Intrinsic PXR/CBS as a physical interaction (#2079)

**Decision.** Do not sample intrinsic PXR/CBS as an electron-transport event, and
keep recoil feedback disabled. Two results lead there.

- The line-integrated photon **number** has a local rate along the track. The
  photon **energy** does not. The amplitude does
  not select a joint law for birth time and energy within one flight, and no
  nonnegative law bilinear in the field has both marginals for every flight.
- In the 921 nm h-BN benchmark the (00l) photons carry 0.014 eV per primary,
  against 2785 eV of collision loss on the same rows. In the default coupled
  transport, the orientation-mean CBS part is already debited through the
  tabulated bremsstrahlung stopping. The benchmark rows are uncoupled and debit
  collision loss only.

This page covers branch (C) of
[#411](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/411).
The weighted escaped marks of the
[flight sampler](cxr-boundary-photon-source.md#sampling-a-completed-flight-before-discarding-its-rows)
stay energy-neutral estimators of a mean. No production transport, default or
data changes. Reproduce the numbers with
`pixi run --locked python -m checks.cxr_intrinsic_feedback_2079` (CPU FP64,
about one minute, released tables).

## Length scales in the benchmark

20 keV electrons, 9210 Å h-BN, tilt 17°, azimuth 130°, eight lockstep primaries
(seeds 421–428, midpoint energy, uncoupled radiation, 334 unsplit flights).
Photon lengths use the entrance direction and the 119° axis.

| Line | Energy (eV) | Phase length (Å) | Absorption (Å) | Rayleigh (Å) | Compton (Å) | Extinction (Å) | Born parameter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (002) | 855 | 0.55 | 11,900 | 3.4e7 | 4.4e9 | 4,690 | 7.3e-5 |
| (004) | 1710 | 0.28 | 82,400 | 4.3e7 | 1.4e9 | 15,800 | 1.1e-5 |
| (006) | 2565 | 0.19 | 269,000 | 5.7e7 | 8.1e8 | 33,500 | 3.4e-6 |
| (008) | 3421 | 0.14 | 634,000 | 7.4e7 | 6.0e8 | 54,400 | 1.6e-6 |

Phase length is $\beta/[k(1-\beta\hat{\mathbf v}\cdot\hat{\mathbf n})]$.
Absorption, Rayleigh and Compton lengths are inverse EPDL independent-atom
rates. Extinction length and Born parameter come from `kinematic_validity`.

Flights have a mean length of 244 Å and a path-weighted mean of 447 Å, which is
far longer than the 3.33 Å (002) spacing. Three regimes follow.

- **Local rate.** Justified for the line-integrated number, below.
- **Completed-flight law.** Needed for the energy. The line width is set by the
  whole flight, with relative full width $0.886/N$ for $N$ crossed periods.
- **Coherent propagation.** The emitted photon leaves the kinematic regime only
  near a Bragg direction. The Born parameter at 119° is below $10^{-4}$, but
  the (002) extinction length is shorter than both the slab and the absorption
  length. A photon emitted into a Bragg direction can therefore be diffracted
  before it escapes.

Lattice diffraction and independent-atom scattering are separate responses.
Rayleigh and Compton removal is about 2800 times weaker than absorption at
(002). It carries no interatomic phase, so it cannot stand in for Bragg
exchange inside the crystal.

## What is local

Use transport time in Å ($ct$), one reflection $\mathbf g$, one polarization and
a coupling $A(t)$ that is constant in frequency across its line. With
$\omega$ as a vacuum wavenumber and $D=1-\mathbf v\cdot\hat{\mathbf n}>0$, the
field of a prescribed track is

$$
 a(\omega)=\int A(t)\,e^{-i\mathbf g\cdot\mathbf r(t)}e^{i\omega s(t)}\,dt,
 \qquad s(t)=t-\hat{\mathbf n}\cdot\mathbf r(t),\quad \frac{ds}{dt}=D(t).
$$

Since $v<1$, $s$ increases monotonically along any track, across scattering
events included. Change variable to $s$ and apply Parseval over all $\omega$:

$$
 \int_{-\infty}^{\infty}|a(\omega)|^2\,d\omega
 =2\pi\int\frac{|A(t)|^2}{D(t)}\,dt .
$$

The phase $\mathbf g\cdot\mathbf r$ cancels. So does every interference term
between flights, because disjoint time intervals map to disjoint intervals of
$s$. With the line prefactor $\alpha\omega/(4\pi^2)$ evaluated at the
resonance $\omega_g$, the photon number per steradian and unit transport time is

$$
 \frac{d^2N}{d\Omega\,dt}=\frac{\alpha}{2\pi}\,
 \frac{\omega_g|A|^2}{D},
$$

summed over polarizations. The PXR and CBS amplitudes are added inside $A$
first. Exact recoil replaces $D$ by the recoil slope of
`line-recoil-in-medium-root`. Source: the finite-time field of Feranchuk et al.
(2000) as used in `coherent-formation-absorption`, plus Parseval.
Validation: `cxr-internal-source-coarse-graining`.

The statement has these limits.

- **Narrow line.** The coupling and prefactor are frozen at the resonance. The
  error is $O(N^{-1}\ln(\Lambda/\omega_g))$, with $N$ counted per flight and
  $\Lambda$ the upper frequency. It assumes a smooth coupling, away from
  absorption edges and Bragg poles. The path-weighted mean of $1/N$ is 0.015, and 1.1%
  of the path lies in flights under ten periods.
- **Complete line.** The integral must contain the line and its $1/\omega^2$
  tails. A measured band cuts them.
- **One reflection.** Terms with $\mathbf g\ne\mathbf g'$ oscillate along the
  track and are dropped, as in the incoherent scorer.
- **Kinematic emission.** The photon mode is unperturbed by diffraction.
- **Absorption.** Beer–Lambert damping multiplies $|A|^2$ by $e^{-\tau(t)}$ and
  keeps the result local. The intrinsic number is the $\mu\to0$ limit.

Energy is different. Dividing the first 481.7 Å flight into $M$ independent
rows with the production scorer keeps the number and destroys the peak.

| Rows | Number per sr, 50 eV to 20 keV | Peak, 250–1500 eV |
| ---: | ---: | ---: |
| 1 | 5.8229e-8 | 8.698e-9 |
| 2 | 5.8205e-8 | 4.353e-9 |
| 4 | 5.8159e-8 | 2.177e-9 |
| 8 | 5.8067e-8 | 1.089e-9 |

The 0.3% drift in number is tail mass leaving the energy window. A rate per
length can therefore supply how many photons, in which direction and from which
depth. It cannot supply their energies. A nonnegative joint density bilinear
in the field cannot have both marginals in general. Other positive laws exist,
but nothing in the theory selects one. The related spatial case is the [sharp Wigner crossing law](cxr-boundary-photon-source.md#one-h-bn-flight-rules-out-sharp-wigner-crossings-2078).

## What an event law would contain

Assume the flight-incoherent policy, first-order emission and a crystal that
takes momentum but no energy. A completed flight $f$ then admits this
approximate law.

1. **Multiplicity.** A prescribed classical current in a linear medium radiates
   a coherent state, so the count given a trajectory is Poisson with mean
   $N_f$. The probability of two photons in a primary is about
   $\bar N^2/2\approx10^{-10}$ for the (00l) set, $\bar N=1.4\times10^{-5}$. One photon or none
   is sufficient. The production mean alone does not prove the count law.
2. **Direction and energy.** Draw from
   $(\alpha\omega_g/4\pi^2)\,|a_f(\omega,\hat{\mathbf n})|^2/N_f$, summed over
   reflections and polarizations, once the flight has ended.
3. **Electron.** Energy conservation gives $E_f=E_i-\hbar\omega$ exactly. On
   resonance $\mathbf p_f=\mathbf p_i-\hbar\mathbf g-\hbar\mathbf k$. Off
   resonance the remaining momentum goes to the scatterers or
   slab faces that bound the flight.

Step 3 is where the law is underdetermined for a flight ended by a collision. The scorer traces over the electron
final state, so it does not say how the scatterer and the electron share the
off-resonant momentum. It also cannot say whether emission came before or after
a collision when both orders reach the same final state. Those orders interfere
in energy while leaving the line-integrated number unchanged to leading order
in $1/N$.

### Intrinsic, escaped and out of band

Full-sphere (00l) budget per primary, catalog reflections (002) to (008) and
both signs, 50 eV to 20 keV, 72 directions. Uncertainties are standard errors
over eight primaries and exclude angular quadrature error.

| Quantity | Photons | Energy (eV) | Energy in 250–1500 eV |
| --- | ---: | ---: | ---: |
| Intrinsic, combined | (1.44 ± 0.09)e-5 | (1.391 ± 0.041)e-2 | 1.131e-2 |
| Intrinsic, PXR only | 7.71e-6 | 6.70e-3 | 6.26e-3 |
| Intrinsic, CBS only | 1.43e-6 | 1.91e-3 | 9.1e-4 |
| Escaped, combined | (6.58 ± 0.16)e-6 | (7.28 ± 0.03)e-3 | 4.97e-3 |

More than half of the intrinsic photons are absorbed in the slab, so recoil
cannot be normalized by the escaped yield. Interference supplies 37% of the
intrinsic number and belongs to neither diagonal. The intrinsic numbers move by
less than 0.1% from 32 to 72 directions. The escaped numbers move by 6%.

The benchmark band holds 81% of the (00l) energy. Other reflections add more.
One straight 20 keV row with every allowed reflection and no thermal damping
gives these losses in eV/Å.

| Cutoff (1/Å) | Reflections | Combined | PXR only | CBS only |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 34 | 2.16e-6 | 9.2e-7 | 3.8e-7 |
| 8 | 266 | 5.66e-6 | 1.35e-6 | 2.18e-6 |
| 12 | 888 | 9.13e-6 | 1.59e-6 | 4.32e-6 |

PXR grows more slowly, while CBS keeps growing toward the Born bremsstrahlung integral
(`brem-lattice-coherent-fraction`). The orientation-mean CBS is a part of the
tabulated radiative loss, 7.1e-5 eV/Å at 20 keV. Cauchy–Schwarz then bounds the
combined loss by $(\sqrt{S_{\rm PXR}}+\sqrt{S_{\rm CBS}})^2\approx
9.4\times10^{-5}$ eV/Å with the 12 Å$^{-1}$ PXR value. That is 0.04% of the
collision stopping, 0.258 eV/Å. It is an estimate, since PXR is truncated and
one orientation need not equal the mean.

## Overlap with the existing stopping

Coupled transport debits collision loss (SBETHE, or its soft and hard shell partition)
and radiative loss (BremsLib, continuous below 1 keV and sampled above it).

| Process | Final state | Already debited |
| --- | --- | --- |
| Collision | Crystal excited, no photon | Yes, $S_{\rm coll}$ |
| CBS | Crystal in its ground state, photon | Orientation mean only, in $S_{\rm rad}$ soft and hard |
| PXR | Crystal in its ground state, photon | No. BremsLib uses a static screened atom |
| PXR and CBS interference | Same as PXR and CBS | No |
| PXR photon reabsorbed | Crystal excited, no photon | Undetermined |

`brem-lattice-coherent-fraction` subtracts the CBS share from the *emission*
tables while transport keeps the full tables. That is correct today, because no
CXR debit exists. Adding a combined CXR debit on top would count the CBS share
twice. A consistent channel must first remove it from the soft stopping and the
hard rate on the same reflection set, thermal factors and electron cutoff:

$$
 E_0=E_{\rm res}+Q_{\rm coll}+(Q_{\rm rad}-Q_{\rm share})
      +K_{\rm esc}+K_{\rm abs}.
$$

Here $Q_{\rm rad}-Q_{\rm share}$ is the loss realized from tables with the share
removed, not a mean subtracted from a sampled loss. The share and the CXR
channel cover the same reflections, energies and full sphere.
$K_{\rm esc}+K_{\rm abs}$ is the intrinsic combined CXR energy. Absorption
moves energy from radiated to deposited and never returns it to the electron.
Validation: `cxr-intrinsic-event-feedback`.

The conservation test for any future implementation must check, per history:

- the balance above closes with the photon escaping and with it reabsorbed, and
  $E_{\rm res}$ is the same in both cases
- no reflections, or $|\chi_g|,|U_g|\to0$, reproduces the present transport
- setting $\chi_g=0$, which also removes the interference, leaves the mean
  radiative loss equal to the full table after averaging over orientation, on the
  same reflection set
- a photon is never both a hard BremsLib event and a CXR event
- $\hbar\omega$ never exceeds the electron's kinetic energy.

`energy_ledger` in the check script states the balance, and
`tests/checks/test_cxr_intrinsic_feedback_2079.py` pins its closure.

## Missing inputs

Feedback stays disabled until all of these exist.

1. A final-state-resolved emission amplitude across a collision, fixing the
   electron momentum off resonance and the order of emission and scattering.
2. A response that treats reabsorbed PXR and direct excitation as one process.
   They share a final state and can interfere within the near field. This needs
   the lattice dielectric matrix $\varepsilon_{\mathbf g\mathbf g'}$ beyond the
   independent-atom collision model.
3. An oriented split of the CBS share inside both transport partitions,
   including electrons below the 5 keV line cutoff.

Even with them, the mean (00l) effect is $5\times10^{-6}$ of the collision loss,
and the all-reflection estimate above is below $4\times10^{-4}$.
Reopen this for an observable that detects the correlation itself, such as
electron energy loss in coincidence with the photon, rather than for a
correction to spectra or stopping.
