# Cherenkov first-pass optical escape

This record covers the internal point-cone ray operator and its integration over transported tracks
(Validation: `cherenkov-optical-escape`). An independent reviewer
rederived the first-pass operator. Its accuracy over a production domain
remains open.

## First-pass power and acceptance

The anchored [Frank–Tamm source](frank-tamm-homogeneous-dielectric.md) supplies
the cone angle with $c_C=\cos\theta_C=1/(\beta n)$ and $s_C=\sin\theta_C$.
A unit vector $\hat q(\phi)$ in the plane transverse to the track direction
$\hat u$ runs around the cone. The unit ray and transverse electric vector
are $\hat k=c_C\hat u+s_C\hat q$ and
$\hat e=s_C\hat u-c_C\hat q$. The source is uniform in $d\phi/(2\pi)$.

A ray pointing to a face with outward normal $\hat n$ and at normal
distance $h$ from it travels $\ell=h/(\hat k\cdot\hat n)$. For a sidewall
with outward normal $\hat m$ at distance $b$ from the same point, the
ray reaches the face before that sidewall if
$(h\hat m-b\hat n)\cdot\hat k<0$. This also holds for rays pointing away
from the sidewall. Maximizing this linear form over the analytic cone
gives its constant term plus the norm of its two azimuthal coefficients,
so a finite set of sampled rays cannot hide a side exit.

For a refractive index $n+i\kappa$ and the $\exp(-i\omega t)$ convention,
intensity decays by $S=\exp(-4\pi\kappa\ell/\lambda_0)$ with all lengths
in the same units. The ray approximation uses the real index for the
interface. Snell's law conserves tangential wave vector, hence
$\hat k_{t,\parallel}=n\hat k_{i,\parallel}$ in vacuum. The Fresnel
normal-flux factor $\cos\theta_t/(n\cos\theta_i)$ converts squared
electric transmission coefficients to power. The resulting
coefficients in the s and p basis are

$$
T_s=\frac{4n c_i c_t}{(n c_i+c_t)^2},
\qquad
T_p=\frac{4n c_i c_t}{(c_i+n c_t)^2},
$$

where $c_i$ and $c_t$ are positive incidence and transmission cosines.
Both coefficients vanish at critical incidence and under total internal
reflection. At normal incidence both equal $4n/(n+1)^2$. If
$T=|e_s|^2T_s+|e_p|^2T_p$, the fractions per emitted photon are
$1-S$ absorbed, $S(1-T)$ retained, and $ST$ escaped. This also closes the
energy partition at each energy. The retained fraction accounts for the
first reflection. Reference [Fresnel equations and power factors](https://www.rp-photonics.com/fresnel_equations.html).

Intersecting each refracted direction with a downstream rectangle gives a
mask for the finite azimuth integral. There is no solid-angle multiplier on
this ray integral. An ordinary solid-angle density, where one exists, would
instead transform with $d\Omega_t/d\Omega_i=n^2 c_i/c_t$. For an unbroadened
cone the integral carries the azimuth measure directly.

## Independent re-derivation

The reviewer derived the cone polarization by projecting the unit track
direction onto the plane normal to the ray:
$\hat e=(\hat u-c_C\hat k)/s_C$. Squaring its projections in the interface
basis and multiplying by the corresponding normal-flux transmission
coefficients gives the first-pass escaped fraction. Tangential wave-vector
continuity fixes the refracted direction. A plane intersection then
selects accepted azimuths without changing their weights. The reviewer
checked dimensions, directions, threshold, Brewster incidence, critical
incidence, total internal reflection and photon closure, and confirmed the
cell weights and normalization per incident primary.

For a straight finite track of length $L$, reciprocity gives the coherent
phase factor $L^2\operatorname{sinc}^2(\Delta L/2)$, where
$\operatorname{sinc}x=\sin(x)/x$ and
$\Delta=k_0(1/\beta-n\hat k_i\cdot\hat u)$. Only its long-track
distributional limit $2\pi L\delta(\Delta)$ recovers the local cone.
For the direct term, reverse-incidence transmission contributes
$T c_t/(n c_i)$ in squared electric amplitude. With Snell's solid-angle
Jacobian $n^2c_i/c_t$, this gives $nT$. The phase-matching integral supplies
$1/(k_0n)$, canceling the extra factor of $n$ and recovering the original
cone-azimuth measure.

The implementation treats $0<c_t^2\leq8\epsilon_{\rm FP64}$ as critical
incidence. The geometric sidewall check covers the entire cone, while
the numerical aperture integral can miss arcs between successive
azimuth nodes. Convergence on the tested apertures does not bound
arbitrary rectangle acceptance. The reviewer also checked the two
quoted Potylitsyn yields against the paper. The discrepancy in the
inclined case remains open.

## Comparison against a finite-track field

[Potylitsyn (2024)](https://doi.org/10.61011/EOS.2024.02.58444.5385-23)
reports forward-hemisphere photon yields in 400–850 nm for $\gamma=50$
and normal slab thickness 1 mm, using constant scalar index. The test
uses the paper's idealized optical parameters and the charged path length
$L/\cos\psi$ for slab tilt $\psi$.

| Index and incidence | Paper, photons/electron | First-pass ray model, photons/electron | Difference |
| --- | ---: | ---: | ---: |
| $n=1.05$, normal (Fig. 4) | 5.66 | 5.617 | −0.76% |
| $n=1.76$, tilted 24.25° (Fig. 8) | 5.42 | 5.865 | +8.2% |

The inclined residual is unresolved. These comparisons use idealized
optical constants of the published cases, independently of any catalog
transport composition or detector response.

The thick-slab limit provides a polarization-specific diagnostic. At fixed
internal cone azimuth, write $\mu=\hat u\cdot\hat k_i$. The argument of the
paper's sinc is $\pi L(1/\beta-n\mu)/(\lambda_0\cos\psi)$. Integrating its
square through phase match in $\mu$ gives
$\lambda_0\cos\psi/(Ln)$. Multiplying by $d\Omega_t/d\Omega_i$ and the
printed Eq. (7) factors gives 5.755 p-polarized photons/electron in the
inclined case, matching the local p contribution. The printed Eq. (8)
gives 0.000113 s-polarized photons/electron in this limit. The local s
contribution is 0.110. Even the p contribution by itself exceeds the
reported total of 5.42. The difference therefore cannot be reconciled
through the s term alone.

At the published finite thickness, direct integration of Eq. (7)'s p term
over just the phase band $|Ln(\mu-\mu_C)/(\lambda_0\cos\psi)|\leq 10$
gives 5.696 photons/electron. This uses the same Snell solid-angle
Jacobian, 8,192 midpoint azimuths and 12 Gauss–Legendre nodes in wavelength
from 400 to 850 nm. Refinement from 512 to 1,024 phase intervals changes
the result by $5.5\times10^{-7}$ photons/electron. The integrand is
nonnegative, so contributions outside the phase band and the s term
cannot lower this value. An inclined reference with a documented matching
angular integration domain is needed before using it as an absolute anchor.

For a matched far-field acceptance, use the normal-incidence specialization
of the paper's Eq. (7), with Eq. (8) zero and the sinc phase from Eqs. (10)
and (13) (the first sinc in Eq. (7) is printed with $L$ in place of $Z$).
Integrating with $d\Omega=2\pi\sin\theta\,d\theta$ gives a spectral
density for an annulus centred on the refracted cone at 600 nm. Here
$Z=\sqrt{n^2-\sin^2\theta}$ and the normalized sinc argument passed to
NumPy is $(L/\lambda_0)(1/\beta-Z)$.

| Slab thickness | Annulus polar half-width | Local ray excess relative to finite-track field |
| ---: | ---: | ---: |
| 20 µm | 30 mrad | 81.6% |
| 100 µm | 30 mrad | 7.16% |
| 1 mm | 30 mrad | 0.656% |
| 1 mm | 2 mrad | 10.8% |
| 1 mm | 0.1 mrad | 894% |

The delta cone stays entirely inside these centred annuli. The finite-track
peak and side lobes broaden the angular distribution. This comparison is
for one straight track, one wavelength and a far-field angular aperture.
Transported speed and direction changes, the vicinity of threshold and
critical angles, finite detector distance, and an absorbing finite slab
still need independent comparisons. The results supply no production
formation gate.

## Reciprocal finite-slab reference

The test-only reference in
`tests/montecarlo/spectrum/test_cherenkov_slab_reciprocity.py`
uses the current-overlap form of Lorentz reciprocity. For an outgoing
vacuum direction $\hat k$ and one polarization, illuminate the slab from
the observer with a plane wave of unit electric amplitude and wave
vector $-k_0\hat k$. Denote its internal and external electric fields by
$\mathbf E_R$. In the passive $\exp(-i\omega t)$ convention, the overlap
for a straight charge passage is
$I=\int \mathbf E_R(\mathbf r(z))\cdot\hat u\,
\exp(i\omega t(z))\,dz/u_z$. With a two-sided Fourier transform, integrating
the outgoing flux over positive frequencies gives
$d^2N/(dE\,d\Omega)=\alpha k_0^2|I|^2/(4\pi^2 E)$ per polarization.
Here $k_0=2\pi/\lambda_0$, $E=\hbar\omega$, and lengths use mm.
The overlap follows Eq. (2) of
[Chi et al. (2025)](https://doi.org/10.1038/s41377-024-01712-x), with the
Fourier sign chosen to match the passive convention above.

The solve uses tangential electric amplitude and the optical admittances
$Y_s=\gamma$ and $Y_p=\epsilon/\gamma$, where
$\gamma=\sqrt{\epsilon-|\hat k_{\parallel}|^2}$ on the outgoing branch.
Tangential electric and magnetic continuity gives the reflected amplitude
$(Y_a-Y_b)/(Y_a+Y_b)$ for incidence from $a$ into $b$. The reciprocal
slab field sums both interior directions, the two vacuum legs, and
the Fabry–Pérot series. Taking the overlap of the first transmitted
interior wave alone gives a coherent finite-track **direct term** for
comparison with the first-pass ray yield. The **complete crossing**
also includes interference, later reflections, and both vacuum legs.
The direct term is an amplitude decomposition of this reference.

The complete result vanishes for a vacuum slab or zero thickness and
agrees pointwise in both polarizations with the existing dense
`planar_transition_radiation` solver within $2\times 10^{-5}$ relative
where nonzero. The field calculations share the same geometry and
material assumptions and use different source constructions. Their
agreement confirms that the stack output contains the phase-matched
interior field. Adding local Cherenkov photons to that output for the
same crossing would count the interior contribution again.

### Matched acceptance

All annulus rows here are at 2 eV. The loss and threshold
cases extend the comparison to weak absorption and small excess above
threshold. The ray value includes the path-averaged Beer–Lambert
survival for uniform normal emission.

| Slab and normal track | Annulus polar half-width | Ray yield relative to direct field | Ray yield relative to complete crossing |
| --- | ---: | ---: | ---: |
| $n=1.05$, $L=1$ mm, $\gamma=50$ | 30 mrad | +0.70% | +0.68% |
| Same track | 2 mrad | +10.76% | +10.76% |
| $n=1.46+2\times10^{-5}i$, $L=0.5$ mm, $\beta=0.8$ | 30 mrad | +1.07% | +1.07% |
| $n=1.46$, $L=0.5$ mm, $\beta=0.686$ | 30 mrad | +7.02% | +7.04% |
| $n=1.46$, $L=0.5$ mm, cone refracted to 88.5° | 10 mrad | +155% | +138% |

Above the critical angle, the ray model retains the entire cone. In
the same 0.5 mm slab at $\beta=0.96$, the complete 2 eV field still
gives 0.01356 photons/eV over the external annulus
$1.30\leq\theta\leq1.57$ rad. This is an off-cone finite-slab observable
of the complete field.

For the inclined $n=1.76$ case at 2 eV, the far-field rectangular aperture
is specified by $x/z\in[-2.7,-1.6]$ and $y/z\in[-0.45,0.45]$ in slab
coordinates, with the charge tilted toward $+x$. Both models integrate
over the same projected rectangle. The field uses
$d\Omega=dx\,dy/(1+x^2+y^2)^{3/2}$ on the plane $z=1$. The ray result
uses the exit point as the angular origin, the far-field limit of the
physical rectangle mask.

| Observable in that aperture | s photons/eV | p photons/eV |
| --- | ---: | ---: |
| First-pass local cone | 0.0023256 | 1.07395 |
| Finite-track direct term | 0.0023250 | 1.07248 |
| Complete crossing | 0.0026116 | 1.07275 |

In this aperture the ray excess over the direct term is 0.03% in s and
0.14% in p. The complete crossing gives 12.3% more s polarization than
the direct term, while the p difference is 0.025%. The reciprocal direct
term also reproduces the earlier oblique phase-strip p integral
(5.696 photons/electron in 400–850 nm) and gives 0.1089 in s. This supports
the p-term diagnostic and leaves the published total and s coefficient
unresolved. In the wider phase strip, cavity fringes require more angular
resolution than the direct term.

### Changes in velocity

For a continuous piecewise straight path, the direct term is the coherent
sum of the leg overlaps. At a leg endpoint $(x_j,z_j,t_j)$ the reciprocal
phase, with the downstream interface as origin of the transmitted wave,
is $k_0(ct_j-n_x x_j+gamma(L-z_j))$. Along the leg measured backward
from that endpoint, it changes at rate
$k_0(n_x u_{x,j}+gamma u_{z,j}-1/\beta_j)$. Each overlap thus has a
closed exponential integral over the leg length. Carrying position and
time through every joint reproduces the unsplit complex field up to a
common phase for straight, constant-speed motion. The comparison checks
intensity in both polarizations for an absorbing slab.

All cases below have real index 1.46 and photon energy 2 eV. The direct
field includes interference between interior legs. The local model adds
each leg's Frank–Tamm yield times its first-pass escape and accepted
fraction. For the speed change, the polar annulus extends 30 mrad beyond
the lower and upper refracted cone openings. For the bend, the far-field
aperture is $x/z\in[0.95,1.4]$, $y/z\in[-0.1,0.1]$. Each leg spans
half the slab's depth.

| Two-leg passage | Thickness | Local yield excess over direct field |
| --- | ---: | ---: |
| Normal, $\beta$ falls from 0.80 to 0.78 at the joint | 20 µm | 29.9% |
| Same speed change | 500 µm | 0.83% |
| Constant $\beta=0.80$, tilt changes from −25 to +25 mrad | 20 µm | 23.6% |

### Finite-distance planar acceptance

For the normal track, let $A(\theta)$ be the direct p amplitude normalized
so that $|A|^2$ is the far-field photon density per eV per sr. The
propagating angular spectrum is $A(\theta)/\cos\theta$ in transverse
direction-cosine coordinates. Normal flux through the entire transverse
plane then integrates to the far-field photon count by Parseval. Propagate
each mode by $\exp(ik_0D\cos\theta)$, following the vacuum angular-spectrum
method in [Konijnenberg, Adam and Urbach, §6.3](https://interactivetextbooks.tudelft.nl/interactive-optics/content/Chap6_Diffraction/DiffractiveOptics_2022_01Clean.html).
The azimuth integral for radial electric and azimuthal magnetic fields
gives $J_1(k_0r\sin\theta)$. The radial electric projection has an extra
$\cos\theta$. With that normalization the plane integral uses
$2\pi k_0^2 r\,dr$ times the real product of the two Hankel integrals
with the magnetic one conjugated. Propagating the complete crossing
amplitude in the same way includes the radiation from later reflections
and both exterior charge legs. The evanescent field, the passing charge's
bound field, and detector calibration are outside this comparison.

A normal $\beta=0.80$ track in a 20 µm slab at 2 eV and $n=1.46$
fills a geometric annulus between radii $D\tan\theta_{\mathrm{vac}}$
and $D\tan\theta_{\mathrm{vac}}+L\tan\theta_{\mathrm{film}}$.
The physical aperture includes that ring with a 1 µm margin at each
edge. The ray count exceeds the direct wave count in this aperture
by 9.9% at $D=12$ µm and by 31.2% at $D=70$ µm. With the complete
propagating field the excesses are 9.5% and 31.0%. Doubling the angular
and radial quadrature resolution changes either integrated flux by less
than 0.02%. The farther aperture has a smaller angular margin even
though its absolute margin is the same.

These comparisons rule out a local-source gate based on slab thickness
or detector distance alone. An applicability envelope still needs a
declared error tolerance, angular and spatial acceptance, velocity
variation within the formation region, and comparison on actual
transport histories.

## First-pass accumulation on native transport histories

The CPU comparison uses the [track-integrated source](cherenkov-track-integration.md).
At each photon energy, it divides the emitting part of a midpoint transport
row into arclength cells. Each midpoint samples one cone with the optical
fractions integrated over azimuth. The weight is the exact linear-gamma
Frank–Tamm integral over that cell in photons/eV. Its sum over cells gives
the whole-row source. Dividing all tallies by the incident primary count
preserves the normalization when a history emits zero photons.

The full-cone sidewall constraint is linear in ray direction for fixed
emission position, and linear in emission position for fixed direction.
The widest cone encloses narrower cones within its convex positive span.
Testing the widest cone at both ends of the emitting interval therefore
certifies the sidewall constraints throughout that interval. This proof
allows conservative refusals for shrinking cones. The proof governs
geometric ray escape. Formation and the numerical error of an aperture
integral require separate evidence.

The reciprocal comparison extends the direct and reflected interior fields
to arbitrary three-dimensional straight legs. Each leg starts from its
stored position, and the clock advances continuously through elastic
deflections. For length $\ell$ and linear $\gamma$ with endpoints
$\gamma_0,\gamma_1$, the leg clock increment is

$$
c\Delta t = \ell\,
\frac{\gamma_0+\gamma_1}{\sqrt{\gamma_0^2-1}+\sqrt{\gamma_1^2-1}} .
$$

This follows by integrating $1/\beta=\gamma/\sqrt{\gamma^2-1}$ over
the leg and rationalizing the difference of endpoint momenta. The
constant-speed limit is $\ell/\beta$. Subdividing the legs resolves the
clock within each row. The complete field includes the two straight vacuum
extensions at the entry and exit states, transmission through the slab,
and the series of internal reflections. The polarization-resolved result
recovers the straight-crossing expression for a split inclined track.

The matched test uses six native 230 keV electrons at normal mean incidence
in 2.20 g/cm³ fused silica, with FP64 screened-Rutherford transport and seed
11. All six exit the downstream face of a 4 mm × 4 mm × 1 µm slab. It scores
2 eV photons in a 40 mm × 64 mm rectangle centered 40 mm off axis and 100 mm
downstream. The field integral uses the corresponding far-field angular
rectangle. The in-slab offset is negligible relative to the aperture in
this comparison. The azimuth refinements agree within 1%, and the
refinements of the field integral and clock agree within 0.03%.

| Calculation | Photons/(eV incident primary) |
| --- | ---: |
| First-pass local rays | $7.783\times10^{-4}$ |
| Direct reciprocal field | $9.379\times10^{-5}$ |
| Complete reciprocal field | $9.554\times10^{-5}$ |

The local tally is 8.30 times the direct result and 8.15 times the complete
result. This excludes the tested regime from a local-source production
envelope even though the rays clear the slab and the numerical integrals
converge.

A second comparison uses two native histories at the same incident energy
and seed through a 20 µm slab. A centered 200 mm × 200 mm aperture at the
same distance gives 0.06621 photons/(eV incident primary) from local rays and
0.06349 and 0.06161 from the direct and complete fields, respectively. The
local excess is 4.3% against the direct field and 7.5% against the complete
field. Increasing the field grid from 129 to 257 nodes per axis changes both
field tallies by less than 0.001%.

The matched two-by-two comparison uses two primaries at each thickness
with the same input settings and seed. Each pair of apertures at a given
thickness scores the same stored rows. The aperture plane is 100 mm beyond
the downstream face in all four cases. The thin offset result here uses
two primaries, while the earlier thin offset result above used six.

| Slab thickness | Aperture | Local rays | Direct field | Complete field | Rays / direct | Rays / complete |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 µm | Offset | 0.0007695 | 0.00008676 | 0.00009195 | 8.869 | 8.369 |
| 1 µm | Wide | 0.003683 | 0.001537 | 0.001071 | 2.396 | 3.438 |
| 20 µm | Offset | 0.01295 | 0.01171 | 0.01161 | 1.106 | 1.115 |
| 20 µm | Wide | 0.06621 | 0.06349 | 0.06161 | 1.043 | 1.075 |

The yields are in photons/(eV incident primary). For each case, doubling
the field resolution from 65 to 129 nodes per axis and splitting each clock
leg in two changes the field yields by less than 0.03%. Increasing the ray
azimuth count from 512 to 2,048 changes the aperture yield by less than 1%.
At 1 µm the wider aperture reduces the discrepancy, with a remaining
factor of 3.44 relative to the complete field. At 20 µm the same change
reduces the excess from 11.5% to 7.5%. Agreement at one aperture does not
establish an error bound at another, even on identical transport rows.

The 20 µm wide-aperture comparison integrated over the entire 1.5–3 eV
medium band gives 0.10295 photons per incident primary from rays, 0.09907
from the direct field and 0.09653 from the complete field. Refinements to
65 energy nodes and 97 angular nodes per axis change each integrated
yield by less than 0.01%. The ray excess is 3.92% relative to the direct
field and 6.66% relative to the complete field. The latter exceeds the
5% study target even after integrating over the band.

The field comparisons assume lateral translational invariance and measure
the aperture before detector response. The 20 µm broadband result uses the
same two crossing histories as the monochromatic study and provides no
estimate of transport-population uncertainty.

The 25 µm candidate was also tested on four independent seed-29 histories
with a centered 400 mm square 100 mm downstream. All four exited
downstream. Across 1.5–3 eV, the first-pass rays, direct field and complete
field give 0.11360, 0.11002 and 0.10742 photons per incident primary,
respectively. Refining from 33 to 65 energy nodes and 73 to 97 angular nodes
per axis changes the complete-field yield by less than 0.01%. The
complete-field excess is 5.75%, with a paired leave-one-history-out
standard error of 1.75 percentage points. Individual excesses range
from 2.9% to 11.9%. This sample does not establish an error bound within
the 5% study target.

## Native history at a finite observation plane

The same outgoing propagating angular spectrum can be integrated without
axial symmetry. For direction cosines $(u,v,q)$ in downstream vacuum,
$q=\sqrt{1-u^2-v^2}$. The angular measure is
$d\Omega=du\,dv/q$. From the far-field amplitudes $A_s$ and $A_p$, build
the transverse electric field with spectral coefficients
$(A_s\hat s+A_p\hat p)_\parallel/q$ and the impedance-scaled magnetic
field with $(A_p\hat s-A_s\hat p)_\parallel/q$. Propagate each by
$\exp(ik_0 Dq)$, inverse Fourier transform, and integrate
$\operatorname{Re}(E_xH_y^*-E_yH_x^*)$ over the rectangle. The
normalization gives photons/(eV mm²) before aperture integration. In
the normal-incidence annulus the result agrees with the Hankel
integration within 0.05%.

For one native 230 keV history in the 25 µm slab (seed 29), an off-axis
20 µm × 40 µm rectangle 12 µm downstream collects 5.07% more photons
from the local rays than from the propagating complete field at 2 eV.
The rectangle is centered 14 µm off axis. Refining the direction-cosine
grid from 384 to 576 nodes per axis changes the accepted field by less
than 0.05%. This case lies close to the study target and covers one
history, one energy and the propagating field in a laterally infinite
slab. It does not bound the effect of evanescent modes, bound fields or
detector response.

An independent reviewer checked the outgoing polarization basis,
Fourier normalization and photon-flux measure against the angular
spectrum derivation, including a mixed-polarization Parseval check.
Padding only refines the image-plane pixels. The direction-cosine
grid refinement also changes the simulated transverse periodicity.

## Upstream return

An electron can enter the upstream face, turn inside the slab and leave
through that face. For a downstream observer, both exterior legs then
couple to the transmitted reciprocal wave on the upstream side. They
carry opposite signs from their incoming and outgoing time integrals.
An independent review recovered this term, and a vacuum two-leg kink
test matches the analytic amplitude in both polarizations.

In the 25 µm native sample with seed 47, one of four incident primaries
returned upstream. The local-ray calculation refuses that history on a
grazing or sidewall cone. The laterally infinite slab reference gives
0.01214 photons/eV from the complete field of that history at 2 eV in
the centered 400 mm square 100 mm downstream. Angular and clock
refinement change the complete-field result by less than 0.5%. This
history cannot be removed from the incident denominator or treated as
zero accepted yield when comparing case-level predictions.
