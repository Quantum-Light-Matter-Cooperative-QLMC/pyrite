# Cherenkov first-pass optical escape

This author-prepared record covers the internal point-cone ray operator
(Validation: `cherenkov-optical-escape`). The claim awaits a fresh-context
review and finite-slab validation over the production domain.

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
