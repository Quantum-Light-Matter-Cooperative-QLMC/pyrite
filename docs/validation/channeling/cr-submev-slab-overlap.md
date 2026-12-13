# Reciprocal optical overlap of a transverse current in a film

The claim `cr-submev-slab-overlap` concerns the dimensionless response of
`checks/channeling_submev_slab.py::overlap(energy_eV, eps, mu, beta, gap_eV, thickness_nm)`.
A prescribed coherent line current points along $x$ on the $z$ axis inside
a homogeneous, isotropic, nonmagnetic film between vacuum half-spaces.
The observation direction has external cosine $0<\mu\le1$ along $+z$.

## Independent derivation

{cite:t}`schulz2018` use an unconjugated reciprocal-field dot product with
the current in Eq. (14). Equation (19) illustrates coherent addition across
the source before squaring. Here we divide the reciprocal field by its
incident electric amplitude, and the current integral by the line-current
amplitude and film thickness $d$. This defines a relative optical weight.
The factor $1/16$ for power-normalized ports in Eq. (14) and the conversion
between incident field and port power are outside this definition.

With time dependence $e^{-i\omega t}$ the prescribed Fourier current has
phase $a z$. Photon energy $E$ and gap $\Delta$ are in eV, $\beta$ is the
speed in units of $c$, and $\hbar c$ in eV nm gives inverse nm for both
$a$ and the film's normal wave number $q$,

$$
a=\frac{E-\Delta}{\beta\hbar c},\qquad
u=\sqrt{\epsilon-1+\mu^2},\qquad q=\frac{E}{\hbar c}u.
$$

For passive relative permittivity $\epsilon$, choose $\operatorname{Im}u\ge0$
and the positive propagating root in the lossless limit. Launch the reciprocal
wave from $z=d$ toward $z=0$. In vacuum and film respectively, the tangential
magnetic to electric field ratios in vacuum impedance units are
$(Y_0,Y)=(\mu,u)$ for s polarization and $(1/\mu,\epsilon/u)$ for p.
These follow from the plane wave curl equation with the sign reversed
for opposite travel. Taking the same tangential electric axis for both
directions, continuity gives the internal reflection and entry amplitudes

$$
r=\frac{Y-Y_0}{Y+Y_0},\qquad t=1-r.
$$

A unit incident electric vector has tangential magnitude $b_s=1$ or
$b_p=\mu$. Each round trip multiplies the field by $r^2 e^{2iqd}$.
The direct and once-reflected paths from the detector side to $z$ have
lengths along the normal $d-z$ and $d+z$. Thus for each polarization $j$,
using its own $r,t$, the normalized amplitude is

$$
A_j=\frac{b_j t e^{iqd}}{1-r^2 e^{2iqd}}
\left[F((a-q)d)+r F((a+q)d)\right],\qquad
F(x)=\int_0^1 e^{ixv}\,dv=\frac{e^{ix}-1}{ix},\quad F(0)=1.
$$

The two tangential axes project onto $x$ with factors $-\sin\phi$ and
$\cos\phi$ at azimuth $\phi$. Summing orthogonal polarizations and
averaging over azimuth yields

$$
W=\tfrac12(\lvert A_s\rvert^2+\lvert A_p\rvert^2).
$$

## Checks on the expression

All phase arguments are dimensionless for $d$ in nm. The reciprocal wave
attenuates along both paths in absorbing media. At normal incidence both
admittances coincide. As $d\to0$, $t(1+r)=1-r^2$ gives
$W\to(1+\mu^2)/2$ for nonsingular interfaces. In vacuum $r=0$, so this
same angular factor multiplies $\operatorname{sinc}^2((a-q)d/2)$ with
$\operatorname{sinc}(x)=\sin(x)/x$. Phase matching therefore restores
the thin-film value for any vacuum path length.

## Comparison with the implementation

The code's `s` and `q` are the phases $ad$ and $qd$ respectively. The
factor ten converts nm to Å for `HBARC_EV_ANG`. The direct term uses
$e^{iad}F((q-a)d)=e^{iqd}F((a-q)d)$ by reversing the integration variable.
This avoids a growing exponential for absorbing films. The reflected term,
both admittances, the round-trip denominator and the azimuthal weights
agree directly. The code excludes $u=0$ and $\epsilon=0$.

For a separate calculation, propagate the tangential fields from the
outgoing boundary at $z=0$ with unit transmitted electric amplitude.
The electric and scaled magnetic components are

$$
f(z)=\cos(qz)-i(Y_0/Y)\sin(qz),\qquad
h(z)=Y_0\cos(qz)-iY\sin(qz).
$$

At $z=d$, adding the electric and magnetic boundary conditions eliminates
the external reflected wave. The resulting electric field is
$2Y_0 b_j f(z)/(Y_0 f(d)+h(d))$. Direct adaptive quadrature of this field
times $e^{iaz}/d$ gives the following weights at $E=25$ eV, $\Delta=6$ eV,
$\mu=0.8$, $\beta=0.86$ and $d=80$ nm, using $\hbar c=197.3269804$ eV nm.

| Relative permittivity | Independent $W$ |
| --- | ---: |
| $1$ | 0.771963294419738 |
| $2+0.1i$ | 0.075520191718183 |
| $0.1$ | 0.025130842312121 |
| $0.92+0.03i$ | 0.598306687579875 |

The largest absolute difference before rounding was $2.3\times10^{-16}$
or less, within the $10^{-14}$ absolute quadrature target for these
smooth integrands. This checks numerical agreement for synthetic inputs.

For an aperture of half-angle $\theta$, `integrate` maps Gauss–Legendre
nodes to $[\cos\theta,1]$ with Jacobian $\sin^2(\theta/2)$. Dividing
by the cone solid angle leaves half the original quadrature weights.
The trapezoidal energy integral divided by the band width therefore
returns a uniform energy and solid-angle mean. The separate straight-charge
transition radiation integral retains both the full solid-angle weight
and the energy interval, yielding photons per electron. The overlap alone
cannot determine a photon yield or an escape probability.

**Verdict** — `rederived` for the prescribed transverse current.
