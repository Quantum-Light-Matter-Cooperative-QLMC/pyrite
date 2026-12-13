# Conditional photon angles above 100 MeV

Validation: `high-energy-brem-angular`. **Anchored** for the model equations,
lower-energy library tests and a soft-photon cone comparison. The transfer
to GeV energies is experimental. No measured GeV accuracy is claimed.

## Independent derivation

The reviewer derived the map before inspecting the code. Let $T$ be
electron kinetic energy in MeV, $M=m_ec^2$, $T_a=100$ MeV the anchor and
$D=\exp[\eta(T)-\eta(T_a)]$, with $\eta(T)=\operatorname{acosh}(1+T/M)$.
Under a longitudinal boost, a photon's $p^0+p_z$ scales by $D$ while
$p_\perp$ stays fixed. Their ratio gives the half-angle tangent.
For anchor angle $a$, lab angle $\theta$ and unchanged azimuth,

$$
\tan(\theta/2)=\tan(a/2)/D,\qquad
J=\frac{d\Omega_a}{d\Omega_\theta}
=\frac{\sin a}{\sin\theta}\frac{da}{d\theta}
=\left[\frac{D}{\cos^2(\theta/2)+D^2\sin^2(\theta/2)}\right]^2.
$$

Using aberration to relate two beam energies is a modelling assumption.
It gives the expected forward width proportional to $1/\gamma$.
The Jacobian at the two poles is $D^2$ and $D^{-2}$ respectively.

Let $x$ be $k/T$ capped at the last physical anchor fraction, $B_i(x)$
the staged BremsLib scaled DDCS interpolated linearly in fraction at
angle $a_i$, and $S$ the [Koch–Motz 2BS bracket](bremslib-angular-schiff.md).
Use the photon energy $xT$ at each respective kinetic energy. Define

$$
R(T,x,\theta)=\frac{S(T,x,\theta)}{S(T,0,\theta)},\qquad
w_i=B_i(x)\frac{R(T,x,\theta_i)}{R(T_a,x,a_i)}.
$$

Interpolate $w$ linearly in $a$. For $w=c+ba$ the primitive of
$w\sin a$ is $b\sin a-w\cos a$. Thus the density per steradian is

$$
p_\Omega(\theta)=J\,w(a)/N,\qquad N=2\pi\int_0^\pi w(a)\sin a\,da.
$$

Sample $a$ using the normalized anchor integral and map once. The
Jacobian is already implicit in that draw. At $T=T_a$ the normalized
anchor is recovered. At $x=0$ the ratio is unity. Only the angular
shape freezes at the tip. The energy draw retains its full support.

## Checks and limits

`tests/montecarlo/cascades/test_high_energy_angles.py` checks the poles,
analytic isotropic quantiles, full-sphere normalization through 10 GeV,
momentum bookkeeping and an independent 2BS ratio. For silicon at
10 GeV, $x=0.8$ and $a=5$ mrad, the predicted lab angle is 50.253 µrad
and the ratio is 1.07954.

Using the installed Si and W BremsLib tables, compare the angles containing
50% and 90% of flux within $40/\gamma$ on 10,001 equally spaced angles.
The table gives maximum absolute relative errors across both quantiles.

| Anchor → held-out row | Photon fraction | Si | W |
|---|---|---:|---:|
| 15 → 30 MeV | 0.1 through 0.8 in steps of 0.1 | 0.77% | 3.81% |
| 30 → 100 MeV | 0 | 0.03% | 1.07% |
| 15 → 30 MeV | 0.975, diagnostic only | 9.76% | 8.69% |

Only the soft row above 30 MeV is independent of the Schiff extension.
The finite-fraction tests use the existing 6% Si and 15% W budgets,
and the soft test uses 6% for both.

For a second comparison, [Fig. 11 of arXiv:1307.6771](https://arxiv.org/pdf/1307.6771#page=36)
gives elastic-channel Bethe–Heitler predictions for 855 MeV total energy
in 50 µm of amorphous silicon. Dividing the soft intercepts by the
all-angle intercept gives approximately 10%, 41%, 68% and 94% within
0.21, 0.6, 1.2 and 4 mrad. Integrating the transferred density gives
10.19%, 41.15%, 68.07% and 94.50%. Allow two percentage points for
graph reading and model differences. This compares two calculations.

The small-angle screened Born ratio extrapolates into the tails and
the slow-electron endpoint. The conditional shape ignores any change
from LPM or dielectric suppression and uses one shape for the total
electron-atom spectrum. Finite-energy GeV angular data, multiple-flight
interference and transport-level benchmarks remain open.
