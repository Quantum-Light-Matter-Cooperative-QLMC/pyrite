# One transverse kick in a matched film

Claim `cr-submev-single-kick` concerns a prescribed elastic deflection
of a 500 keV electron emitting into a 70 eV p mode in the $xz$ plane.
It uses the [forward shells](cr-submev-forward-recoil.md) with photon
subtraction (Wistisen and Di Piazza, Eq. 18), the
[reciprocal field projection](cr-submev-transition-current.md)
(Schulz et al., Eq. 14) and one deterministic instance of a
[common phase screen](cr-submev-scattering-overlap.md).

## Independent derivation

Let $d=1000$ Å, $L=d/(\hbar c)$ in inverse eV and $t=z/d$.
At fractional depth $\tau$ multiply both the electron and the component
that has already emitted by $\exp[i(d_x x+d_y y)]$. The shifts are
in inverse Å. This unitary operation translates the basis and preserves
the coefficient of each order $n$. For incident wave number $k$,
reciprocal spacing $g$ and step function $H$, the transverse momenta
times $c$ in eV are

$$
X_n=\hbar c[k+ng+d_x H(t-\tau)],\qquad
Y=\hbar c\,d_y H(t-\tau).
$$

Use the unshifted entrance leg and shifted exit leg even for a kick
at a face. The final sector replaces $X_n$ by $X_n-w\sin\theta$ and
total energy $E$ by $E-w$ for photon energy $w$ and polar angle
$\theta$. Denote the positive longitudinal momenta times $c$ by
$Z_i,Z_f$ and the on-axis incident value by $P$. In each sector $s$,
$V_s(b,a)$ is the ordered product from $a$ to $b$ of

$$
\exp[iL\Delta t\,G_s],\qquad
G_s=\operatorname{diag}(Z_s-P)-UE/P,
$$

with potential matrix $U$ in eV and interval length $\Delta t$.
The potential slope stays fixed at its incident value. For reciprocal
field components $\mathcal E_x,\mathcal E_z$ the source and free face
antiderivatives are

$$
J_x=\frac{2X_n-w\sin\theta}{Z_i+Z_f},\qquad
B(t)=\operatorname{diag}(J_x\mathcal E_x(t)+\mathcal E_z(t)),
$$

$$
F=\sum_{\sigma=\pm1}\operatorname{diag}
\left[\frac{(J_x+\sigma\tan\theta)\mathcal E_{x,\sigma}}
{iL(Z_i-Z_f+\sigma w\cos\theta)}\right].
$$

Here $\sigma$ denotes the axial sign of each exterior reciprocal
wave and its field is evaluated at the face. Damping the free legs
at infinity leaves opposite endpoint signs. For central incident
order $e_0$ the dimensionless amplitude is

$$
A=V_f(1,0)F_{\rm in}e_0+
\int_0^1 V_f(1,t)B(t)V_i(t,0)e_0\,dt
-F_{\rm out}V_i(1,0)e_0.
$$

Sum $|A_n|^2$ over final orders. With zero shift the split disappears.
With zero potential and vacuum optics only the difference between
the two free antiderivatives at the kick survives, up to a phase.
Its power is independent of depth.

## Source comparison and verdict

`single_kick` in `checks/channeling_submev_scattering.py` stores the
incident and accumulated emission amplitudes up to each possible kick.
It composes the exit projection with the remaining shifted steps in
reverse index order. This is ordinary matrix multiplication without
conjugation. Both paths use the same global optical phase origin.
A nonpropagating order in either sector invalidates the calculation.

The independent verifier solved the Maxwell boundary conditions,
used direct matrix exponentials and integrated each interval with
120 Gauss–Legendre nodes. Use $g=3$, $k=0.8$, $(d_x,d_y)=(2.3,-8.4)$
in inverse Å, orders $-2$ through $2$, $\theta=0.31$ rad and
$U_1=2i$ eV, $U_2=1$ eV with conjugate negative harmonics and all
others zero. At relative permittivity $0.82+0.12i$ the powers at
depths $0,1/4,1/2,3/4,1$ were respectively
$111.36456,111.99406,109.24479,113.99776,103.62564$ in units of
$10^{-6}$. The regression uses unrounded values and allows
$2\times10^{-16}$ absolute for shell subtraction and quadrature
(the 80-node comparison moved by at most $3.1\times10^{-17}$).

**Rederived.** Crossing those five depths with vacuum or absorbing
optics, zero or synthetic potential and zero or specified shift gave
40 comparisons within $9.72\times10^{-18}$ absolute. This verifies
the conditional forward calculation. No microscopic kick amplitude,
backward propagation, spin dependence or collision probability enters.
