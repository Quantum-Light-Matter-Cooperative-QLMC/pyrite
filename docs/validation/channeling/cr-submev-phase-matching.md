# Forward phase matching for a transverse transition

The claim `cr-submev-phase-matching` concerns candidate photon energies in the
measured optical bands. It predicts neither a spectral width nor the intensity
or escape probability of a photon.

## Independent derivation

[Gevorgian and Vardanyan, Eq. (6), p. 3](https://arxiv.org/pdf/1102.5281#page=3)
give the frequency of harmonic $p$ for a moving oscillator in a dispersive
medium. Multiplying through by the denominator gives

$$
\omega\left[1-\beta\sqrt{\epsilon(\omega)}\cos\theta_p\right]=p\Omega .
$$

Take $p=1$, $\theta_1=0$ and fixed longitudinal speed $\beta c$. Neglect
recoil and identify the lab oscillation energy $\hbar\Omega$ with the positive
transverse gap $\Delta$. Both $\Delta$ and $E=\hbar\omega$ are in eV.

For absorption, extend the **phase** condition only. With the outgoing wave
$\exp[i(kz-\omega t)]$ in a passive nonmagnetic medium, write
$kc/\omega=u+iv$ with $u,v\geq0$. On the source trajectory $z=\beta ct$,
the real phase advances at signed rate $\omega(\beta u-1)$. The imaginary
part attenuates the wave. Squaring the index gives $u^2-v^2=a$ and $2uv=b$
for relative permittivity $\epsilon=a+ib$. Hence

$$
u=\sqrt{\frac{\sqrt{a^2+b^2}+a}{2}},\qquad
F(E)=E[1-\beta u(E)]-\Delta=0 .
$$

All factors in brackets are dimensionless. For a constant index a positive
solution requires $\beta u<1$ and equals $\Delta/(1-\beta u)$. Vacuum gives
$\Delta/(1-\beta)$ and the stationary limit gives $\Delta$. Taking the
absolute value of the denominator would admit the wrong harmonic.

## Independent numerical cases

Interpolate $a,b$ linearly within each continuous tabulated interval. For
$\beta=1/2$, $\Delta=2\,\mathrm{eV}$ and $x=E/(1\,\mathrm{eV})$ in $[3,9]$,
a match requires $u=2-4/x$. These synthetic cases distinguish phase matching
from a search for sign changes alone.

- With $\epsilon=3/4+i$, the index is $1+i/2$, giving $4\,\mathrm{eV}$.
- With $\epsilon=5x/16-1/4$, the squared condition factors as
  $(x-4)(x-8)(5x-8)=0$. The two in-band roots are $4$ and $8\,\mathrm{eV}$.
- With $\epsilon=x/2-1$, the corresponding factors are $(x-4)^2(x-2)$.
  The sole in-band root at $4\,\mathrm{eV}$ is tangent.

## Comparison with `phase_matches`

For $\beta>0$ the required index $(1-\Delta/E)/\beta$ increases with $E$.
The derived $u$ is nondecreasing in both $a$ and $b$ for $b\ge0$, justifying
the interval bounds. Put $A=(E-\Delta)^2$ and $B=(\beta E)^2$. Substitution
of $u^2=A/B$ into $4u^2(u^2-a)=b^2$ gives the code's polynomial

$$
4A(A-Ba)-(Bb)^2=0 .
$$

For $b=0$ throughout an interval, the candidates reduce to $E=\Delta$
and the roots of $A-Ba=0$. Checking endpoints and the original unsquared
$F$ in each band rejects the spurious sign and avoids interpolation across
gaps. The stationary branch tests band membership directly.

The implementation reproduced the three cases above. The two simple
energies agreed to within $10^{-14}\,\mathrm{eV}$ and the tangent candidate
was $3.9999999853\,\mathrm{eV}$. A double root can split at the square root
of floating-point precision. The relative merge distance $10^{-7}$ accounts
for this effect but can also merge close physical roots. The residual cut
$\lvert F\rvert/E\le10^{-11}$ allows numerical roundoff in polynomial
solutions. It bounds phase mismatch only. Near a tangency even a small
residual can accompany a much larger energy error.

**Verdict:** rederived for forward phase candidates. Neither completeness
near degenerate roots nor the optical data themselves are certified here.
