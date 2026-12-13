# Bulk LPM suppression of electron bremsstrahlung

Validation: `lpm-suppression`. **Anchored** against the Migdal integrals
and asymptotic limits. The scope is a homogeneous amorphous medium with
complete screening. This is a bulk model. It gives no bound on finite-foil
interference, interfaces or aligned crystals.

## Independent derivation

The independent review used [Klein, Eqs. 31, 72–76, 80, 82 and 84](https://arxiv.org/pdf/hep-ph/9802442)
and the [Geant4 dielectric shift](https://geant4.web.cern.ch/documentation/pipelines/master/prm_html/PhysicsReferenceManual/electromagnetic/electron_incident/bremsstrahlung/ebrem.html)
before inspecting the implementation. Let $M=m_ec^2$, $E=T+M$ be the total
electron energy, $k$ the photon energy and $y=k/E$. For layer radiation
length $X_0$ and scattering atom of atomic number $Z$,

$$
E_{\rm LPM}=\frac{\alpha M^2 X_0}{4\pi\hbar c},\qquad
s^2\xi(s)=\frac{E_{\rm LPM} k}{8 E(E-k)},\qquad
s_1=\frac{Z^{2/3}}{184^2},\qquad
\xi=\min(2,\max(1,1+\ln(s)/\ln(s_1))).
$$

This convention gives 76843.83 eV/Å, or about 7.7 TeV/cm.
Expand the hyperbolic functions in the two integrals as

$$
\frac{1}{\sinh(t/2)}=2\sum_{n=0}^\infty e^{-(n+1/2)t},\qquad
\coth(t/2)=1+2\sum_{n=1}^\infty e^{-nt}.
$$

Integrating the damped sine gives terms $s/[(s+n+a)^2+s^2]$, whose sum
is the imaginary part of the digamma function $\psi(a+(1+i)s)$. Hence

$$
G(s)=48s^2[\pi/4-\operatorname{Im}\psi(1/2+(1+i)s)],
$$

$$
\phi(s)=6s+24s^2[\operatorname{Im}\psi(1+(1+i)s)-\pi/4].
$$

Set $\Gamma=1+[(E/M)\hbar\omega_p/k]^2$, $u=s\Gamma$, $A=y^2$ and
$B=2[1+(1-y)^2]$. Cancel common factors between Eqs. 72 and 80. The
correction relative to dielectric suppression alone and the resulting
scaled spectrum are

$$
R=\min\left(1,\xi(s)\frac{A G(u)+B\phi(u)}{A+B}\right),
\qquad \chi_{\rm eff}=\chi_{\rm SB} R/\Gamma.
$$

The shift acts on both spin functions. Equation 84 keeps the original
$\xi(s)$. Capping the small overshoot discussed before Eq. 84 and
applying the same ratio to the entire Seltzer–Berger spectrum are model
choices. In particular, Eq. 81 contains an extra term whose suppression
is uncertain. The calculation is an approximation at logarithmic accuracy.

## Limits and implementation comparison

At small $s$, $G\sim12\pi s^2$ and $\phi\sim6s$. For $y\ll1$,
$\xi=2$ and zero plasma energy this yields
$R\sim3\sqrt{k E_{\rm LPM}/[E(E-k)]}$. Both spin functions approach one
at large argument. Dielectric dominance therefore restores $R=1$ while
the full spectrum still carries $1/\Gamma$.

The independent review confirmed the code's large-argument branch.
The sixth Bernoulli polynomial in the digamma expansion gives
$G=1-31/(1344s^4)$ and $\phi=1-1/(84s^4)$ through order $s^{-4}$.
The next terms are of order $s^{-8}$. The fixed-point update for $s$
contracts in log space by at most $1/(2|\ln s_1|)<0.07$ for $Z\le100$.

At $E=10$ GeV, $k=3$ MeV, $\hbar\omega_p=80.3$ eV, $Z=74$ and
$E_{\rm LPM}=2.7$ TeV, independent bisection and quadrature give
$s=0.0875219161$, $u=0.111535965$ and $R=0.636565761$.
`tests/montecarlo/cascades/test_lpm.py` integrates Eqs. 73–74 directly,
including points on both sides of the asymptotic switch.

The host samples the product $\chi_{\rm SB}R$ on an augmented grid with
128 nodes per decade before inserting the cutoff. The dielectric cell
integrals then supply $1/\Gamma$ once. The partition tests compare both
hard moments with fine log-grid quadrature at relative tolerance 0.0001
and verify that moving the cutoff to a sampled quantile recovers the
corresponding remaining rate.
