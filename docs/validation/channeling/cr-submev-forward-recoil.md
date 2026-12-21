# Forward recoil in the planar slab diagnostic

The claim `cr-submev-forward-recoil` concerns a spinless sensitivity
calculation at 500 keV kinetic energy. Start with the
[free mass shell](cr-recoil-line-energy.md#model). Use photon momentum
subtraction as in [Wistisen and Di Piazza](https://arxiv.org/pdf/1904.02997#page=3),
Eq. (18), and the [reciprocal current projection](cr-submev-transition-current.md)
of [Schulz et al.](https://arxiv.org/pdf/1803.01772#page=6), Eq. (14).
The common potential correction and symmetric vertex below are choices
of this diagnostic.

## Independent derivation

Measure momenta times $c$ in eV. Write $M=m_ec^2$, $E=M+500000$ eV
(with $M$ in eV), $P=\sqrt{E^2-M^2}$ and $\beta=P/E$.
For `forward_orders(px, py, energy, qx)` denote the inputs by
$X,Y,w,Q$ respectively. The photon lies in the $xz$ plane.
In each matched Fourier order use $(E_i,X_i)=(E,X)$ and
$(E_f,X_f)=(E-w,X-Q)$, keeping $Y$ fixed. This pairing at the photon
vertex permits order mixing by the crystal elsewhere. For both sectors
require $E_s>M$ and positive radicands. Forward propagation then gives

$$
Z_s=\sqrt{E_s^2-M^2-X_s^2-Y^2},\qquad
D_s=Z_s-P=\frac{(E_s-E)(E_s+E)-X_s^2-Y^2}{Z_s+P}.
$$

A repulsive potential lowers kinetic energy. Linearizing the axial
momentum at the incident energy gives $dP/dE=1/\beta$, hence the
film generator $G_s=\operatorname{diag}(D_s)-U/\beta$ in eV for evolution
$\exp(i G_s z/(\hbar c))$. The fixed slope omits any dependence of
the potential correction on order or recoil.

Subtracting the squared shells cancels $M^2$ and $Y^2$. With longitudinal
current weight one, the symmetric choice of dimensionless density and
transverse current is

$$
\rho=\frac{E_i+E_f}{Z_i+Z_f},\qquad
J_x=\frac{X_i+X_f}{Z_i+Z_f},\qquad
w\rho-QJ_x=D_i-D_f.
$$

This is the Fourier continuity equation. The same identity holds between
film modes since $G_i-G_f$ cancels the common potential. At zero transfer
the weights become $E/Z_i$ and $X/Z_i$. In the near-axis soft limit
$D_i-D_f$ tends at leading order to $w/\beta-Q(2X-Q)/(2P)$.
Reversing both $X$ and $Q$ changes only the sign of $J_x$ among the
weights. With no potential or kicks, each matched order accumulates
one phase slope throughout. Integrating the reciprocal field times that
current gives cancelling endpoint terms from the two vacuum legs and
film for nonzero phase mismatch, independent of depth subdivision.

## Comparison with the implementation

In `checks/channeling_submev_scattering.py`, `forward_orders` uses
`loss_i` and `loss_f` equal to $P^2-Z_s^2$. The final loss includes
$w(2E-w)$ and the shifted transverse square. Both rationalized offsets,
the current and the density agree. The guards exclude nonphysical photon
energies, $\lvert Q\rvert>w$ and nonpropagating orders.
For a numeric `recoil_py_eV`, `_segments` replaces the kinetic diagonal
with the free offsets and keeps the Toeplitz potential with the incident
slope. It takes the same $J_x$ and longitudinal difference on the free
legs. The film phase uses initial minus final eigenvalues.
`propagate` converts nm to Å and divides by $\hbar c$ in eV Å for
dimensionless phases. Its common screens mix only $x$ orders.
The quadratic baseline uses `recoil_py_eV=None`.

## Independent numerical comparison

Use five orders $n=-2,\ldots,2$, $X_n=\hbar c(0.8+3n)$ with wave
numbers in inverse Å, $Y=50000$ eV, $w=70$ eV and $\theta=0.31$ rad.
Take $M=510998.95$ eV and $\hbar c=1973.269804$ eV Å.
Direct square roots and subtraction at 40 decimal digits gave offsets
within $2.3\times10^{-13}$ eV of the binary64 code. The absolute
differences in current and density were below $2\times10^{-18}$ and
$2.3\times10^{-16}$ respectively.

For a 100 nm film set $U_0=0$, $U_1=2i$ eV, $U_2=1$ eV, with
conjugate negative harmonics and zero higher harmonics. Set the relative
permittivity to one and the three-cell screen covariance to zero.
Let $L$ be thickness divided by $\hbar c$, $\mu=\cos\theta$,
$Q=w\sin\theta$, $J=\mu J_x-\sin\theta$ and
$F=J/[iL(D_i-D_f-w\mu)]$ order by order. Absorb the photon phase
into the initial generator. A single matrix exponential integrates the
source directly, with $e_0$ the central incident order,

$$
\begin{pmatrix}a\\ b\end{pmatrix}
=\exp\!\begin{pmatrix}
iL(G_i-w\mu I)&0\\
\operatorname{diag}(J)&iLG_f
\end{pmatrix}
\begin{pmatrix}e_0\\ \operatorname{diag}(F)e_0\end{pmatrix}.
$$

The dimensionless power $\|b-\operatorname{diag}(F)a\|^2$ was
$1.6930354626362885\times10^{-8}$. For 1, 4 and 13 steps the
implementation agreed within $3\times10^{-18}$ absolute and the
electron trace stayed within $4\times10^{-15}$ of one. An absolute
power tolerance of $2\times10^{-17}$ allows about 50 binary64
rounding units at the exterior power scale $1.8\times10^{-3}$
before cancellation.

**Verdict**. Rederived for this forward diagnostic. These checks
establish internal consistency only. They do not determine physical
scattering rates, backward electron amplitudes or absolute photon yield.
