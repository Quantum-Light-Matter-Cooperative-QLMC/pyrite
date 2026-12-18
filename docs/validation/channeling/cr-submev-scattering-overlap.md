# Thermal scattering in a matched film mode

The claim `cr-submev-scattering-overlap` concerns the finite-grid second
moment of a dimensionless p-polarized amplitude. The electron crosses
the film along $z$, the plane normal is $x$ and the photon lies in the
$xz$ plane. The calculation keeps the incoming and outgoing free legs.
It assumes a fixed speed, no spin and quasi-elastic Markov thermal
diffuse scattering (TDS). There is no electronic energy loss.

## Independent derivation

The [matched current](cr-submev-transition-current.md) uses the momentum
transfer of [Wistisen and Di Piazza, Eq. (18)](https://arxiv.org/pdf/1904.02997#page=3)
and the unconjugated field integral of
[Schulz et al., Eq. (14)](https://arxiv.org/pdf/1803.01772#page=6).
For reciprocal spacing $G$, relative order $j$ and centred residue $r$
in an odd supercell of $N$ periods, define

$$
K=k+(j+r/N)G,\qquad q=(\omega/c)\sin\theta,\qquad
W=\frac{\hbar(K-q/2)}{\gamma m v}.
$$

The two sectors have the same free $y$ evolution because $q_y=0$.
The p vertex is independent of $y$, so one can trace over $y$ before
propagating. This cancellation does not justify integrating over all
azimuths or omitting the $y$ current for s polarization.

Let $a$ be the incident state and $b$ the accumulated amplitude for an
electron that has emitted into this mode. With film thickness $d$ and
unit incident reciprocal electric field, define the source per length

$$
B(z)=\frac{e^{i\omega z/v}}{d}\operatorname{diag}(W E_x(z)+E_z(z)).
$$

Each infinitesimal source must propagate to the segment exit. Use
electron propagators $U_i,U_f$ evaluated at $K,K-q$ respectively. On
a segment of length $h$ this gives

$$
\begin{pmatrix}a\\b\end{pmatrix}_{z+h}=
\begin{pmatrix}
 U_i(h)&0\\
 \int_0^h U_f(h-t)B(z+t)U_i(t)\,dt&U_f(h)
\end{pmatrix}
\begin{pmatrix}a\\b\end{pmatrix}_z .
$$

For each exterior wave of axial slope $l$, use its local face contribution
$B/[i(l+\omega/v+(T_f-T_i)/(\hbar v))]$ with free transverse energies.
Sum these terms acting on $a(0)$ to initialize $b(0)$ and subtract their
downstream counterparts acting on $a(d)$ at exit. The signs follow from
Abel damping. Without scattering the segments reconstruct the matched
integral, which vanishes for a free track in vacuum off shell.

## Common scattering history

For $u=(a,b)^T$ propagate $R=\mathbb E[uu^\dagger]$ by congruence with
each deterministic map. Both components see the same
[TDS phase](cr-lindblad-jump-operators.md). Averaging
$e^{i(\phi(x)-\phi(x'))}$ for a Gaussian Markov increment of length $s$
multiplies every position block, including both cross terms, by

$$
\exp\left\{s\left[C(x,x')-\tfrac12 C(x,x)-\tfrac12 C(x',x')\right]\right\}.
$$

Use the same retained covariance for gain and both losses. Its momentum
quadrature includes $\Delta p/(2\pi)=G/(2\pi N)$, so synthesis is an
unnormalized Fourier sum. State conversion uses unitary transforms.
The finite transfer window is asymmetric. Taking the real part of its
Hermitian covariance averages it with its momentum reversal, giving a
real phase covariance. Depth in Å makes $sC$ and $hB$ dimensionless.

Apply a half step $s=h/2$ on either side of each exact segment. This
symmetric split has global error $O(h^2)$ at fixed grid in the small-step
limit. The multiplier equals one on the diagonal, so
$\operatorname{tr}R_{aa}=1$, and constant covariance cancels. The
dimensionless score is $\operatorname{tr}R_{bb}$ after exit matching.
Periodic position sampling aliases transfers crossing the momentum
boundary. Trace preservation alone cannot establish continuum convergence.

## Comparison

The implementation moves $e^{i\omega z/v}$ into $a$. The direct
reciprocal wave is referenced to the end of the segment and the reflected
wave to its start. Including the signed exit coefficient $L$ gives the
diagonal interference $2\operatorname{Re}(L R_{ab})$ without another
carrier phase. The residue transform shifts the second coordinate by a
positive cell offset. The electron cutoff must exceed the transfer cutoff
to sample the retained kernel.

An independent test used three cells and electron orders $-2$ through
$2$, $G=3$ and $k=0.8$ in inverse Å. The potential had $U_0=0$,
$U_1=2i$, $U_2=1$ eV and zero higher harmonics. Synthetic transfers
$\pm G/3$ each had rate $0.001$ per Å. For 500 keV electrons, a
70 eV photon, $\theta=0.31$ rad, $\epsilon=0.82+0.12i$ and four steps
through 100 nm, the independent score was $0.00011215624796502802$.
The verifier exponentiated the 15-state cyclic random walk, applying
each shift to both bra and ket, and used direct electron matrix
exponentials, a four-equation Maxwell solution and 48-node Gauss–Legendre
integration per segment. The absolute score difference was
$2.71\times10^{-18}$ and the trace error was $1.11\times10^{-15}$.
This comparison tests propagation and matching. It supplies no physical
accuracy bound for sub-MeV scattering.
