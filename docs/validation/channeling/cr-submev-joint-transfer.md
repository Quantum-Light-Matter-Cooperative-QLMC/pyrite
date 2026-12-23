# Signed thermal transfer in the planar film

The claim `cr-submev-joint-transfer` concerns a dimensionless mode power
for a 70 eV p-polarized photon in the $xz$ plane of a 100 nm film.
Assume planar translation symmetry along $y$, a spinless electron
initially at zero $y$ momentum, and common quasi-elastic Markov phase
increments. The transfer distribution is even in $q_y$.

## Independent derivation

Let $R_j$ be the **unnormalized** second moment of the incident and
emitted amplitudes $(a,b)$ in bin $j$ of wave number $j\Delta$.
Both amplitudes receive the same kick because the reciprocal mode
carries zero $y$ momentum. Resolve the [Einstein covariance](cr-lindblad-jump-operators.md)
as $C=\int c(q_y)\,dq_y$, retaining the full pair of $x$ coordinates.
For cutoff $m\Delta$, combine both signs into

$$
B_n(x,x')=2\int_{\max(0,n-1/2)\Delta}^{\min(m,n+1/2)\Delta}
 c(x,x';q_y)\,dq_y,\qquad 0\le n\le m.
$$

The first and last positive intervals have half width. The integration
includes the Fourier measure $dq_y/(2\pi)$ through $c$. With
$C_*=\sum_n B_n$, the [common screen](cr-submev-scattering-overlap.md)
acts elementwise on all four history blocks as

$$
\partial_z R_j=B_0R_j+\sum_{n=1}^m \frac{B_n}{2}(R_{j-n}+R_{j+n})
-\frac{C_*(x,x)+C_*(x',x')}{2}R_j .
$$

Thus the [Fourier multiplier](cr-planar-exit-out-of-plane.md) for length
$s$ at conjugate coordinate $\eta$ is

$$
\exp\left[s\left(\sum_{n=0}^m B_n\cos(n\Delta\eta)
-\frac{C_*(x,x)+C_*(x',x')}{2}\right)\right].
$$

Here $\Delta$ is in inverse Å, $\eta,s$ in Å and $B_n$ in inverse Å.
At zero frequency the diagonal exponent vanishes, conserving total
electron trace before projection. A single constant rate $r$ in bin one
gives independent positive and negative Poisson counts of mean $sr/2$.
When only bin zero contributes, no history changes bin.

For each coherent segment use the [forward shell](cr-submev-forward-recoil.md)
with $Y=\hbar c j\Delta$ in eV. If $X$ is incident transverse momentum
times $c$ along $x$ and $Q$ its photon counterpart, then

$$
Z_i^2=E^2-M^2-X^2-Y^2,\qquad
Z_f^2=(E-w)^2-M^2-(X-Q)^2-Y^2,\qquad
J_x=\frac{2X-Q}{Z_i+Z_f}.
$$

Take positive roots, total energy $E$, rest energy $M$ and photon
energy $w$. The common $Y^2$ cancels in the difference of squares but
survives in the sum of roots. Consequently both the propagated phases
and the downstream free leg require the current bin. For signed exit
coefficient $L_j$ mapping $b\mapsto b+L_ja$, the score per bin is

$$
\operatorname{tr}\left(R_{bb,j}+L_jR_{aa,j}L_j^\dagger\right)
+2\operatorname{Re}\operatorname{tr}(L_jR_{ab,j}).
$$

In the common quadratic approximation the scalar $y$ phase cancels
under congruence and the vertex loses its $Y$ dependence. Summing
over all bins then recovers the truncated planar calculation, subject
to numerical losses at the momentum boundaries.

## Implementation comparison

In `checks/channeling_submev_joint.py`, `transfer_bins` supplies clipped
positive quadrature panels. The even branch of `_tds_order_strengths`
includes both signs and the two-dimensional Fourier normalization
$2/(2\pi)^2$. The real part in `joint_generator` symmetrizes the
finite $x$ window under momentum reversal. The diagonal comes from
the sum at zero cell separation before cosine weighting, as required.
The [research calculation](../../research/physics/channeling-submev-envelope.md#joint-thermal-transfers)
calls $B_n$ the gain $C_n$.

In `checks/channeling_submev_scattering.py`, `_screen` appends zeros
on the bin axis and projects after inversion. The index origin cancels
in the convolution. In `joint_power`, the zero-bin incident index
selects residue zero. Each signed bin supplies its own $Y$ to
`_segments`, including the exit coefficient used by `_evolve`.
The half screens span $500/\text{steps}$ Å each. Full interior screens
combine adjacent halves before projection.

## Independent numerical check

Use one cell, a single unit-length screen, and four equally likely
kicks $(\pm1,\pm1)$ in order and bin at integrated rate $0.4$.
Initialize $(a,b)=(1,1+2i)$ at the origin. For $n$ events the two
positive-step counts $i_x,i_y$ are conditionally independent binomials,
so the weight at $(2i_x-n,2i_y-n)$ is

$$
e^{-0.4}\frac{0.1^n}{n!}\binom{n}{i_x}\binom{n}{i_y}.
$$

Direct summation through twelve events gives $0.06804308699486449$
at $(1,1)$ in the incident block. The screen gives $0.06804308699486453$.
With 31 samples per axis and retained indices $-3$ through $3$, no
included path wraps. Across all complex history blocks the maximum
absolute difference was $1.04\times10^{-15}$. The omitted Poisson
mass is below $7.44\times10^{-16}$ before multiplying by the largest
initial entry of magnitude five.

**Verdict.** Rederived for the finite screen and matched propagation.
The check uses synthetic rates and requires no external reference
data or hardware comparisons. Neither the omitted physical transfer
tail nor the continuum yield is bounded by this check.
