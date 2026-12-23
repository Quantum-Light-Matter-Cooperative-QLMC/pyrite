# Spin-averaged thermal scattering at finite forward angles

The claim `cr-submev-angular-amplitudes` compares two thermal gains at
one plane of fixed depth. Both use the same free-atom differential cross
section. Only one retains the angular phases and spin overlap.
The collision law uses a fixed incident direction and resets spin after each event.
First take normal incidence.

## Independent derivation

ELSEPA 2020 (`vendor/xsgen/elsepa/elsepa2020.f`, `DPWA` and the
`scatamp.dat` writer) gives complex direct and spin-flip amplitudes
$F,G$ in cm. Multiply each by $10^8$ for the panel in Å passed to
`angular_gain(x, y, k, variance, panel, *, scalar=False)`.
For transverse orders $x_i$ at common $y>0$ and incident wave number
$k$ (all in inverse Å), set

$$
r_i^2=x_i^2+y^2,\quad c_i=\sqrt{1-r_i^2/k^2},\quad
\mu_i=(1-c_i)/2,\quad \mathbf{Q}_i=(x_i,y,k(c_i-1)).
$$

Restrict to $r_i<k$. Since $r=k\sin\theta$, the
[forward measure](cr-submev-transfer-tail.md) is
$d\Omega=dx\,dy/(k^2 c)$. Each amplitude therefore carries
$1/(k\sqrt{c})$ in transverse coordinates.

The scattering-plane normal is $\hat{\mathbf{n}}_i=(-y,x_i,0)/r_i$.
For spin matrix $M_i=F_i I+iG_i\boldsymbol{\sigma}\cdot\hat{\mathbf{n}}_i$
at $\mu_i$, tracing against the unpolarized state $I/2$ removes
the mixed terms because every Pauli matrix has zero trace. Thus

$$
S_{ij}=\tfrac12\operatorname{Tr}(M_i M_j^\dagger)
=F_i F_j^*+G_i G_j^*\frac{x_i x_j+y^2}{r_i r_j}.
$$

A constant phase convention on either amplitude cancels. The scalar
control uses $\sqrt{S_{ii}S_{jj}}$ in place of $S_{ij}$.
For independent Gaussian displacements $\mathbf{u}$ with variance
$v$ in Å² per axis, the mean phase is
$D(\mathbf{Q})=\exp(-v\lVert\mathbf{Q}\rVert^2/2)$.
Centering $\exp(-i\mathbf{Q}_i\cdot\mathbf{u})$ gives the
[Einstein covariance](cr-lindblad-jump-operators.md) and hence

$$
K_{ij}=\frac{S_{ij}}{k^2\sqrt{c_i c_j}}
\left[D(\mathbf{Q}_i-\mathbf{Q}_j)
-D(\mathbf{Q}_i)D(\mathbf{Q}_j)\right].
$$

This Hermitian gain in Å⁴ is positive semidefinite as the entrywise
product of a Gram matrix and a covariance. At $v=0$ it vanishes.
Both diagonals equal $S_{ii}(1-e^{-4vk^2\mu_i})/(k^2c_i)$.
The longitudinal difference contributes even at common $y$.

## Frozen direction in the plane of observation

Allow a fixed incoming wavevector $(a,0,h_0)$ with
$h_0=\sqrt{k^2-a^2}>0$. Keep $x_i,y$ as **transfers** in the lab.
For the elastic exit $(a+x_i,y,b_i)$ define

$$
b_i=\sqrt{k^2-(a+x_i)^2-y^2},\qquad
d_i=b_i-h_0=-\frac{2ax_i+x_i^2+y^2}{b_i+h_0}.
$$

Require the whole retained rectangle to have $b_i>0$. Use
$\mathbf Q_i=(x_i,y,d_i)$ and $\mu_i=\lVert\mathbf Q_i\rVert^2/(4k^2)$.
In the frame with third axis along incidence and first axis
$(h_0,0,-a)/k$, the outgoing transverse coordinates are
$t_i=(h_0 x_i-a d_i)/k$ and $y$. Replace $x_i$ by $t_i$ in the spin
normal and its norm only. The overlap remains even in $y$. At zero
transfer the covariance vanishes and the normal can be set to zero.

The lab exit gives $d\Omega=dx\,dy/(k b_i)$, while path length per
unit film depth is $k/h_0$. Hence the denominator of $K_{ij}$ becomes
$h_0\sqrt{b_i b_j}$. Site weighting and integration now give the
rate per longitudinal Å. At $a=0$ this recovers the normal result.
Both histories use the same fixed direction at each collision, even
after kicks. This does not propagate a direction-dependent collision
operator on a superposition of incoming orders.

## From orders to the screen

Multiply by site density harmonics and integrate over the reduced
$x$ interval and both signs of $y$. The gain is even in $y$.
For bin spacing $h$ and cutoff $mh$, the positive interval in bin
$n$ is $[(n-1/2)h,(n+1/2)h]\cap[0,mh]$. Double its integral,
including the two truncated end bins. The angular measure already
normalizes the cross section. Multiplying Å⁴ by inverse volume and
inverse area gives a rate per Å.

Let $B_n(X,X')$ be these rates after transforming the orders with
$e^{ix_iX-ix_jX'}$. The [common screen](cr-submev-joint-transfer.md)
at conjugate coordinate $\eta$ multiplies each history pair over
length $s$ by

$$
\exp\left\{s\sum_{n=0}^m\left[
B_n(X,X')\cos(nh\eta)
-\tfrac12\left(B_n(X,X)+B_n(X',X')\right)\right]\right\}.
$$

The loss uses the real diagonal of the same gain. At $\eta=0$ the
position diagonal is unchanged. The off-diagonal phase survives,
and exchanging the coordinates conjugates the multiplier.

## Implementation comparison

`angular_gain` uses the rationalized half-angle variable and the
opposite sign for the longitudinal component throughout. A common
reflection leaves both squared norms invariant. Its three-component
Gram product reproduces the spin trace. As an independent check,
take $k=8$, $x=(-3,1,5)$ and $y=2$ in inverse Å, $v=0.03$ Å²,
and linear panels with endpoints at $\mu=0,1/2$ of
$F=(1+2i,3-i)$ and $G=(0,4+i)$ in Å. Direct two-by-two Pauli
matrix products give $K_{13}=-0.008301569-0.002456784i$ Å⁴.
The maximum absolute difference over the matrix before rounding
was $1.4\times10^{-17}$ Å⁴.

For 500 keV carbon the squared amplitudes agreed with the ELSEPA
cross-section table to $1.15\times10^{-5}$ relative. Six significant
digits allow about $5\times10^{-6}$ relative rounding per component,
twice that after squaring, plus the independent cross-section rounding.
The $2\times10^{-5}$ check tests table consistency only.

`angular_bins` integrates each residue over one cell of width $g/N$
for reciprocal period $g$ and $N$ cells. It assigns that integral
to the cell center for the spatial phases. For maximum order $H$,
removing the last row and column of every nonzero residue leaves
exactly the centers $jg/N$ for integers $-NH \le j \le NH$. This
principal submatrix preserves positivity and restores symmetric support.
The clipped positive panels and factor of two match the signed bins.

For diamond (111) at 293.15 K, three cells, order cutoff two,
$h=4$ inverse Å, $m=3$ and order-eight quadrature, the complex
`joint_generator` on nine spatial and nine frequency points retained
an imaginary part up to $1.48\times10^{-7}$ inverse Å. The maximum
Hermiticity defect under coordinate exchange and cell-offset reversal
was below $4\times10^{-21}$ inverse Å. The zero-frequency diagonal
residual was below $4\times10^{-22}$ inverse Å.

With the same linear panels and $a=2$ inverse Å, the independent
Pauli calculation gives $K_{13}=-0.00888105918-0.00543312766i$ Å⁴.
At $a=0,\pm2$ inverse Å the maximum absolute discrepancy across the
three matrices was $1.4\times10^{-17}$ Å⁴.

For the same diamond geometry and quadrature as above, set $m=2$,
$a=0.6k$, $F=1$ Å and $G=0$. Independent double integration of
the diagonal over $|x|\le(2+1/6)g$ and $|y|$ in the intervals
$[0,2],[2,6],[6,8]$ in inverse Å gives rates of
$3.15437344,10.39338453,9.12958832$ in units of $10^{-6}$ per
longitudinal Å. The bin traces agreed within $1.2\times10^{-15}$
relative before rounding.

**Verdict.** Rederived for the finite forward model. These checks
do not establish aperture convergence or a physical linewidth.
