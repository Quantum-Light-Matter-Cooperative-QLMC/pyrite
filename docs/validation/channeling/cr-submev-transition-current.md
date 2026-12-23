# Matched transition current in a planar slab

For `cr-submev-transition-current`, [Wistisen and Di Piazza](https://arxiv.org/pdf/1904.02997#page=3),
Eqs. (16), (18), (19), fix the final bra and the photon momentum subtraction.
Relabel their plane normal as $x$ and use an unfolded final basis. We take
only the transfer structure from the spinor calculation.
[Schulz et al.](https://arxiv.org/pdf/1803.01772#page=6), Eq. (14), gives
the unconjugated reciprocal field dotted into the current. Equation (19)
illustrates coherent addition for distributed polarization. Here we retain
the complex integral for a unit electric field, before the power
normalization in Eq. (14).

## Independent derivation

For a common real potential use $H=v p_z+H_\perp$, with
$H_\perp=(p_x^2+p_y^2)/(2M)+U$ and $M=\gamma m$. This neglects spin,
collisions, longitudinal curvature and backward electron waves.
Subtracting the conjugate final equation times the initial state from the
initial equation times the final bra cancels $U$. In units of electron charge,

$$
\begin{aligned}
\rho&=\psi_f^*\psi_i,\qquad J_z=v\rho,\\
\mathbf J_\perp&=\frac{\hbar}{2\mathrm i M}
(\psi_f^*\nabla_\perp\psi_i-\psi_i\nabla_\perp\psi_f^*),\\
\partial_t\rho+\nabla\cdot\mathbf J&=0.
\end{aligned}
$$

Integrating the first-order equation across either finite step gives
continuous envelopes, hence continuous normal current. Write
$\mathbf q=(\omega/c)\sin\theta(\cos\phi,\sin\phi)$ and
$\mathbf K_j=(k+jG,0)$ for reciprocal spacing $G$. Each outgoing order
$j$ has transverse wavevector $\mathbf K_j-\mathbf q$. Fourier analysis
with $e^{-\mathrm i\mathbf q\cdot\mathbf r_\perp}$ makes the normalized
current diagonal in order with weights

$$
\mathbf W_j=\left(\frac{\hbar(\mathbf K_j-\mathbf q/2)}{Mv},1\right).
$$

For bulk eigenvectors $a,b$ let $R=b^\dagger a$ and
$(X,Y)=v\sum_j b_j^*a_j\mathbf W_{j,\perp}$. Subtract the two transverse
Hamiltonians between these vectors. The same potential matrix cancels and
the difference of kinetic squares gives

$$
\hbar(q_x X+q_y Y)=(E_a-E_b)R,\qquad Y=-\frac{\hbar q_y}{2M}R.
$$

Here $E_b$ includes the free $y$ recoil. Removing it gives
$\hbar q_x X=(E_a-E_{b,x})R$, including the regular limit at $q_x=0$.

## Complex overlap

With $U_s(l)=\exp[-\mathrm iH_{\perp,s}l/(\hbar v)]$ for sector $s=i,f$,
propagate $a(z)=U_i(z)e_0$ and $b(z)=U_f(z-d)e_m$ inside. Continue each
face value outside with its free propagator. Choosing the photon carrier
phase origin at entrance gives the dimensionless amplitude for final order $m$,

$$
A_m=\frac1d\int_{-\infty}^\infty dz\,e^{\mathrm i\omega z/v}
\mathbf E_{\rm rec}(z)\cdot\sum_j b_j(z)^*a_j(z)\mathbf W_j .
$$

Only the electron bra is conjugated. Expand the propagators spectrally.
Each pair has phase slope $h=(\hbar\omega-E_a+E_b)/(\hbar v)$. For a
reciprocal wave with axial slope $l$, the interior integral divided by $d$
is $e^{\mathrm i u/2}\operatorname{sinc}(u/2)$ for $u=(h+l)d$ and
$\operatorname{sinc}(x)=\sin(x)/x$, apart from its entrance coefficient.
Abel damping gives $1/[\mathrm i(h+l)d]$ upstream and its negative
downstream, each multiplying the local face coefficient and using free
energies. With a free track and no optical contrast the three terms
telescope to zero off the free shell.

Use $e^{-\mathrm i\omega t}$ and $w=\sqrt{\epsilon-\sin^2\theta}$ on
the passive branch. Reciprocal waves have wavevectors
$(-\mathbf q,\sigma w\omega/c)$, $\sigma=\pm1$. For tangential electric
amplitude one, the s wave has zero axial field and the p wave has
$E_z=\sigma\sin\theta/w$. Continuity of tangential fields matches the sums
of electric amplitudes and the sums weighted by $\sigma w$ (s) or
$\sigma\epsilon/w$ (p). At exit the incident tangential amplitudes are
$1$ and $\cos\theta$ respectively. There is no illumination from upstream.

In vacuum the bulk resonance gives $E_a-E_b=\hbar\omega(1-\beta\cos\theta)$.
To dipole order, continuity gives $R=q_x X/[\omega(1-\beta\cos\theta)]$.
The s and p projections of the bulk current divided by $v$ thus reduce to

$$
\frac{X}{v}\left(-\sin\phi,\cos\phi\frac{\cos\theta-\beta}{1-\beta\cos\theta}\right)
$$

up to common propagation phase. This limit tests interference with the longitudinal term.

## Comparison

`matched_mode` uses $\hbar c$ in eV Å, $10d_{\rm nm}$ in Å and $Mc^2$
in eV. Its entrance bra and exit ket phases multiply the spectral
propagators. Changing variables to $1-z/d$ gives the direct wave, while
the reflected wave uses $z/d$ with one film transit. Upstream only incident
order zero contributes. Downstream every outgoing order contributes.
The reciprocal admittance factors solve the two face conditions above,
and the longitudinal projection reverses sign for both reflected waves.

An independent three-order numerical check used $j=-1,0,1$,
$G=3\,\mathrm{Å}^{-1}$, $k=0.8\,\mathrm{Å}^{-1}$ and a Hermitian Toeplitz
potential with first row $(0,2\mathrm i,1)$ eV. At $\gamma=2$,
$\hbar\omega=70$ eV, $(\theta,\phi)=(0.31,0.82)$ rad, $d=100$ nm and
$\epsilon=0.82+0.12\mathrm i$, direct matrix exponentials, a four-equation
optical solve and 96-node Gauss–Legendre integration plus analytic free
legs differed by at most $4.8\times10^{-16}$ in absolute complex amplitude
across both current parts, polarizations and all orders. This checks the
model algebra at double precision. Absolute yield and experimental width
remain outside the claim.

## Folded orders and beam average

Set $K_i=k_x$, $K_f=k_x-q_x$. Fold separately as
$K_s=\kappa_s+m_sG$ with integer $m_s$.
[Wistisen and Di Piazza, Eq. (18)](https://arxiv.org/pdf/1904.02997#page=3)
gives $n_B=(\kappa_i-q_x-\kappa_f)/G=m_f-m_i$. Hence initial order
$m_i+j$ couples to final order $m_f+j$. In either basis the physical
wavevector is $K_s+jG$, so the vertex remains diagonal in relative order
$j$ even across a zone edge. Truncate symmetrically in $j$ and retain the
same potential matrix since order differences are invariant. A cyclic
shift of a truncated basis would replace momenta at its edges.

By [entry projection](cr-initial-occupation.md), the entrance amplitude is
$C_{m_i n}^*$, the conjugate centre row, of squared norm one. Keep the
coherent sum over bands for each incident plane wave. For aligned
plane-normal rms divergence $\sigma=0.002$ rad set
$k_x=\gamma\beta mc\,\sigma t/\hbar$ and incident $p_y=0$. Average powers
and interference terms $P$ over independent incident waves,

$$
\langle P\rangle=\int_{-6}^{6} e^{-t^2/2}P(k_x)\,dt/\sqrt{2\pi}.
$$

No additional band-population factor enters. The diagnostic leaves the
weights unnormalized. A constant therefore returns that constant times
the incident mass $\operatorname{erf}(6/\sqrt{2})$, and the omitted
probability is $1.97\times10^{-9}$. This does not bound omitted power.

With 64 Gauss–Legendre nodes and test integrands $1,t,t^2,t^4$, all four
moments agreed with analytic truncated Gaussian moments to within
$2\times10^{-15}$. For the same three-order optical parameters as above,
using diamond(111) with bonding charge at 293.15 K and
$k_x=G/2+0.001\,\mathrm{Å}^{-1}$ changed orders from $(0,1,2)$ to
$(-1,0,1)$ across emission. Direct unfolded matrix propagation agreed
within $5.8\times10^{-16}$ in absolute amplitude.
