# Angular acceptance of thermal transfers

A fresh reviewer derived `cr-submev-transfer-tail` before inspecting
`checks/channeling_submev_tail.py`. The observable is a single-scattering
optical depth at normal incidence in a uniform column of independent
carbon sites. The partition uses the **transfer** window, independent
of the electron propagation grid.

## Independent derivation

For elastic scattering through angle $\theta$ at wave number $k=p/\hbar$,
write $\mu=(1-\cos\theta)/2$. The full transfer $Q$ and its transverse
projection $r$, both in inverse ångströms, obey

$$
Q^2=4k^2\mu,\qquad r=Q\sqrt{1-\mu},\qquad d\Omega=2\,d\mu\,d\phi .
$$

The variance of the random phase **factor** for independent isotropic
Gaussian displacements $\mathbf u$ with one-axis variance $a^2$ is
$D(Q)=1-|\langle e^{i\mathbf Q\cdot\mathbf u}\rangle|^2=1-e^{-a^2Q^2}$.
For column density $N$ in Å⁻² and differential cross section $S$ in
Å²/sr the depth integrated over azimuth is
$d\tau=4\pi N D(Q)S(\mu)\,d\mu$. The ELSEPA 2020 carbon calculation
{cite:p}`salvat2005` supplies a spin-inclusive cross section in cm²/sr.
Multiply by $10^{16}$ to convert areas.

For the first Born comparison use the
[zero harmonic](cr-lindblad-jump-operators.md) of the screened atomic
potential model. For an electrostatic interaction, trace the product
of two free positive-energy projectors
$P(\mathbf p)=(1+H_D(\mathbf p)/E)/2$, where $H_D$ is the free Dirac
Hamiltonian and $E$ includes rest energy. The initial spin average gives

$$
\tfrac12\operatorname{Tr}(P_fP_i)
=\tfrac12\left(1+\frac{m^2c^4+p^2c^2\cos\theta}{E^2}\right)
=1-\beta^2\mu .
$$

With $v=\beta c$ and atomic Fourier potential $\tilde V$ in eV Å³,
the Born law $S=(1-\beta^2\mu)|k\tilde V(Q)/(2\pi\hbar v)|^2$
has units of area. Substitution of $4\pi\,d\mu=2\pi Q\,dQ/k^2$
recovers the scalar projected measure in the small-angle limit.
The projected calculation uses $Q=r$ and drops the spin factor, giving
$d\tau=ND(r)|\tilde V(r)/(\hbar v)|^2r\,dr/(2\pi)$ up to the kernel
cutoff of 10 000 Å⁻¹.

For positive side distances $X_-,X_+,Y$, the allowed first-quadrant
angles satisfy $\cos\phi\le X/r$ and $\sin\phi\le Y/r$. Reflection
across the horizontal axis gives the fraction

$$
F(r)=\frac{1}{\pi}\sum_{X\in\{X_-,X_+\}}
\left[\arcsin\min(1,Y/r)-\arccos\min(1,X/r)\right]_+ ,
\qquad F(0)=1 .
$$

Weight forward transfers by $F$ and $1-F$. Count the entire backward
hemisphere separately, even when $r$ vanishes. The transport moment
weights each contribution by $1-\cos\theta=2\mu$.

## Comparison and verdict

`aperture` and `integrate` implement these factors, including the solid
angle Jacobian and the backward split. The partition is invariant under
horizontal reflection. Zero variance removes all diffuse scattering.
For $k=1$, $a^2=1/4$, unit column and constant unit cross section,
integration up to $\mu=b$ gives

$$
\tau=4\pi(b+e^{-b}-1),\qquad
\tau_{\rm tr}=8\pi[b^2/2+(1+b)e^{-b}-1].
$$

The reviewer's order-16 check at $b=1/2,1$ with all side distances
equal to 2 agreed within $3\times10^{-15}$ absolute. The regression
allows $10^{-13}$ for floating-point summation. Units, limits and
signs pass. **Rederived** for this partition. The free-atom law and
independent displacements remain model assumptions. See the
[diamond comparison](../../research/physics/channeling-submev-envelope.md#large-transfer-budget)
for interpolation sensitivity and scope.
