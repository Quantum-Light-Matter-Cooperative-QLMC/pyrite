# Sommerfeld integration at a finite plane

Validation: cherenkov-sommerfeld-plane

## Outgoing field of a prescribed crossing

Use $e^{-i\omega t}$ and $k=E/(\hbar c)$ in inverse mm.
[Chi et al., Eq. (2)](https://doi.org/10.1038/s41377-024-01712-x)
weight the reciprocal electric field by the phase of the electron current.
Their $e^{-i\omega z/v}$ corresponds to $t=-z/v$. For an oriented path the
transform gives $I_j=\int e^{i\omega t}\mathbf F_j\cdot d\mathbf r$ without
conjugation. Use the [joint slab solution](cherenkov-joint-slab-field.md)
at the exit face of the reciprocal, isotropic, nonmagnetic film. Let
$\hat{\mathbf r}$ point along transverse frequency,
$\mathbf s=\hat{\mathbf z}\times\hat{\mathbf r}$, $w=\sqrt{1-u^2}$,
$\mathbf n=u\hat{\mathbf r}+w\hat{\mathbf z}$ and
$\mathbf p=w\hat{\mathbf r}-u\hat{\mathbf z}$. The reciprocal incident
wave travels along $-\mathbf n$. Its tangential electric amplitudes are
$1,w$. For axial sign $\sigma$ in permittivity $\epsilon$, transversality
gives the p vector per unit tangential field
$\hat{\mathbf r}+\sigma u\hat{\mathbf z}/q$ with $q=\sqrt{\epsilon-u^2}$.
Continuity of tangential electric and magnetic fields gives slab reflection
from inside $r=(Y_1-Y_0)/(Y_1+Y_0)$ with $Y_s=q$, $Y_p=\epsilon/q$, and
round-trip denominator $1-r^2e^{2ikqd}$ for thickness $d$.

A linear cell contributes its initial phased field dotted into displacement
times $(e^{iD}-1)/(iD)$, where
$D=k(c\Delta t-u\hat{\mathbf r}\cdot\Delta\mathbf r+\sigma q\Delta z)$.
The ratio tends to one at matching. For each exterior wave the primitive at
the endpoint is its phased field dotted into the unit velocity divided by
$ik(1/\beta-u\hat{\mathbf r}\cdot\hat{\mathbf v}+\sigma w\hat v_z)$.
Add the entry primitive and subtract both exit primitives. For the direct
downstream wave this subtraction also follows by extending the uniform
exiting trajectory backwards in empty space and subtracting its entire
bound field. Its remaining negative upstream half-line decays in the
evanescent sector. This avoids integrating a growing reciprocal incident
wave to positive infinity. Continue the endpoint expressions analytically.
In uniform vacuum a straight constant-speed trajectory cancels identically.

## Weyl measure and window flux

The outgoing scalar Green function in transverse Fourier space solves the
axial Helmholtz equation with derivative jump $-1$, giving
$i e^{ikw|z-z'|}/(2kw)$. With transverse measure $k^2u\,du\,d\phi/(2\pi)^2$
this replaces $e^{ikR}/(4\pi R)$ in the far field. Positive-frequency
Parseval supplies $1/\pi$ for time-integrated flux. Dividing by photon
energy and converting angular frequency to energy gives the joint slab
normalization $A_j=k I_j\sqrt{\alpha/E}/(2\pi)$. Up to one common phase
the scaled electric and impedance-weighted magnetic fields at transverse
position $\boldsymbol\rho$ and exit distance $L$ are

$$
\begin{pmatrix}\mathcal E\\\mathcal H\end{pmatrix}
=\frac{k}{2\pi}\int_0^{2\pi}d\phi\int_C\frac{u\,du}{w}
 e^{ik(u\hat{\mathbf r}\cdot\boldsymbol\rho+wL)}
 \begin{pmatrix} A_s\mathbf s+A_p\mathbf p\\ A_p\mathbf s-A_s\mathbf p\end{pmatrix}.
$$

Here $\mathbf n\times\mathbf s=-\mathbf p$ and
$\mathbf n\times\mathbf p=\mathbf s$ even on the complex contour.
Conjugate only after synthesizing the fields. Their units are
$\mathrm{mm}^{-1}\mathrm{eV}^{-1/2}$. The signed photon equivalent per eV
per crossing is

$$
\int_W \operatorname{Re}(\mathcal E_x\mathcal H_y^*-\mathcal E_y\mathcal H_x^*)\,dx\,dy.
$$

A single real evanescent transverse frequency carries zero real normal
power in isolation, but interference survives a finite window. For
propagating waves on the whole plane transverse Parseval cancels one
inverse $w$ via the normal projection, leaving
$\sum_j\lvert A_j\rvert^2 u\,du\,d\phi/w$ as required.

The propagating contour ends at $u=1$. Continue to infinity with
$w=+i\sqrt{u^2-1}$ for the full outgoing field. Positive infinitesimal
film loss displaces forward guided poles above the real $u$ axis.
Pass below them, equivalently to the right of the imaginary $w$ axis
since $u\,du/w=-dw$. This includes the guided contribution once.
Keep the deformation clear of exterior primitive poles and return to
the real transverse axis for the decaying tail. Numerical truncation
and contour stability require separate checks.

## Implementation comparison

The reciprocal overlap evaluates each cell from its endpoint with the
opposite phase increment. This gives the same integral as starting at
the initial point. The tangential components in the direct calculation
include $w$ on each radial p component. The contour weights supply $-dw$
and the azimuthal sum supplies $2\pi/N_\phi$. The remaining factor is
$1/\lambda$. The implementation combines complex fields at each point of
a rectangular Gauss rule before evaluating the real flux. It uses neither
Fourier pixels nor the joint scorer.

The full calculation follows the segments

$$
1\to a\to a+1.4i\to1.4i\to iT .
$$

At real index $1\le n\le 1.5$, guided poles have
$\operatorname{Im}w\le\sqrt{1.5^2-1}<1.4$. In the deformed rectangle
$0\le\operatorname{Re}w\le a\le 0.3$ and $0\le\operatorname{Im}w\le1.4$,
$\lvert u\rvert\le\sqrt{3.05}$. For the tested exterior directions
$\hat v_z\ge0.99$ the absolute real directional projection is at most
$\sqrt{3.05}\sqrt{1-0.99^2}+0.3<0.55$, strictly below $1/\beta$.
Thus the deformation crosses no exterior primitive pole.

### Exact evanescent sample

For an axial electron with $\beta=2/3$, $\epsilon=17/8$, $u=5/4$ and
$kd=4\pi/3$, one has $w=3i/4$ and $q=3/4$. The film phase is $-1$,
and the electron time phase at departure is one. The p wave has
$r=(17+8i)/(17-8i)$ and internal coefficient $B/w=(17-8i)/34$.
The transmitted tangential amplitude is $-w$ and reflection vanishes.
The s projection is zero. The endpoint terms give

$$
k I_p=\frac{2u}{i}\left[
\frac{1}{3/2-w}-\frac{8+17i}{34(3/2-q)}
+\frac{-8+17i}{34(3/2+q)}\right]
=-\frac49-\frac{44i}{153}.
$$

The regression compares both complex polarizations to this expression
with an absolute roundoff allowance of $10^{-13}$. It also checks
cancellation in vacuum.

### Numerical checks

At 2.25 eV the independent verifier also solved the forced Maxwell
equations for an axial 230 keV electron. With $b=1/\beta$ and
$h=u/(u^2+b^2-\epsilon)$ the particular tangential fields
$(Z_0H_s,E_r)$ are $(h,bh/\epsilon)e^{ikbz}$ in units of
$Z_0J_z/(ik)$ for the current amplitude $J_z$. Match them plus
homogeneous waves at both interfaces. The outgoing magnetic coefficient
$T_H$ gives $kI_p=2iwT_H$. Integrating azimuth with the radial Bessel
projection and weighting rings by the angle in the rectangle gives
0.00068859261525455 and 0.00051446118657075 photon equivalents/eV at
1 and 2 µm. Direct quadrature agrees within $10^{-12}$ relative.

The regression allows 1% against the
[staggered Maxwell film](cherenkov-disk-rectangle.md) at 160 cells/µm.
The 128 to 160 mesh change was 0.37% or less at this energy. For primary
4 the propagating comparison allows 0.5% against the
[Fourier calculation](cherenkov-joint-slab-field.md#broadband-collection-on-transported-histories).
Doubling Fourier padding changed these samples by less than 0.064%.
These tests reserve fractions of the 5% study target for numerical error.

**Verdict — rederived.** The independent calculation supports the
prescribed crossing in an infinite film. Finite rims and radiation
feedback are outside this claim.

## Matched transported passage

Use primary 4 of the [six silica histories](cherenkov-joint-slab-field.md#broadband-collection-on-transported-histories).
It showed the largest near-plane shift when the
[straight trajectory replaced the transported path](cherenkov-disk-rectangle.md#sensitivity-to-the-electron-path).
The calculation below keeps the same eight transport rows and two clock
cells per row in all three methods. A 230 keV electron enters 1 µm of
silica. The aperture spans 0.25 to 2.25 µm in x and ±2 µm in y.
The first number in each pair refers to 1 µm beyond the exit and the
second to 2 µm.

- $J$ uses the joint propagating amplitudes, 128 Fourier nodes per axis
  and padding factor four.
- $P$ integrates the propagating reciprocal waves directly, using
  $w=t^2$ for $0<t<1$ with 72 Gauss points.
- $F$ uses the full outgoing contour with $a=0.2$, $T=3$ and 36, 36,
  12 and 36 Gauss points on its successive segments.

Both direct calculations use 112 azimuths and a 24 by 48 Gauss rule on
the window. The first ratio measures the combined discrepancy. The second
isolates the contribution of excluded modes up to quadrature error.

| Energy (eV) | $F$ (photon equivalents/eV) | $100(J/F-1)$ (%) | $100(P/F-1)$ (%) |
| --- | --- | --- | --- |
| 1.5 | 0.000468511 / 0.000343864 | +0.4250 / −0.1756 | +0.3807 / −0.1411 |
| 2.25 | 0.000644099 / 0.000523720 | +0.0972 / +0.0022 | +0.0804 / +0.0074 |
| 3 | 0.000797258 / 0.000681943 | +0.0354 / −0.0284 | +0.0420 / −0.0133 |

The three energies use the stored Fourier samples from job 25622.
The regression reconstructs this path from seed 11 and recomputes both
$J$ and $F$. Refining the contour orders by a factor of 1.5, moving
$a$ to 0.15 and $T$ to 4, and using 160 azimuths and a 36 by 72 window
changed $F$ by less than $2\times10^{-12}$ relative at these points.
The regression reserves 0.01% for this quadrature check. This small
sample does not bound errors between energies or for other histories.

### Broadband comparison protocol

Run the rectangle check with the Sommerfeld option on a remote CPU at
revision 50efc10ee95a. For local replay use the three complete logs.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --compare slurm-25625.out --native slurm-25622.out --direct slurm-25642.out
```

The replay compares each repeated Fourier sample with its original
value before integrating. It reports ratios of mean band yields, keeping
each primary intact for the standard errors of the reference and the paired
difference. These errors are in photon equivalents per primary. Separate
the two alternative detector planes and exclude the straight control
from all sample means. On primary 4 vary the contour, tail cutoff,
axial order, azimuth and window separately. The axial control compares
with the extended film at 128 cells/µm. Synthetic response projections
have no measured calibration.

### Broadband results for six transported paths

Job 25642 completed on one CPU in 9 min 53 s with a peak batch RSS of
4,764,928 KiB. All 26 spectra were positive. For the six transported
primaries the 396 repeated Fourier samples agreed with job 25622 to
within $4.45\times10^{-16}$ relative. The table uses 33 energies over
1.5–3 eV. Each uncertainty is one standard error across six primaries.
The difference uses the paired band integrals for each primary.

| Distance (µm) | Outgoing $F$ (photon equivalents/primary) | $J-F$ (photon equivalents/primary) | $100(J/F-1)$ (%) |
| --- | --- | --- | --- |
| 1 | 0.00100733 ± 0.00001151 | $(2.120 \pm 0.178)\times10^{-6}$ | +0.21048 |
| 2 | 0.00075735 ± 0.00000254 | $(5.877 \pm 0.975)\times10^{-8}$ | +0.00776 |

The relative differences use ratios of means. At 1 µm, the direct
propagating yield exceeded the outgoing reference by 0.19614%, while
the Fourier result exceeded the direct propagating yield by 0.01431%.
At 2 µm these differences were +0.01570% and −0.00794%. Partial
cancellation makes the combined difference smaller at the farther plane.

The largest band difference for any primary was +0.2528%. Primary 5
gave the largest absolute spectral differences on both planes, +0.6803%
at 1.828125 eV near the film and −0.2400% at 1.5 eV farther away. The
regressions reconstruct both samples and check the refined outgoing field
against job 25642. Primary 4, which showed the strongest sensitivity to
replacing the transported path with a straight line, gave band differences
of +0.1382% and +0.0018% when both methods used its actual path.

Changing from 17 to 33 energies shifted the two mean band discrepancies
by less than 0.00062 percentage points. For primary 4, varying the
direct integration settings individually changed the full outgoing
spectrum by less than $8.2\times10^{-11}$ relative on the sampled grid.
These changes measure numerical sensitivity separately from sampling
uncertainty. At 33 energies the two synthetic detector projections gave
mean absorbed energy differences of +0.1644% and −0.0025% for the ramp,
and +0.2195% and +0.0447% for the triangle.

The six matched histories meet the 5% study target for these windows
on a laterally infinite film. The [straight disk comparison](cherenkov-disk-rectangle.md#testing-mesh-error-against-the-direct-film)
cannot establish the effect of a sidewall on those histories. Neither
study bounds the total radiation energy needed for a feedback check.
