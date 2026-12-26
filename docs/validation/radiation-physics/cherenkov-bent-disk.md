# Radiation from a bent track through a dielectric disk

Validation: cherenkov-bent-disk

{source}`tests/montecarlo/spectrum/test_cherenkov_bent_disk.py::_bent_disk`
takes photon energy in eV, a real index, straight clock legs in mm and
exterior speeds in units of $c$. A forward electron crosses a nonmagnetic
disk of thickness 1 µm from the centre of its entrance face. Vacuum
surrounds the disk. The radius is in µm, with an infinite film as a
control. The two windows measure signed photon equivalents per eV at
1 and 2 µm beyond the exit. Each hemisphere measures radiated energy
in eV per eV. All four quantities refer to one crossing.

## Independent field equations

Start from the Maxwell curls and Poynting flux (Jackson, *Classical
Electrodynamics*, 3rd ed., §§6.3 and 6.7). Transform with
$e^{i\omega t-i\mathbf u\cdot\mathbf x}$, where $k=\omega/c$,
$\mathbf x=k\boldsymbol\rho$ and $s=kz$. Use physical transverse area
in the forward transform. Divide transformed electric and impedance-scaled
magnetic fields by $Z_0 Q/k$ for charge $Q$, and current by $Q$.
Then $\nabla\times\mathbf E=i\mathbf H$ and
$\nabla\times\mathbf H=\mathbf j-i\mathbf D$ in scaled coordinates.
A track with slope $\mathbf a=d\boldsymbol\rho/dz$ gives

$$
\mathbf j=(\mathbf a,1)e^{i(\omega t-\mathbf u\cdot\mathbf x)}.
$$

The longitudinal velocity cancels the delta function Jacobian.
In the transverse basis $\hat{\mathbf u},\hat{\mathbf v}
=\hat{\mathbf z}\times\hat{\mathbf u}$, set
$\mathbf g=-\hat{\mathbf z}\times\mathbf H_t$. The normal curls give
$H_z=u E_v$ and $D_z=-u g_u-i j_z$. Eliminating both gives

$$
\begin{aligned}
\partial_s\mathbf E_t &= i\mathbf g
 -i\mathbf u\,\epsilon^{-1}(u g_u+i j_z),\\
\partial_s\mathbf g &= i\epsilon\mathbf E_t
 -i u^2\hat{\mathbf v}E_v-\mathbf j_t .
\end{aligned}
$$

Here $\epsilon$ multiplies by the relative permittivity in real space.
The normal equation uses multiplication by its reciprocal before projection.
For each azimuthal order $m$, the inverse transverse transform uses
$e^{im\theta}u\,du/(2\pi)$ times $i^m J_m(xu)$ for a scalar.
For vectors in the local polar frame the corresponding matrix is

$$
B_m(y)=i^m\begin{pmatrix}
-i J'_m(y)&-m J_m(y)/y\\
m J_m(y)/y&-i J'_m(y)
\end{pmatrix},\qquad y=xu .
$$

The diagonal follows by differentiating the angular integral and the
off-diagonal by integrating its azimuthal derivative. Thus the disk
indicator acts through the kernel
$\int_0^{kR} B_m(xu)^\dagger B_m(xu')x\,dx$ with measure $u'\,du'$,
using the scalar kernel for the normal field. Add the identity to this
operator times $n^2-1$ or $n^{-2}-1$, respectively. Circular symmetry
decouples orders in propagation, while the rectangular window mixes them.

## Two outgoing boundary conditions

On an exterior leg put $b=c\,dt/dz-\mathbf u\cdot\mathbf a$ and
$\mathbf K=(\mathbf u,b)$. Since $\mathbf K\cdot\mathbf j=j_z$,
the uniform vacuum particular solution follows directly from the curls,

$$
\mathbf E_b=\frac{i(\mathbf j-\mathbf K j_z)}{K^2-1},\qquad
\mathbf H_b=\mathbf K\times\mathbf E_b .
$$

A subluminal leg has $K^2\ge 1/\beta^2>1$. For the remaining fields
choose $w=\sqrt{1-u^2}$ positive real or positive imaginary and
$Y=\operatorname{diag}(1/w,w)$. The tangential pair on each face is

$$
(\mathbf E_t,\mathbf g)
=(\mathbf E_{b,t},\mathbf g_b)+(\mathbf f_\pm,\pm Y\mathbf f_\pm),
$$

with minus at entry and plus at exit. For constant interior evolution
matrix $M$, source $S$ and scaled thickness $h$, equate the exit pair
to the entry pair propagated by $e^{Mh}$ plus
$\int_0^h e^{M(h-s)}S(s)\,ds$. Equivalently project onto each left
eigenvector and propagate its scalar equation from the end that avoids
exponential growth. In vacuum the straight particular solution satisfies
both faces, so both outgoing amplitudes vanish. A kink changes that
particular solution and can radiate even in vacuum.

## Positive-frequency flux

At scaled distance $l$ from the exit, inverse transform
$e^{iwl}(\mathbf f_+,Y\mathbf f_+)$ with measure
$d^2u/(2\pi)^2$ to get $\mathcal E,\mathcal G$. The physical time
transform restores $Z_0 Q k$, and physical area contributes $k^{-2}$.
Real fields give $1/\pi$ in positive-frequency Parseval. Changing
from angular frequency to photon energy yields
$Z_0 Q^2/(\pi\hbar)=4\alpha$ for one electron. Thus

$$
\frac{dN_W}{dE}=\frac{4\alpha}{E}\int_{kW}
\operatorname{Re}(\mathcal E\cdot\mathcal G^*)\,d^2x,\qquad
\frac{dU_\pm}{dE}=\frac{4\alpha}{2\pi}
\sum_m\int_0^1\left(
\frac{\lvert f_{\pm,m,u}\rvert^2}{w}
+w\lvert f_{\pm,m,v}\rvert^2\right)u\,du .
$$

The outward normal reverses upstream, cancelling the magnetic sign.
Transverse Parseval removes cross terms on a whole plane. Evanescent
waves then have purely imaginary admittance, but contribute through
interference on a finite window, as in the
[Weyl construction](cherenkov-sommerfeld-plane.md). An infinite film
can also carry energy laterally in guided modes. A mirror reflection
of both track and aperture leaves the flux unchanged.
