# Scattered flux from an off-axis disk crossing

Validation: cherenkov-offset-disk

## Claim and conventions

The test routine `_offset_modes(radius, offset, resolution, max_mode, *, padding=1, index=1.46)`
computes the scattered flux of an electron moving uniformly along $+z$
at $\beta=0.8$ through a scalar, nonmagnetic dielectric disk one vacuum
wavelength thick. At photon energy $E_\gamma=2$ eV, collect signed
scattered flux through $0.5\le r\le 2$ at distances 1 and 2 beyond the
exit, in units of the vacuum wavelength $\lambda$. A missing radius extends
the film through the absorber. This finite-plane diagnostic excludes
detector response and heating.

## Independent derivation

Take the two-sided transform with $e^{+i\omega t}$ as in the
[vacuum charge transform](optical-finite-boundary-field.md). Write
$\tilde{\mathbf E}=(qZ_0/\lambda)\mathbf e$ and
$\tilde{\mathbf H}=(q/\lambda)\mathbf h$ for charge $q$ and vacuum
impedance $Z_0$. The transforms have units V·s/m and A·s/m.
With coordinates in wavelengths, $k=2\pi$ and offset $b$ along $x$,
Maxwell's curls (Jackson, *Classical Electrodynamics*, 3rd ed., §6.3) give

$$
\nabla\times\mathbf e=ik\mathbf h,\qquad
\nabla\times\mathbf h=\hat{\mathbf z}\,\delta(x-b)\delta(y)e^{ikz/\beta}-ik\epsilon_r\mathbf e .
$$

The axial speed cancels the inverse speed from transforming the moving
delta function. Expand cylindrical components in $e^{im\phi}$ with
coefficients normalized by $1/(2\pi)$. For $b>0$ each axial current
coefficient is $\delta(r-b)e^{ikz/\beta}/(2\pi r)$. The disk has
$\epsilon_r=n^2$ inside and 1 outside, so no orders mix. Subtracting
the vacuum equations gives the outgoing scattered solution

$$
(\nabla\times\nabla\times-k^2\epsilon_r)\mathbf e_s
=k^2(\epsilon_r-1)\mathbf e_v,\qquad
\mathbf h_s=(ik)^{-1}\nabla\times\mathbf e_s .
$$

An independent vacuum reference follows from $\gamma=(1-\beta^2)^{-1/2}$,
$\kappa=k/(\beta\gamma)$ and
$G=e^{ikz/\beta}K_0(\kappa\lvert\mathbf r_\perp-b\hat{\mathbf x}\rvert)/(2\pi)$.
The charge transform gives

$$
\mathbf e_{v,\perp}=-\beta^{-1}\nabla_\perp G,\qquad
e_{v,z}=-ikG/(\beta^2\gamma^2),\qquad
\mathbf h_v=\beta\hat{\mathbf z}\times\mathbf e_v .
$$

Equivalently, the radial Green equation has regular and decaying solutions
$I_{\lvert m\rvert}$ and $K_{\lvert m\rvert}$, with jump
$[r\partial_rG_m]_{b^-}^{b^+}=-e^{ikz/\beta}/(2\pi)$. Thus

$$
G_m=\frac{e^{ikz/\beta}}{2\pi}I_{\lvert m\rvert}(\kappa\min(r,b))K_{\lvert m\rvert}(\kappa\max(r,b)).
$$

Form the Poynting product **after** subtracting both vacuum fields.
Positive-frequency Parseval gives
$dU/d\omega=\pi^{-1}\int\operatorname{Re}(\tilde{\mathbf E}_s\times\tilde{\mathbf H}_s^*)_z\,dA$.
Full azimuth contributes $2\pi\delta_{mm'}$. Reflection in the source
plane $y=0$ reverses the signs of $e_\phi,h_r,h_z$ between opposite
orders because the magnetic field is axial. Both orders therefore give
equal flux, even for complex outgoing fields. Using
$q^2 Z_0=4\pi\alpha\hbar$ and $dN/dE_\gamma=(dU/d\omega)/(\hbar E_\gamma)$
yields photons/eV for $E_\gamma$ in eV and $\hbar$ in J·s. For $m\ge0$,
dropping the scattered subscript,

$$
\boxed{\frac{dN_{\lvert m\rvert}}{dE_\gamma}
=\frac{8\pi\alpha}{E_\gamma}(2-\delta_{m0})
\int_{0.5}^{2} r\,dr\,\operatorname{Re}\!\left(e_{r,m} h_{\phi,m}^*-e_{\phi,m}h_{r,m}^*\right).}
$$

The area cancels the two inverse lengths in the fields. Local backward
flow retains its sign. At unit index the scattered source vanishes.
Centering leaves only order zero since $I_m(0)=0$ for $m>0$. For an
infinite film translating the charge translates both fields, leaving
the annulus fixed about the original axis. This provides a check
independent of the disk rim.

## Comparison with the discretization

The independent derivation preceded inspection of the implementation.
The radial solve works in $u=kr$ with $g=2\pi G_m$ at $z=0$. Its unit
radial source gives $[u\partial_u g]=-1$. The staggered axial difference
replaces $1/\beta$ by $B=2\sin(h/(2\beta))/h$ with spacing $h$ in scaled
coordinates. Since $k=2\pi$, the radial, tangential and axial electric
amplitudes become $-B\partial_u g$, $Bm g/u$ and $-i(B^2-1)g$.
The tangential amplitude multiplies a sine, the others cosines.
For $m>0$ these are half the paired real-basis amplitudes.

The cosine derivative contributes $-m e_z/u$ to the radial curl and
$+m e_r/u$ to the axial curl. The scattered-field solve applies the
volume-weighted transpose for the second curl, continuing the weights
through the complex absorber. The right-hand side uses the positive
dielectric contrast term. The magnetic field is $-i$ times the scaled
curl. The flux routine averages magnetic fields onto each plane, then
integrates the radial product at cell midpoints and the tangential
product by trapezoids. The measure $r\,dr=u\,du/k^2$ reduces the
prefactor at 2 eV to $\alpha/\pi$ per signed order. Only nonzero orders
are doubled.

At offset $0.5$ and $z=0$, a direct 2048-angle Fourier projection of
the displaced vacuum field checked all three electric components for
orders 1–3. At radius $0.75$ (the next outward half-cell for the radial
field) with outer boundary 6, the maximum relative errors at 64, 128 and
256 cells per wavelength were $2.38\times10^{-3}$, $5.94\times10^{-4}$
and $1.48\times10^{-4}$. At eight cells per wavelength a synthetic
constant trace $(e_r,e_\phi,h_r,h_\phi)=(1,2i,-2i,1)$ gave $0.85969910$
photons/eV per signed order, matching $4\pi\alpha\,5(2^2-0.5^2)/2$.
A unit-index disk of radius 1 at offset $0.5$ gave exact zeros for
orders 0 and 1 on both planes. Centering the source at index 1.46 gave
exact zeros for order 1. These tests check normalization and symmetry,
leaving spatial and modal convergence to be assessed for each finite disk.

### Translated aperture

Both controls translate the field while keeping the aperture fixed.
The scalar film profile includes azimuth, and the propagating joint profile
has the same convention after the $J_1$ transforms, with a factor
$\cos\theta$ only on radial electric amplitude. The factor $k^2$ from
the field product cancels in the scaled area element. As an independent
geometry check, integrate about the charge axis at scaled radius $u>0$
and displacement $a=2\pi b>0$. The fraction inside a circle of radius $R$ is

$$
f_R(u)=\pi^{-1}\arccos\!\left[\operatorname{clip}\!\left(\frac{u^2+a^2-R^2}{2au},-1,1\right)\right].
$$

Weight the centered profile by $u[f_{4\pi}(u)-f_\pi(u)]\,du$.
At $b=0.25$, maximum relative differences across both planes were
$2.06\times10^{-5}$ for the film at 16 cells per wavelength and
$1.18\times10^{-5}$ for the joint wave at 1024 polar nodes. The check
used 65536 radial midpoints for the interpolated film and 2048 for the
direct Hankel integral on $[0,5\pi]$. It tests aperture weighting,
independently of the physical difference between the full and
propagating fields.

**Verdict — rederived.** Units, limits, signs and normalization pass.
The annular flux assumes complete angular coverage. Partial azimuth
coverage would retain cross terms between orders.
