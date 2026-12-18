# Scattered flux from a finite dielectric disk

Validation: cherenkov-finite-disk

## Observable and filters

For a prescribed electron moving along the symmetry axis at $v=\beta c$,
compute the signed axial energy crossing a downstream annulus in photon
units per eV. Subtract the vacuum charge field **before** forming the
Poynting product. This removes both its self term and its interference with
the scattered field. The result can include evanescent interference and
need not be a nonnegative detector count.

The test routine `_disk_flux` takes the scalar refractive index, speed
fraction, photon energy in eV, disk radius and thickness, plane distances
and annular limits in vacuum wavelengths, and mesh resolution and padding.
For a nonmagnetic cylinder in vacuum, unit index must give zero and charge
reversal must preserve the answer. A forward vacuum plane wave must give
positive flux. Fourier electric and magnetic fields times one another and
area have units of J s, so division by $\hbar$ in J s and photon energy in
eV gives the required inverse eV.

## Independent derivation

Use Maxwell's curls (Jackson, *Classical Electrodynamics*, 3rd ed., §6.3)
and the [vacuum charge transform](optical-finite-boundary-field.md).
Measure $r,z$ in wavelengths $\lambda$, set $k=2\pi$, and take inverse
time dependence $e^{-i\omega t}$. Divide the temporal transforms of the
electric and magnetic fields by $qZ_0/\lambda$ and $q/\lambda$ respectively,
where $q=-e$ and $Z_0$ is the vacuum impedance. The dimensionless incident
electric field for $\gamma=(1-\beta^2)^{-1/2}$ and $a=k/(\beta\gamma)$ is

$$
\mathbf f=\frac{a}{2\pi\beta}e^{ikz/\beta}
\left[K_1(ar)\hat{\mathbf r}-\frac{i}{\gamma}K_0(ar)\hat{\mathbf z}\right].
$$

With relative permittivity $\epsilon=n^2$ in the disk and unity outside,
the same free current occurs in both problems and cancels on subtraction.
For dimensionless scattered fields $\mathbf u,\mathbf h$ this leaves

$$
\nabla\times\mathbf u=ik\mathbf h,\qquad
\nabla\times\mathbf h=-ik[\epsilon\mathbf u+(\epsilon-1)\mathbf f].
$$

Axial symmetry and the electric source leave only $u_r,u_z,h_\phi=h$.
Writing $D_r h=r^{-1}\partial_r(rh)$ and $b=1/\epsilon$, Ampère's law gives

$$
u_r=-\frac{ib}{k}\partial_z h+(b-1)f_r,\qquad
u_z=\frac{ib}{k}D_r h+(b-1)f_z.
$$

Substitution in $\partial_z u_r-\partial_r u_z=ikh$ gives

$$
\partial_z(b\partial_z h)+\partial_r(b D_r h)+k^2h
=-ik\left[\partial_z((b-1)f_r)-\partial_r((b-1)f_z)\right].
$$

The derivatives include the jumps at both faces and the rim. Tangential
fields are continuous away from the track. Require outgoing waves at
infinity and no residual line current on axis, $\lim_{r\to0}rh=0$.
In downstream vacuum $h\propto e^{ikz}$ gives $u_r=h$ as required.

Positive-frequency Parseval contributes $1/\pi$ for the two-sided
transform. The area element is $2\pi\lambda^2 r\,dr$ and
$q^2Z_0/\hbar=4\pi\alpha$. For photon energy $E$ in eV the signed yield is

$$
\frac{dN}{dE}=\frac{8\pi\alpha}{E}
\int_{r_i}^{r_o}\operatorname{Re}(u_r h^*)\,r\,dr .
$$

The source vanishes at unit index and the charge appears only quadratically.
At fixed dimensionless geometry, index and speed the result scales as $1/E$.

## Why local loss does not bound total heating

Return to SI distances $\rho$ and physical Fourier fields. On any interior
track interval away from the faces, the free line charge is
$q e^{i\omega z/v}/v$. Gauss's law on a shrinking cylinder gives the leading
**total** radial field

$$
\widetilde E_\rho\sim
\frac{q e^{i\omega z/v}}{2\pi\epsilon_0\epsilon v\rho}.
$$

The axial field has at most a logarithmic singularity there, so the cap flux
vanishes in this limit. The positive-frequency dissipated energy density
per angular frequency is
$\omega\epsilon_0\operatorname{Im}\epsilon\,|\widetilde{\mathbf E}|^2/\pi$
from the polarization current. For homogeneous finite local permittivity
with positive imaginary part the radial contribution per track length from
$a_0<\rho<R$ therefore grows as

$$
\frac{\omega q^2}{2\pi^2\epsilon_0 v^2}
\frac{\operatorname{Im}\epsilon}{|\epsilon|^2}\ln(R/a_0)
\quad (a_0\to0).
$$

Thus even a fixed positive frequency has no finite absolute heating bound
in this point-source model. Lossless material has zero local heating.
A finite loss estimate needs a physical small-distance prescription such
as a resolved transverse charge profile, a specified exclusion radius with
separate accounting inside it, or a nonlocal response whose high-wavevector
loss is integrable. Mesh spacing alone supplies no physical cutoff.
The downstream scattered flux does not close the total energy budget.

## Comparison with the discrete solve

I read the implementation in `tests/montecarlo/spectrum/test_cherenkov_disk.py`
after recording the derivation. It uses $x=2\pi r$, $s=2\pi z$ so that
the field units above are unchanged and the dimensionless wavenumber is
one. Write $C$ for curl in these coordinates. The equivalent magnetic
equation is

$$
(C b C-1)\mathbf h=C[(1-b)(C\mathbf h_0-\mathbf J)],
\qquad C\mathbf h_0-\mathbf J=-i\mathbf f ,
$$

where subscript zero denotes vacuum. Its azimuthal component is the
negative of the scalar equation above after coordinate conversion.

- `_radial` differences $xh$ at adjacent cell centers and divides by
  face radius times center spacing. At the axis circulation over a disk
  of radius $\Delta/2$ gives $4h_{\rm first}/\Delta$ for pitch $\Delta$.
  The Fourier line current integrates to $2\pi$ in these units, so the
  same disk has current density $8/\Delta^2$.
- `_vacuum` uses the staggered axial difference on $e^{is/\beta}$,
  with symbol $iB=2i\sin(\Delta/(2\beta))/\Delta$. The vacuum radial
  equation is $(-\partial_x D_x+B^2-1)h_0=-\partial_x J_s$. Its first
  right-hand entry is positive, $8/\Delta^3$. The returned components
  are $-iB h_0$ and $D_x h_0-J_s$ before restoring the phases at their
  staggered locations. The source curl uses the axial difference of the
  radial component minus the radial difference of the axial component.
- `_operator` has the two negative flux differences and diagonal
  mass term $-1$. Each tangential electric component uses the reciprocal
  of the adjacent cells' mean permittivity, consistent with averaging
  displacement for a continuous tangential field on a locally flat
  interface. Equal weights at the cylindrical wall approximate the
  curved dual cell. The complex coordinate stretch damps outgoing waves
  before zero ghost values truncate the mesh. Both interface and
  truncation errors require convergence checks.
- `_disk_flux` differences the scattered magnetic field across a
  downstream vacuum plane to recover $-i\partial_s h$, centers the
  magnetic field there, and takes the signed real product with its
  conjugate. The area conversion $r\,dr=x\,dx/(2\pi)^2$ changes the
  prefactor to $2\alpha/(\pi E)$, exactly the radial midpoint sum used.

### Numerical filters

For $\beta=0.6$, set $p=\sqrt{\beta^{-2}-1}=4/3$. The analytic radial
and axial source components from the vacuum transform are
$-ipK_1(px)/\beta$ and $-p^2K_0(px)$. On an unstretched six-wavelength
radial grid, I compared the axial value at $x=\pi/2$ and radial value
at $x=\pi/2+\Delta/2$ with those expressions. Refining from 32 to 64
to 128 cells per wavelength gave absolute relative errors of
$5.73\times10^{-4},1.34\times10^{-4},3.29\times10^{-5}$ axially and
$6.48\times10^{-3},1.47\times10^{-3},3.50\times10^{-4}$ radially.
This tests convergence away from the singularity.

With $\beta=0.8$, radius one, thickness and distance one half, annulus
from one quarter to one wavelength and 12 cells per wavelength, unit
index gave zero at 2 eV. Index 1.5 gave $5.642\times10^{-4}$ and
$2.821\times10^{-4}$ photons/eV at 2 and 4 eV respectively, holding
all lengths fixed in wavelengths. This checks scaling only.

**Verdict — rederived.** Units, signs, normalization and limiting cases
pass. No external reference table or accelerator comparison enters this
derivation. It establishes the scattered-field observable for centered
normal incidence. Absolute mesh accuracy, off-axis crossings and other
sidewall geometries require separate evidence.
