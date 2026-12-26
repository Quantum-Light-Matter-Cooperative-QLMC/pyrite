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

## Fixed-geometry threshold comparison

Run `python -m checks.cherenkov_joint_692 --disk-threshold` on a remote CPU.
Use the 2 eV vacuum wavelength $L$ as the fixed length, with radius $2L$,
thickness $L$, annulus $0.5L$ to $2L$ and downstream distances $L$ and
$2L$. Hold the real index at 1.46 over 1.5–2.5 eV. Prescribe straight
centered trajectories with $n\beta$ equal to 0.98, 1 and 1.02. This
brackets the bulk Frank–Tamm threshold. Interface radiation can contribute
signed scattered flux even for the below-threshold crossing.

Compare the propagating field with both the finite disk and the extended-film
Maxwell control on each plane. The disk-to-control ratio measures sensitivity
to the rim. The prediction-to-disk ratio measures the combined discrepancy.
Report those ratios only for resolved positive reference yields. Compare
64 and 128 cells per wavelength and one versus two wavelengths of absorber.
Compare nested five-, nine- and 17-point energy integrals at each setting.
These prescribed trajectories probe speed dependence for one geometry.
Sampling uncertainty, detector calibration and feedback require separate evidence.

### Broadband and spectral errors

At revision `1b146261ec9a` the largest absolute **band** discrepancy
was 1.11%. At the farther plane the largest **spectral** discrepancy
exceeded 5% for each speed. A flat band integral can hide errors that
matter for a detector with a narrow response.

Here $P$ uses 2048 polar nodes. The disk $D$ and extended film $F$ use
128 cells per vacuum wavelength and one wavelength of absorber. All
three use 17 equally spaced energies. The disk column gives photons
per crossing integrated over the band. Percentage columns give
$100(X/Y-1)$ for the indicated pair. The peak column reports the signed
$P/D$ error of greatest magnitude among the sampled energies.

| $n\beta$ | Distance / $L$ | Disk photons | $P/F$ (%) | $D/F$ (%) | $P/D$ (%) | Peak (%) | Energy (eV) |
|---|---|---|---|---|---|---|---|
| 0.98 | 1 | 0.000209680 | −0.237 | −0.472 | +0.236 | +3.845 | 2.125 |
| 0.98 | 2 | 0.000126517 | −0.568 | +0.307 | −0.872 | −5.544 | 2.125 |
| 1.00 | 1 | 0.000275552 | +0.175 | −0.487 | +0.666 | +4.165 | 2.125 |
| 1.00 | 2 | 0.000162834 | −0.611 | +0.390 | −0.997 | −5.210 | 2.0625 |
| 1.02 | 1 | 0.000353963 | +0.537 | −0.484 | +1.026 | +4.438 | 2.125 |
| 1.02 | 2 | 0.000205574 | −0.653 | +0.460 | −1.107 | −5.019 | 2.0625 |

All sampled yields were positive. Relative to the 17-point band totals,
five and nine points differed by at most 0.697% and 0.102%, respectively.
Using 1024 polar nodes changed the prediction by less than 0.002%.
Doubling absorber width at 64 cells per wavelength changed band totals
by less than 0.001%. The 64-cell Maxwell totals exceeded the 128-cell
values by 0.85–1.08%, comparable to the observed band discrepancies.
These changes measure numerical sensitivity. They give no absolute
error bound or clearance rule for production.

### Resolving the far-plane peak

At the same revision, doubling the number of energy intervals from 16
to 32 at 128 cells per wavelength changed the six band errors by less
than 0.010 percentage points. The largest absolute band error was 1.12%.
Refining the spatial mesh to 192 cells on the original 17 energies
instead gave a maximum of 1.20%.

The 33-point grid placed the most negative far-plane error at 2.09375 eV
for all three speeds. The 17-point grid skips this energy. To isolate
the spatial error there, repeat the radius-$2L$ calculation with
`_study_flux(2, 256, energy_eV=2.09375, beta=ratio / 1.46)` from
`tests/montecarlo/spectrum/test_cherenkov_disk.py`, where `ratio` is
$n\beta$. The inner radius spans 67 cells at 128 cells per wavelength,
100.5 at 192 and 134 at 256. Only the first and last meshes preserve
the aperture exactly at this energy.

The table gives signed spectral errors $100(P/D-1)$ in percent at
2.09375 eV. The 2048-node predictions matched exactly across runs.

| $n\beta$ | $L$, 128 | $L$, 256 | $2L$, 128 | $2L$, 256 |
|---|---|---|---|---|
| 0.98 | +2.859 | +3.153 | −5.982 | −5.738 |
| 1.00 | +3.402 | +3.677 | −5.538 | −5.310 |
| 1.02 | +3.855 | +4.113 | −5.207 | −4.993 |

At $2L$, the prediction underestimates the disk signal by more than
5% below and at threshold on both meshes. Above threshold, the error
moved by 0.214 percentage points while the finer result cleared 5%
by only 0.007 percentage points. This single energy cannot establish
a 5% spectral tolerance.

### Varying the radius at fixed acceptance

At 2.09375 eV, keep the annulus, depth, speeds and planes fixed and
move only the disk rim. Use the same revision and absorber as above.
For each radius ratio `r` in the table, evaluate
`_study_flux(r, 128, energy_eV=2.09375, beta=ratio / 1.46)`.
Use `None` for the extended film. Every rim lies on a cell boundary.
The reference length $L$ remains the vacuum wavelength at 2 eV.

Each entry is the signed prediction error $100(P/D-1)$ in percent,
with $F$ replacing $D$ for the film. Each pair of columns gives
the near and far planes for one value of $n\beta$.

| Radius / $L$ | 0.98, $L$ | 0.98, $2L$ | 1.00, $L$ | 1.00, $2L$ | 1.02, $L$ | 1.02, $2L$ |
|---|---|---|---|---|---|---|
| film | −0.145 | −0.377 | +0.531 | −0.514 | +1.137 | −0.644 |
| 2 | +2.859 | −5.982 | +3.402 | −5.538 | +3.855 | −5.207 |
| 2.5 | +1.312 | −0.648 | +1.903 | −0.598 | +2.438 | −0.588 |
| 3 | +0.993 | −1.934 | +1.537 | −1.762 | +2.031 | −1.621 |
| 3.5 | +0.559 | −1.661 | +1.116 | −1.617 | +1.620 | −1.588 |
| 4 | −0.454 | −0.046 | +0.171 | −0.169 | +0.729 | −0.281 |
| 5 | −0.489 | +0.059 | +0.200 | −0.110 | +0.812 | −0.260 |
| 6 | +0.183 | −0.765 | +0.848 | −0.868 | +1.450 | −0.973 |

At radius $2L$, the far-plane disk flux exceeds the extended-film flux
by 4.81–5.96%. At $2.5L$ the two agree within 0.28%, but at $3L$
the disk excess grows again to 0.99–1.59%. The far-plane prediction
therefore gets worse from $2.5L$ to $3L$ for all three speeds, even
as the near-plane prediction improves.

Repeating those two radii at 256 cells per wavelength for $n\beta=0.98$
preserves the reversal. The far-plane error changes from −0.400% to
−1.694%, while the near-plane error falls from +1.604% to +1.290%.
At $2L$ radius on this finer mesh, the propagating prediction differs
from the extended film by −0.116% on the far plane and from the disk
by −5.738%. The disk edge accounts for most of the discrepancy there.

Every sampled radius from $2.5L$ to $6L$ met the 5% target at this
energy. The reversal prevents using the first passing radius as a
clearance rule for intermediate radii or for a detector band.

### Radius dependence across the band

Run `python -m checks.cherenkov_joint_692 --disk-radius-band` on a
remote CPU to repeat the comparison at radii $2.5L$, $3L$ and $4L$.
The study uses 33 equally spaced energies from 1.5 to 2.5 eV and
128 cells per wavelength. At 64 cells the inner edge of the annulus
would fall between mesh boundaries at every other energy.

The table compares the 2048-node prediction with the disk at revision
`1b146261ec9a`. The band columns give $100(P/D-1)$ in percent after
trapezoidal integration of each spectrum. The peak columns give the
signed spectral error of greatest magnitude on each plane, also in
percent. The last column gives the energy of the far-plane peak.

| Radius / $L$ | $n\beta$ | Band at $L$ | Band at $2L$ | Peak at $L$ | Peak at $2L$ | Energy (eV) |
|---|---|---|---|---|---|---|
| 2.5 | 0.98 | −0.498 | −0.955 | −3.900 | −5.531 | 1.5 |
| 2.5 | 1.00 | −0.028 | −0.920 | −2.485 | −5.269 | 1.5 |
| 2.5 | 1.02 | +0.380 | −0.906 | +2.740 | −5.013 | 1.5 |
| 3 | 0.98 | −0.396 | −0.879 | −3.192 | −4.690 | 2.03125 |
| 3 | 1.00 | +0.042 | −0.892 | −1.903 | −4.448 | 2.03125 |
| 3 | 1.02 | +0.422 | −0.915 | +2.031 | −4.271 | 2.03125 |
| 4 | 0.98 | −0.260 | −0.724 | −2.214 | −3.222 | 1.8125 |
| 4 | 1.00 | +0.158 | −0.748 | +1.639 | −2.911 | 2.03125 |
| 4 | 1.02 | +0.523 | −0.778 | +1.920 | −2.999 | 2.03125 |

All 18 band errors stayed below 0.96% in magnitude. Moving from 17
to 33 energies changed them by less than 0.015 percentage points.
The spectral comparison was more sensitive. Below threshold at radius
$3L$, the far-plane peak changed from −4.050% at 2 eV to −4.690% at
2.03125 eV. At radius $2.5L$ the far-plane error exceeded 5% at the
low-energy endpoint for all three speeds on this mesh.

#### Mesh sensitivity at the far-plane peaks

Repeat the individual samples with `_study_flux` at 256 cells per
wavelength, keeping the physical dimensions and the 2048-node prediction
fixed. The five shared combinations of energy and speed gave identical propagating
predictions on both runs.

| Radius / $L$ | $n\beta$ | Energy (eV) | Error at 128 (%) | Error at 256 (%) |
|---|---|---|---|---|
| 2.5 | 0.98 | 1.5 | −5.531 | −5.316 |
| 2.5 | 1.00 | 1.5 | −5.269 | −5.068 |
| 2.5 | 1.02 | 1.5 | −5.013 | −4.823 |
| 3 | 0.98 | 2.03125 | −4.690 | −4.443 |
| 4 | 0.98 | 1.8125 | −3.222 | −2.989 |

At radius $2.5L$, the above-threshold error crosses the 5% study
boundary as the mesh changes. Below threshold it exceeds 5% on both
meshes. At radius $3L$ the two additional samples at 2.015625 and
2.046875 eV gave −4.366% and −4.102% on the finer mesh. The middle
sample remains the largest of the three in magnitude. These checks
cover selected energies for centered normal crossings. They do not
bound the error between samples or for a population of trajectories.

#### Full-band refinement at radius $3L$

Run `pixi run --locked python -m checks.cherenkov_joint_692 --disk-radius-fine 0.98`
on a remote CPU. Repeat with 1.00 and 1.02. Jobs 25511 and 25515
used revision `1b146261ec9a` for the underlying solves. Compare the
2048-node propagating prediction with the disk at 256 cells per
wavelength. Integrate each spectrum separately before taking the ratio.
The peak column gives the signed error of largest magnitude among
the 65 sampled energies.

| $n\beta$ | Plane | Band error, 17 (%) | 33 (%) | 65 (%) | Peak (%) | Energy (eV) |
|---|---|---|---|---|---|---|
| 0.98 | $L$ | −0.116 | −0.129 | −0.132 | −2.910 | 1.96875 |
| 0.98 | $2L$ | −0.633 | −0.637 | −0.638 | −4.443 | 2.03125 |
| 1.00 | $L$ | +0.301 | +0.292 | +0.289 | +2.093 | 2.34375 |
| 1.00 | $2L$ | −0.661 | −0.667 | −0.669 | −4.217 | 2.03125 |
| 1.02 | $L$ | +0.662 | +0.656 | +0.655 | +2.290 | 2.09375 |
| 1.02 | $2L$ | −0.697 | −0.705 | −0.706 | −4.083 | 2.015625 |

The 17-point grid missed all six peaks. Refining from 33 to 65
energies changed every band error by less than 0.004 percentage
points. Only the above-threshold far-plane peak moved, from −4.056%
at 2.03125 eV to −4.083% at 2.015625 eV.

At the 33 shared energies the largest absolute changes in disk flux
from 128 to 256 cells, relative to the finer mesh, were 0.294%,
0.272% and 0.254% in order of increasing speed across both planes.
These differences measure sensitivity to sampling and mesh spacing
for three centered normal crossings. They give no bound for displaced
tracks or for the continuous spectrum.
