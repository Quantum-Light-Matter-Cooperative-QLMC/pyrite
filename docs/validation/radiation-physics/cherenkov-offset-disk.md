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

## Fixed physical aperture over a band

The paired study holds the geometry and the mesh fixed in units of
$L$, the 2 eV vacuum wavelength. The independently derived extension
uses $s=kL=2\pi E_\gamma/(2\,\mathrm{eV})$. For $C$ cells per $L$, the
spacing in scaled coordinates is $s/C$. The offset, both planes, the
absorber and the aperture all scale by the same factor. In coordinates
$x=kr_{\rm physical}$ and $u=kz_{\rm physical}$, write
$S_{z,m}=\operatorname{Re}(e_{r,m}h_{\phi,m}^*-e_{\phi,m}h_{r,m}^*)$.
The annular spectral yield for the plane $jL$ beyond the exit is

$$
\frac{dN_{\lvert m\rvert,j}}{dE_\gamma}
=\frac{2\alpha(2-\delta_{m0})}{\pi E_\gamma}
\int_{s/2}^{2s}x S_{z,m}(x,u_{\rm exit}+js)\,dx,
\qquad j=1,2 .
$$

The factor $1/E_\gamma$ converts energy density to photon density.
The area cancels the field product's two powers of $k$. For the
translated propagating wave, set $b=0.25$ and evaluate the radial
profile at $\rho^2=x^2+(bs)^2-2xbs\cos\phi$. The Hankel argument is
$\rho\sin\theta$ and the propagation phase is $js\cos\theta$.
The radial electric field carries one extra factor of $\cos\theta$
relative to the azimuthal magnetic field. Average the product about
the disk axis, retaining the measure $x\,dx$.

At 2 eV this recovers the single-energy calculation. At 1.5 and 2.5 eV
the centered limit compares the vector solve against the
[scalar reference](cherenkov-finite-disk.md) and the translated wave
against direct annular integration. The centered checks use a $2L$
absorber for the two Maxwell solves. Their vacuum buffer widths differ.
At 1.5 eV a thinner $L$ absorber gave a 0.208% discrepancy at the more
distant plane on the coarse test mesh, exceeding the 0.1% comparison
tolerance. Check absorber sensitivity separately for the displaced case.
The [paired energy calculation](cherenkov-disk-energy.md#paired-aperture-and-energy-study)
uses the same scattered fields.

The independent displaced check used the reciprocal outgoing p amplitude
and Gauss–Legendre integration in $\cos\theta$. For each circle of radius
$R$ in units of $L$, integrate about the charge using the fraction above.
Split at $R-b$ and substitute $r=R+b\sin(\pi t/2)$ on the partial arc
with $-1\le t\le1$. Subtract the inner circle from the outer one.
Doubling the polar and radial orders from 128 and 64 to 256 and 128
gave the same values to the digits shown.

| Photon energy (eV) | At one reference wavelength (photons/eV) | At two (photons/eV) |
| ---: | ---: | ---: |
| 1.5 | 0.0010883589748501 | 0.0005943928047513 |
| 2.5 | 0.0017360421364811 | 0.0009370430714972 |

The maximum relative discrepancy of the translated propagating calculation
fell from 0.0022% to 0.00055% on increasing the polar grid from 512 to
1024 nodes. This checks propagation and translation within the infinite
film model. Finite rim effects require the separate Maxwell comparison.

## Displaced finite disk over the band

Job 25285 at revision `8d095372838d` compared a straight normal crossing
at $\beta=0.8$ in a lossless disk of index 1.46, thickness $L$ and radius
$2L$. The offset was $0.25L$. Both planes collected the full annulus
from $0.5L$ to $2L$. Sum orders zero through six before integrating by
the trapezoid rule on nine equally spaced energies from 1.5 to 2.5 eV.
The 2048-node propagating film gave 0.00143370 and 0.00076929 photons
per crossing. Errors below are 100 times (film/disk minus one).

| Cells per $L$ | Disk photons at $L$ | Disk photons at $2L$ | Error at $L$ | Error at $2L$ |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.00144990 | 0.00080211 | −1.12% | −4.09% |
| 64 | 0.00141260 | 0.00078336 | +1.49% | −1.80% |
| 96 | 0.00140580 | 0.00077994 | +1.98% | −1.37% |

Both 96-cell band integrals meet the 5% study target. The regression
`test_displaced_joint_against_finite_disk_band` compares a 512-node film
against those disk integrals. From 64 to 96 cells the disk yields changed
by less than 0.49% relative to the finer mesh. At 64 cells the nine-node
integrals differed from 17 nodes by less than 0.04%. Doubling absorber
width at 32 cells changed both nine-node integrals by less than 0.0001%.
These deterministic sensitivities do not bound the continuum error.

At 2 eV the 96-cell modal fluxes reproduce job 25266 exactly. The near
plane error rises from +4.959% to +5.020% at 104 cells in that study.
At the farther plane the largest absolute error on the nine 96-cell
samples was 3.24% at 2.125 eV. A band integral can hide spectral errors.
Neither plane is qualified for arbitrary tracks or detector responses.

## Synthetic detector comparison

Replay the original job 25285 log with
`pixi run --locked python -m checks.cherenkov_readout_692 slurm-25285.out`.
The optional second argument is the complete job 25302 log from the
same revision. It supplies eight interleaved samples at 96 cells per
$L$ and nine at 112. Append the complete job 25326 log as the third argument
to add the eight intervening energies at 112 cells per $L$. Compare the
nine and 17 energy nodes at fixed resolution, then compare 96 and 112
cells on the same 17 nodes. Both supplements lack geometry headers.
Check the job identities against the scripts that used the same
`_paired_disk_modes` defaults.

Treat one crossing as one isolated pulse. The planes are alternative
observations. Apply the [pulse-energy detector](../detectors/optical-instrument-observable.md)
to the annular spectra at each plane with two synthetic absorptances.
The ramp rises linearly from 0.2 at 1.5 eV to 0.8 at 2.5 eV. The triangle
peaks at unity at 2 eV and falls linearly to zero at 1.875 and 2.125 eV,
remaining zero beyond. Both use a gain of $10^{12}$ V/J without clipping.
Absorptance weights incident energy. Neither the detector reading nor the
work check adds energy to the closed surface.

Job 25285 gave the following absorbed energies in J per pulse at 96 cells
per $L$ on nine energy nodes. Errors use the 2048-node propagating film
and the same film/disk convention as the photon comparison.

| Response | Distance | Disk (J) | Film (J) | Error |
| --- | ---: | ---: | ---: | ---: |
| Ramp | $L$ | 2.52760e-22 | 2.57548e-22 | +1.89% |
| Ramp | $2L$ | 1.40599e-22 | 1.38484e-22 | −1.50% |
| Triangle | $L$ | 5.45772e-23 | 5.72838e-23 | +4.96% |
| Triangle | $2L$ | 3.08494e-23 | 3.01661e-23 | −2.21% |

Only the central sample has nonzero triangular response on this grid.
At 64 cells per $L$, changing from nine to 17 nodes moved the near-plane
triangle error from +4.45% to +4.20%. On the same two grids the ramp
error moved from +1.35% to +1.39%. Even when the grid contains every
calibration knot, refine the weighted integral separately. The synthetic
responses establish no measured sensitivity or hardware calibration.


### Energy and mesh refinement at the quarter-wavelength offset

Jobs 25302 and 25326 completed the comparison on the same 17 energies.
For 112 cells per $L$, the disk collected 0.00140491 and 0.000779267
photons per crossing at $L$ and $2L$. The film exceeded the first by
2.134% and fell short of the second by 1.284%. The 96-cell disk yields
exceeded the 112-cell values by 0.102% and 0.093%. The closed surface
gave 0.00502618 eV per crossing at 112 cells.

| Distance | Ramp error | Triangle error | Largest absolute spectral error | Energy (eV) |
| --- | ---: | ---: | ---: | ---: |
| $L$ | +2.051% | +4.822% | 5.083% | 1.9375 |
| $2L$ | −1.389% | −2.180% | 3.141% | 2.125 |

At $L$ the nine-node triangle error was +5.069%. Refinement brought the
integrated reading below 5%, while two individual energies still exceed
5%. At $2L$ the sampled spectrum meets the study target for this
crossing. These deterministic checks supply no population uncertainty.

### Crossing at the inner annulus radius

Run `python -m checks.cherenkov_joint_692 --half-offset-disk` remotely
at revision `0301018a1bdf`. Replay the resulting log with
`python -m checks.cherenkov_readout_692 --half-offset-disk LOG`.
Keep the disk and aperture fixed and change only the physical offset
to $0.5L$. The greatest charge-centered radius is then $2.5L$, exactly
the final profile knot. Check coverage at this tangency before
interpolating. Rounding the cosine-rule distance can put a sample just
outside the knot even when the profile covers the entire annulus.

Compare orders through eight and ten, both absorber widths at 32 cells,
and 64 and 96 cells on the same 17 energies. Check both planes separately.
The replay reports the signed discrepancy at the energy of greatest
absolute relative error on each grid. This study tests one additional
normal crossing and cannot establish a continuous range of offsets.

To isolate the effect of the rim, run
`python -m checks.cherenkov_joint_692 --wide-offset-disk` remotely at
`828602ef7e97` and replay with
`python -m checks.cherenkov_readout_692 --wide-offset-disk LOG`.
The disk radius increases from $2L$ to $3L$ and the energy wall
remains $0.5L$ outside the rim. Keep the aperture centered on the disk,
the crossing at $0.5L$ and $\beta=0.8$. Compare the film controls before
comparing the two disks. This speed differs from the three centered
near-threshold cases in [the finite-disk study](cherenkov-finite-disk.md).

Jobs 25385 and 25527 gave identical propagating controls at 1024 and
2048 nodes between runs. At 96 cells per $L$ and 17 energies, the
signed errors below compare the 2048-node prediction with each disk.
The closed surface gave 0.00503270 and 0.00503215 eV per crossing,
respectively.

| Radius | Plane | Band error (%) | Largest signed error by magnitude (%) | Energy (eV) |
|---|---|---|---|---|
| $2L$ | $L$ | +1.684 | +4.156 | 1.9375 |
| $3L$ | $L$ | +1.211 | +3.058 | 1.9375 |
| $2L$ | $2L$ | −1.124 | −2.189 | 2.125 |
| $3L$ | $2L$ | −1.054 | −2.519 | 2.000 |

Increasing the radius reduced both absolute band errors but increased
the largest far-plane spectral discrepancy. For the larger disk,
64-cell band yields exceeded the 96-cell values by 0.474% and 0.430%.
At 96 cells, going from nine to 17 energies changed the near-plane
peak from +2.573% at 2 eV to +3.058% at 1.9375 eV. This comparison
does not establish a minimum rim clearance.

### Displaced crossings across the bulk threshold

Run `pixi run --locked python -m checks.cherenkov_joint_692 --offset-threshold 0.98`
remotely at revision `832371bc3b13`. Repeat with 1.00 and 1.02. Replay
each log with the same speed argument, for example
`pixi run --locked python -m checks.cherenkov_readout_692 --offset-threshold 0.98 LOG`.

Hold the radius at $3L$, the offset at $0.5L$ and the index at 1.46.
Each argument specifies $n\beta$. Use the same $\beta$ in the vacuum
source phase, its discrete axial derivative and the propagating film.
At zero offset the modal flux must recover the scalar disk reference
and the translated film must recover the centered prediction. Compare
the signed spectra, nested band integrals and closed-surface work at
each speed before drawing conclusions about the displaced geometry.

Job 25552 (tasks 0–2 in increasing speed order) used a lossless disk
and the 1.5–2.5 eV band. At 96 cells per $L$, 17 energies and orders
through ten, the table gives $100(P/D-1)$ for the 2048-node propagating
film prediction $P$ and disk flux $D$. Each pair lists planes $L$ and
$2L$ downstream. The peak retains the sign of the largest absolute
spectral error on that grid. The last columns use absorbed energy from
the synthetic responses defined above.

| $n\beta$ | Band photons (%) | Peak (%) | Ramp (%) | Triangle (%) |
|---|---|---|---|---|
| 0.98 | −0.719 / −1.026 | −1.635 / −2.455 | −0.708 / −1.115 | −1.501 / −2.207 |
| 1.00 | −0.379 / −1.001 | −0.897 / −2.413 | −0.382 / −1.055 | −0.794 / −2.170 |
| 1.02 | −0.082 / −0.992 | −0.464 / −2.402 | −0.095 / −1.018 | −0.173 / −2.161 |

All peaks occurred at 2 eV except the near plane at $n\beta=1.02$
(2.5 eV). Moving from nine to 17 energies changed the band errors by
at most 0.084 percentage points. The 64-cell band yields exceeded the
96-cell yields by 0.652–0.822%. Individual spectral shifts reached
1.227%. On the fine mesh, truncating at order eight changed sampled
fluxes by less than 0.000015%. Doubling the absorber width at 32 cells
changed sampled fluxes by less than 0.0085%.

These six band comparisons fall within 5% for the specified crossing.
They give no sampling uncertainty for transported histories or guarantee
between sampled offsets and energies. See the separate
[closed energy comparison](cherenkov-disk-energy.md#energy-across-the-bulk-threshold).

### Mesh refinement at the displaced threshold

Job 25562 repeated task 1 of job 25552 at 112 cells per $L$. To replay
both meshes with the same propagating control, run
`pixi run --locked python -m checks.cherenkov_readout_692 --offset-threshold 1 --film-energy BASE FINE`
with the complete logs in that order. Both used revision `832371bc3b13`,
$n\beta=1$, 17 energies and orders zero through ten.

| Distance | Disk photons per crossing | Band error (%) | Peak at 2 eV (%) | Ramp (%) | Triangle (%) |
|---|---|---|---|---|---|
| $L$ | 0.000256151 | −0.218 | −0.733 | −0.201 | −0.630 |
| $2L$ | 0.000151773 | −0.855 | −2.264 | −0.891 | −2.021 |

The 96-cell band yields exceeded the 112-cell values by 0.161% and
0.148%, respectively. The largest change at a sampled energy was 0.239%.
On the finer mesh, taking every other energy gave band errors of −0.211%
and −0.927%. These changes measure sensitivity for one normal crossing.
The two synthetic response curves do not qualify a detector calibration.
