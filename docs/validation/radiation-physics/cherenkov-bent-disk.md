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
In the transverse basis $\hat{\mathbf u},\hat{\mathbf v}=\hat{\mathbf z}\times\hat{\mathbf u}$, set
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

## Implementation comparison

The angular integral of $\sin\phi\,e^{im\phi+iy\cos\phi}$ divided by
$2\pi$ is $i^m m J_m(y)/y$. With this sign, the upper off-diagonal
of the transverse permittivity is $i(\epsilon_{m+1}-\epsilon_{m-1})/2$
by the Bessel recurrences, matching `_basis`. Reflecting the azimuthal
component accounts for the reversal at negative order. The code uses
square roots of radial quadrature weights on both sides of the kernel.
For the axial component it projects $D_z=\epsilon E_z$ and solves for
$E_z$. Inverting this finite matrix differs from projecting the
pointwise reciprocal at finite cutoff. Both represent the same continuum
constitutive law.

In `_mode`, write the homogeneous equations as
$\mathbf E_t'=iA\mathbf g$ and $\mathbf g'=iB\mathbf E_t$.
For $ABV=Vq^2$ with diagonal $q$, the magnetic columns are
$W=BVq^{-1}$. The modal coordinates are
$(V^{-1}\mathbf E_t\pm W^{-1}\mathbf g)/2$. Projecting the electric
and magnetic drives and integrating the backward equation in reverse
gives $(G-H)/2$ and $(-G-H)/2$ in the code’s notation.
The face combinations $Y\mathbf E_t\pm\mathbf g$ eliminate the
unknown exterior wave at entry and exit respectively. Their matrices
are $YV\pm W$, as used by the two solves. Adding both traces of
`_vacuum` gives the particular electric field because
$(b-w)(b+w)=K^2-1$. Subtracting it leaves the outgoing amplitudes.

The factor $10^{-7}$ converts ångström to mm. The code's `D` is $k$
times 1 µm, so it also scales the radius, detector coordinates and
plane distances given in µm. The two polarization coefficients equal
$-\sqrt{\alpha/E}(f_u,w f_v)/\pi$. The common minus sign drops out
of flux. Using $u\,du=-w\,dw$ on the propagating branch recovers
both hemisphere integrals. The window synthesis retains the evanescent
branch with $w=it$ and $u\,du=t\,dt$.

### Independent vacuum bend check

For the 1.5 eV vacuum bend in
{source}`tests/montecarlo/spectrum/test_cherenkov_bent_disk.py::test_bent_vacuum_matches_direct_quadrature`,
integrate each constant-velocity current to its endpoint at the bend.
The common phase drops out. With $\hat{\mathbf n}$ the observation
direction and $\boldsymbol\beta$ the velocity divided by $c$, the
result per solid angle is

$$
\frac{d^2 U}{dE\,d\Omega}=
\frac{\alpha}{4\pi^2}
\left\|\Delta\frac{\hat{\mathbf n}\times\boldsymbol\beta}
{1-\hat{\mathbf n}\cdot\boldsymbol\beta}\right\|^2 .
$$

The change is from axial motion at speed $0.72c$ to the same speed
with transverse direction cosines $(-0.06,0.03)$. A 64-point Gauss
rule in the absolute polar cosine and 128 uniform azimuths gives
$6.126395895\times10^{-6}$ downstream and $1.377536392\times10^{-6}$
upstream in eV/eV. At order 24, cutoff 3 and $\lvert m\rvert\le3$,
the mode calculation differs by less than $10^{-9}$ relative in each
hemisphere.

The window regressions allow 0.5% against the vacuum bend quadrature
and 1% against the [staggered disk](cherenkov-disk-rectangle.md) for
an axial crossing. These allocate one tenth and one fifth of the 5%
study target to numerical differences. Neither bounds errors for bent
dielectric crossings. The source taper above $u=1.65$, quadratures
and mode truncation all require refinement checks.

**Verdict — rederived.** The signed window and radiated hemisphere
expressions agree for the prescribed crossing.

## Six transported crossings

Job 25644 used revision `c7307778b112`. Each array task ran
`python -m checks.cherenkov_rectangle_692 --bent PRIMARY` on a remote
CPU. Task 0 used the straight axial control. Tasks 1–6 used the
[Sommerfeld study](cherenkov-sommerfeld-plane.md) paths with seed 11,
230 keV initial energy and two linear clock cells per row. The 1 µm
silica disk had radius 2 µm. Each path started on axis. The largest
exit tilt was 3.9°. For this lossless disk use the real part of the
tabulated index. The film calculation retained its tabulated extinction,
below $10^{-140}$ across the sampled 1.5–3 eV band.

Replay with the pinned logs in one directory. The replay checks the
primary order, row counts, loss, minimum kinetic energy, geometry,
optical inputs, numerical controls and integrated spectra.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --compare slurm-25625.out --refinement slurm-25629.out \
  --native slurm-25622.out --direct slurm-25642.out \
  --disks slurm-25644_[0-6].out
```

The downstream window spans 0.25–2.25 µm in $x$ and ±2 µm in $y$.
Compare the propagating joint prediction (128 Fourier nodes, padding
factor 4) with the disk on 33 energies. Integrate each path before
estimating the standard error of the mean (SEM). Ratios use the means.
The first two columns of measurements below are in $10^{-6}$ photons
per primary. The last column isolates the difference from the outgoing
film with evanescent waves.

| Distance beyond exit | Disk mean ± SEM | Joint minus disk ± SEM | Joint vs disk | Disk vs film |
|---|---|---|---|---|
| 1 µm | 1010.15 ± 11.50 | −0.696 ± 0.184 | −0.069% | +0.280% |
| 2 µm | 759.92 ± 2.55 | −2.518 ± 0.019 | −0.331% | +0.340% |

The largest absolute band discrepancy on any one path was 0.337%
or less. The largest sampled spectral discrepancy was −1.992% for
primary 5 at 1.875 eV on the farther plane. The two synthetic detector
responses on the mean spectra differed by at most 0.320%. These samples
meet the 5% study target. Six paired histories cannot determine a
population tail or a clearance rule for off-axis incidence, rectangular
sidewalls or different apertures.

### Numerical sensitivity

The base solve used 40 nodes in $w$, 104 in $t$ up to 4, orders
$\lvert m\rvert\le4$, a 24 by 48 window rule and 20 nodes per clock cell.
On 17 shared energies the finer solve used 48 and 156 nodes, cutoff
5, orders through 6, a 32 by 64 window and 28 nodes per cell.
The largest absolute changes in window spectra and integrated yields
were 0.029% and 0.0011% respectively. On primary 4, varying one control
at a time at nine energies isolated the largest shift to the cutoff,
which also moves the smooth source taper. Going from 17 to 33 energies
changed the mean joint-to-disk band comparisons by less than 0.033
percentage points. The axial control differed from the
[extrapolated Maxwell disk](cherenkov-sommerfeld-plane.md) by +0.0032%
and −0.0005% in band yield. The extrapolation assumes quadratic mesh error.

### Energy per passage

Sum both complete hemisphere integrals once. This counts radiation
leaving the rim as well as the faces. Adding the infinite film's guided
modes or a detector projection would double count energy. The last
column is a separate [lossless infinite-film ceiling](cherenkov-film-feedback.md)
on the same trajectory.

| Primary | Soft loss (eV) | Disk estimate (eV) | Film ceiling (eV) |
|---|---|---|---|
| 1 | 485.407 | 0.00702751 | 3.00857 |
| 2 | 485.530 | 0.00702928 | 3.02185 |
| 3 | 485.364 | 0.00702795 | 3.00017 |
| 4 | 486.110 | 0.00705432 | 3.04369 |
| 5 | 485.698 | 0.00704378 | 3.02786 |
| 6 | 485.725 | 0.00703684 | 3.02921 |

The disk estimates reach 0.001452% of continuous loss at most.
The largest change in integrated energy was 0.046% on energy refinement
and 0.0022% on solver refinement at 17 energies. These changes measure
sensitivity. They cannot exclude an unresolved narrow resonance between
samples. The analytic ceiling applies only to the laterally infinite
model. The [constant-index disk bound](cherenkov-disk-feedback.md)
does not cover this dispersive example.

## Window accuracy below and above threshold

Job 25672 compared the propagating film with the finite Maxwell disk at
175 and 230 keV. Both calculations used the same synthetic, lossless
index $n=1.46$, a 1 µm thickness and vacuum outside. The disk radius
was 2 µm. An electron entered normally at the centre. The rectangle
covered $0.25\le x\le 2.25$ µm and $-2\le y\le 2$ µm at either 1 or
2 µm beyond the exit. The two planes are alternative observations.
The subthreshold 175 keV signal includes interface and trajectory
radiation even though the internal Frank–Tamm yield vanishes.

Each energy used 256 seed-29 silica histories with FP64 midpoint
transport, screened Rutherford scattering and uncoupled radiation.
Both field calculations used two clock cells per transport row.
Electron IDs 0–5 were fixed before inspecting deflections. Eight
further paths at each energy stressed transverse direction and
displacement. Only the first six enter means and sampling errors.
Transport draws depend on batch size, so generating six electrons
would give different paths.

### Accepted photons and detector response

Integrate each spectrum on 33 equally spaced photon energies from
1.5 to 3 eV before pairing the two calculations by incident electron.
Both yield columns are in $10^{-6}$ photons per incident electron.
The uncertainties are sample standard deviations divided by $\sqrt{6}$.
The percentage is the mean paired difference divided by the disk mean.

| Electron energy | Distance | Disk mean ± SEM | Film minus disk ± SEM | Relative difference |
|---:|---:|---:|---:|---:|
| 175 keV | 1 µm | 275.09 ± 2.26 | −2.202 ± 0.032 | −0.800% |
| 175 keV | 2 µm | 233.44 ± 1.71 | −1.731 ± 0.024 | −0.742% |
| 230 keV | 1 µm | 1004.52 ± 7.17 | −0.642 ± 0.120 | −0.064% |
| 230 keV | 2 µm | 757.86 ± 5.57 | −2.525 ± 0.074 | −0.333% |

Apply the [synthetic ramp and triangle](cherenkov-joint-slab-field.md#broadband-collection-on-transported-histories)
after selecting the window. The entries below give film minus disk
absorbed energy per isolated one-electron pulse in $10^{-25}$ J,
with paired sampling SEM and relative difference. The fixed gain
$10^{12}$ V/J scales both differences and uncertainties. There is
no measurement of hardware calibration uncertainty in this study.

| Electron energy | Distance | Ramp | Triangle |
|---:|---:|---:|---:|
| 175 keV | 1 µm | −4.026 ± 0.046 (−0.755%) | −2.249 ± 0.058 (−0.879%) |
| 175 keV | 2 µm | −3.017 ± 0.040 (−0.645%) | −1.776 ± 0.034 (−0.819%) |
| 230 keV | 1 µm | −2.320 ± 0.196 (−0.112%) | −1.025 ± 0.106 (−0.111%) |
| 230 keV | 2 µm | −4.967 ± 0.152 (−0.313%) | −1.897 ± 0.070 (−0.275%) |

### Resolution and lateral limits

All 56 window integrals, including the stress paths, exceeded
$2.08\times10^{-4}$ photons per electron in each calculation.
The film used 128 Fourier nodes per axis and fourfold padding.
The disk used the two [quadratures above](#numerical-sensitivity).
The base solve kept orders through 8 with 64 source azimuths.
The refined solve kept orders through 10 with 96 source azimuths.
The maxima below include all 28 paths and both planes, rounded up.
The grid column is the change in film versus disk error in percentage
points. The last column compares base and refined disk integrals at
the same 17 energies.

| Quantity | Largest absolute error at 33 energies | 17 to 33 energies (pp) | Disk refinement |
|---|---:|---:|---:|
| Accepted photons | 1.475% | 0.112 | 0.0029% |
| Ramp absorbed energy | 1.422% | 0.090 | 0.0026% |
| Triangle absorbed energy | 1.397% | 0.209 | 0.0042% |

Separately, changing from 17 to 33 energies moved individual photon
yields by less than 0.044% for the film and 0.129% for the disk.
Disk refinement changed the sampled window spectra by less than
0.038%. The largest spectral errors were −4.576% at 175 keV (ID 158)
and −3.074% at 230 keV (ID 79), both at 1.875 eV and 2 µm.

**Supported comparison.** Use the 5% relative tolerance for the full
band in these two windows, at these two incident energies and fixed
index. Require every forward primary to stay within 0.20 µm of the axis
(at least 1.80 µm from the rim), with transverse direction cosine
magnitude at most 0.30. The stress paths reached 0.215 µm and
0.355 at 175 keV, and 0.219 µm and 0.313 at 230 keV, with each
maximum taken separately. The cuts cover 11 of the 14 study paths
at 175 keV and 12 of 14 at 230 keV. Their largest individual band errors were
1.043% and 0.655% or less. The margin to 5% exceeds the observed
quadrature and solver shifts even on the wider stress set.
`test_wide_window_extrema_against_finite_disk` checks the CPU scorer
at the largest sampled spectral discrepancies inside the cuts.
The evidence gives no uniform bound on unsampled paths, narrow
spectral features, arbitrary response curves, other apertures,
different distances or rectangular sidewalls.

**Hemisphere limits.** Divide each hemisphere's energy density by
photon energy before integrating photon number. The downstream
hemisphere is an infinite-film estimate. Its mean error relative to
the disk was −7.260% at 175 keV and −1.980% at 230 keV. Across all
paths the largest downstream deficits were 11.356% and 3.832%.
Upstream mean errors reached −41.265% and −61.127%. Do not extend
the window tolerance to a hemisphere or assign film guide power to
either face.

Both disk hemispheres together gave 0.002056–0.007459 eV per passage.
The [4.60 eV continuum ceiling](cherenkov-disk-feedback.md) was below
0.948% of continuous loss on all 28 paths. Only that ceiling enters
the feedback decision. Both original 256-electron populations include
[unsupported paths](cherenkov-disk-feedback.md#population-coverage).
Production must refuse the entire batch if any path fails.

### Reproduction

At revision `13c279ea379971f966e0967b28817a3f554e2e61`, each remote CPU
task ran `python -m checks.cherenkov_rectangle_692 --wide-passage TASK`
with the bundled catalog. Tasks 0–13 used 175 keV and 14–27 used
230 keV. Replay the complete logs in any order.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --wide-logs slurm-25672_*.out
```

Replay regenerates the paths, checks the geometry, optical identity,
solver settings, band integrals and both pulse responses, then applies
the continuum screen separately to each selected passage. The SHA-256
of the canonical JSON records in task order is
`b231ddbe8918907e9289aa0b511eef445099d25982af8f138c7b88ef31f02cc9`.

## Production ELSEPA crossings

Job 25702 repeated the [window comparison](#window-accuracy-below-and-above-threshold)
with production ELSEPA scattering and continuous energy loss. At revision
`2dba862026260a580ba98b5d050ac7445ed349fa`, run one remote CPU task per
index with the bundled catalog and one BLAS thread.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --production-passage "$SLURM_ARRAY_TASK_ID"
```

Tasks 0–3 used 175 keV and 4–7 used 230 keV. Each set used seeds 11–14
in order, one incident electron per seed. All eight passed without
replacement. The largest transverse direction cosine magnitude was
0.0822 and the largest radial excursion was 0.0301 µm. Both distances
gave identical transport fingerprints. At each distance `simulate`
and `score_spectra` agreed on the source identity and optical content
digest. The disk solve used those same transport rows.

The independent detector integral used a 1 pC pulse, a linear absorption
ramp from 25% to 75% across 1.5–3 eV and a gain of $10^8$ V/J. Applying
it to the collected production spectrum reproduced the pulse readings
within $10^{-12}$ relative. The table compares production with the
finite disk on 33 energies. Photon columns use $10^{-6}$ photons per
incident electron. The ramp difference is absorbed energy in $10^{-18}$ J
per pulse. Subtract the disk result for each seed before averaging.
SEM is the sample standard deviation across four seeds divided by two.
Percentages divide the mean difference by the disk mean.

| Energy | Distance | Disk photons ± SEM | Photon difference ± SEM | Photon error | Ramp difference ± SEM | Ramp error |
|---:|---:|---:|---:|---:|---:|---:|
| 175 keV | 1 µm | 273.30 ± 1.18 | −2.219 ± 0.024 | −0.812% | −2.510 ± 0.018 | −0.771% |
| 175 keV | 2 µm | 236.68 ± 1.50 | −1.733 ± 0.028 | −0.732% | −1.902 ± 0.033 | −0.654% |
| 230 keV | 1 µm | 999.93 ± 5.53 | −0.679 ± 0.128 | −0.068% | −1.424 ± 0.143 | −0.113% |
| 230 keV | 2 µm | 753.80 ± 2.72 | −2.499 ± 0.056 | −0.332% | −3.032 ± 0.074 | −0.314% |

**All 16 comparisons met the 5% broadband photon target.** Each yield
exceeded $2.32\times10^{-4}$ photons per electron. The largest absolute
band errors were 0.842% for photons and 0.796% for absorbed energy.
The largest sampled spectral errors were −2.928% at 175 keV (seed 11,
1.828125 eV, 1 µm) and −2.219% at 230 keV (seed 14, 1.875 eV, 2 µm).
Using 17 instead of 33 energies shifted the photon and ramp comparisons
by less than 0.029 and 0.037 percentage points respectively. The same
[disk refinement](#resolution-and-lateral-limits) on 17 shared energies
changed disk photon and ramp integrals by less than 0.0028% and 0.0021%.

The internal Frank–Tamm spectrum agreed with direct path quadrature
at 1,025 points per row, exactly zero at 175 keV and within
$6\times10^{-13}$ relative at 230 keV. The full downstream film estimate
fell below the disk by 7.264% and 1.966% in the respective means.
The 5% target applies only to accepted broadband photons. Four seeds
per energy give no population tail bound or extension beyond the
[window limits](#resolution-and-lateral-limits). The 4.60 eV feedback
ceiling stayed below 0.950% of continuous loss for every passage.

The first line of each log pins the revision. The SHA-256 of the four
JSON records per task, grouped in task order and serialized as canonical
JSON, is `28e4f4db02dd57a8549e034e29da09f15708e73bab51c8c73cd8dc55d3c831b5`.
