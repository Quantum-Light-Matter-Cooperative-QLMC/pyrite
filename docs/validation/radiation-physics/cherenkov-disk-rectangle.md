# Rectangular acceptance for a centered dielectric disk

Validation: cherenkov-disk-rectangle

## Observable and limits

A charge crosses the center of a circular, homogeneous, isotropic,
nonmagnetic disk at constant speed normal to its faces. The same symmetry
holds for an extended film. In downstream vacuum the signed axial flux of
the **scattered fields alone** depends only on radius. A rectangle displaced
from the axis selects part of that flux. Moving the track off the axis of a
finite disk would break the symmetry.

At unit index the scattered fields vanish. Reversing the charge reverses
both fields and preserves the flux. A forward plane wave gives positive
axial flux, but local interference can give either sign. A vanishing aperture
collects zero. An aperture enclosing the entire right half of a ring
collects half its signed spectrum.

## Independent derivation

Use the [finite-disk solution](cherenkov-finite-disk.md) of Maxwell's curls
(Jackson, *Classical Electrodynamics*, 3rd ed., §6.3). Its dimensionless
scattered fields $u_r,h_\phi$ multiply $qZ_0/\lambda,q/\lambda$ to give the
physical temporal Fourier transforms. Here $Z_0$ is the vacuum impedance,
$q$ the charge of one electron and $\lambda$ the vacuum wavelength. For real
fields, the two frequency signs in Parseval give a factor $1/\pi$ at positive
frequency. Dividing energy per angular frequency by photon energy and
changing variables to photon energy $E$ in eV gives the factor $1/(\hbar E)$
with $\hbar$ in J s.

Write $s=k\rho$ for physical radius $\rho$ scaled by $k=2\pi/\lambda$.
The full ring area is $2\pi s\,ds/k^2$. Since $q^2Z_0/\hbar=4\pi\alpha$,
the spectrum per unit scaled radius is

$$
D(s)=\frac{q^2 Z_0}{\pi\hbar E\lambda^2}
\frac{2\pi s}{k^2}\operatorname{Re}(u_r h_\phi^*)
=\frac{2\alpha}{\pi E}s\operatorname{Re}(u_r h_\phi^*).
$$

In scaled coordinates let the rectangle be $[a,b]\times[-H,H]$ with
$0\le a<b$ and $H>0$. On a ray in the upper right quadrant the accepted
radial interval starts at $a/\cos\phi$ and ends at the first of the right
and top edges. Clipping to cell $[s_j,s_{j+1}]$ gives bounds

$$
L_j=\max\left(s_j,\frac{a}{\cos\phi}\right),\qquad
U_j=\min\left(s_{j+1},\frac{b}{\cos\phi},\frac{H}{\sin\phi}\right).
$$

Reflection across the horizontal axis doubles the contribution.
For each plane the spectrum in photons/eV per crossing is

$$
\frac{dN_{\rm rect}}{dE}=\frac{1}{\pi}\sum_j
\int_0^{\pi/2}\int_{L_j}^{\max(L_j,U_j)}D(s)\,ds\,d\phi .
$$

The grid must reach the far corner $\sqrt{b^2+H^2}$.

For the physical mesh in `_disk_rectangle`, take $\lambda=2\pi\hbar c/E$
with $\hbar c$ in eV µm. At $m$ cells per µm, the scaled pitch is $k/m$.
Multiply all lengths in µm by $k$, including the disk radius, 1 µm
thickness, 1 and 2 µm downstream distances, padding and aperture
$(a,b,H)=k(0.25,2.25,2)\,\mu\mathrm{m}$. The physical cell counts stay
fixed while the cells per wavelength change with energy.

## Comparison with the implementation

The distinction between density per $ds$ and density per $s\,ds$ matters
for a partial ring. The derivation above starts with the former. Inspecting
`_disk_flux` in `tests/montecarlo/spectrum/test_cherenkov_disk.py` gives
the latter for `profile=True`. It returns $P(s)=D(s)/s$ at the midpoint,
with the azimuthal integral included. For a complete ring, multiplying
$P_j$ by the midpoint radius and cell width integrates $P_j s\,ds$ exactly
when $P_j$ is constant.

For a partial ring, integrating $s\,ds$ along each ray gives

$$
\frac{dN_{\rm rect}}{dE}=\sum_j P_j
\frac{1}{2\pi}\int_0^{\pi/2}[U_j^2-L_j^2]_+\,d\phi
=\sum_j P_j\frac{A_j}{2\pi},
$$

where $[t]_+=\max(t,0)$ and $A_j$ is the scaled area of the rectangle
inside ring $j$, including both signs of $y$. Holding $P_j$ constant
gives uniform flux per unit area within that ring. Integrating $P_j$
against radial length alone would omit the radius factor.

In `tests/montecarlo/spectrum/test_cherenkov_disk_rectangle.py`,
`_rectangle_from_rings` integrates the height of the first-quadrant
intersection of a disk with a rectangle. At disk radius $s$ it uses
the constant height $H$ up to the crossing and then integrates
$\sqrt{s^2-x^2}$ up to the clipped right edge. Subtracting the portion
left of $a$, doubling for reflection, then differencing successive disk
areas yields precisely $A_j$. The factor $1/(2\pi)$ removes the full
azimuth already present in $P_j$.

The unit conversion in `_disk_rectangle` uses `HC_EV_ANG` times
$10^{-4}$ to obtain $hc$ in eV µm. The Maxwell pitch and aperture
edges share the same $k$. The 4 µm profile extends past the far corner
at about 3.0104 µm.

### Numerical checks

I evaluated the squared ray bounds independently by splitting at each
change of active edge. Constant bounds integrate in proportion to the
angle. The other squared bounds use the primitives $\tan\phi$ for
$\sec^2\phi$ and $-\cot\phi$ for $\csc^2\phi$.

- With scaled bounds $(a,b,H)=(0.25,2.25,2)$ and edges
  $(0,0.7,1.9,2.1,2.8,3.2)$, the five coefficients of $P_j$ agreed
  with the area implementation to within $4\times10^{-16}$ in absolute
  value. Their sum was $4/\pi$ as required by the area of eight.
  The signed profile $(-2,1,-4,0.5,3)$ gave $0.044174624298935$
  photons/eV.
- For a 2 µm radius disk at $\beta=0.7$, 12 cells per µm and 1 µm
  padding, I used energies 1.23984198 and 1.85976297 eV, giving one
  and 1.5 wavelengths per µm with the repository constant. The unit
  index result vanished on both planes. At index 1.46 the independent
  angular integration of the same Maxwell profiles agreed with
  `_disk_rectangle` to within $3\times10^{-19}$ photons/eV on both
  planes at both energies.

**Verdict — rederived.** The units, sign and normalization agree with the
finite-disk convention. The numerical differences are consistent with
floating-point rounding. These checks use no external data or accelerator
comparisons. They give no bound on Maxwell mesh error or on the accuracy
of a propagating-field approximation.

## Matched silica study

Run `pixi run --locked python -m checks.cherenkov_rectangle_692` on a
remote CPU with one BLAS thread. Use the dispersive silica response,
1 µm thickness, aperture and 1.5–3 eV band of the
[transported study](cherenkov-joint-slab-field.md#broadband-collection-on-transported-histories).
Replace the six scattered paths in **both** solvers with one centered
230 keV electron at constant velocity normal to the film. The aperture
spans 0.25–2.25 µm in x and ±2 µm in y, either 1 or 2 µm beyond the
exit. Hold these physical dimensions fixed as the wavelength changes.

Compare the joint propagating prediction with the extended Maxwell film
to measure the effect of omitting nonpropagating modes together with
numerical error. Compare disks of radius 2 and 4 µm with the extended
film to isolate sensitivity to the rim. Compare the prediction directly
with each disk for the combined discrepancy. Use the same photon energies
and plane in each ratio. Do not divide by unresolved signals.

The Maxwell study uses 64, 96 and 128 cells per µm. At 64 cells per µm
double the absorber thickness from 1 to 2 µm. Vary the Fourier padding
factor from two to four at 128 angular nodes per axis, then double the
angular grid at fixed padding. Compare nine and 17 energy nodes on
every mesh, with 33 on the finest mesh and all propagating controls.
Inspect each signed spectrum before interpreting the synthetic ramp and
triangle responses. Any negative sample prevents detector projection
on that grid. This study cannot determine sampling uncertainty for
transported paths, rectangular radiator edge errors or radiation feedback.

### Silica results and numerical sensitivity

Job 25625 ran on one CPU on qlmc-ace at revision `1402f1adee38`
(23 min 28 s, peak batch RSS 7,964,520 KiB). Replay the complete log with
`pixi run --locked python -m checks.cherenkov_rectangle_692 --compare slurm-25625.out`.
The replay checks the revision, response, geometry, spectra, nested
integrals and synthetic detector projections. All 15 spectra were positive
on both planes.

The table gives $100(P/M-1)$ in percent, with the 256-node propagating
prediction $P$ at padding factor four and the Maxwell reference $M$ at
128 cells per µm and 1 µm absorber thickness. Each pair lists the 1 µm
plane first, then the 2 µm plane. The band uses 33 energies. The peak
is the signed discrepancy of largest magnitude among those samples.
The ramp and triangle columns compare absorbed energy under the two
synthetic responses.

| Maxwell reference | Band photons (%) | Spectral peak (%) | Ramp (%) | Triangle (%) |
| --- | --- | --- | --- | --- |
| Extended film | −0.902 / −1.021 | −1.766 / −1.768 | −1.142 / −1.195 | −0.797 / −0.912 |
| Disk, 2 µm radius | −1.163 / −1.349 | −2.180 / −2.527 | −1.404 / −1.497 | −1.097 / −1.217 |
| Disk, 4 µm radius | −0.972 / −1.184 | −2.019 / −2.047 | −1.212 / −1.345 | −0.867 / −1.096 |

At 17 energies the individual Maxwell band integrals at 96 cells per µm
exceeded those at 128 by 0.80–0.88%. Much of that shift cancels in the
ratio of disk to film evaluated on the **same mesh**. The table gives
$100(D/F-1)$ in percent for the disk and film band integrals $D$ and $F$.

| Cells per µm | Energies | 2 µm radius, 1 / 2 µm planes | 4 µm radius, 1 / 2 µm planes |
| --- | --- | --- | --- |
| 64 | 17 | 0.2969 / 0.2849 | 0.0803 / 0.1684 |
| 96 | 17 | 0.3022 / 0.2937 | 0.0874 / 0.1696 |
| 128 | 17 | 0.3038 / 0.2972 | 0.0894 / 0.1703 |
| 128 | 33 | 0.2644 / 0.3332 | 0.0702 / 0.1656 |

From 96 to 128 cells per µm, the largest change in the paired ratio
was 0.00351 percentage points for the band and 0.0363 points at the
17 shared energies. At 128 cells per µm, refining from 17 to 33 energies
changed the band ratio by up to 0.0395 points. For the 2 µm disk at
the nearer plane, the sampled peak rose from 1.345% at 1.875 eV to
1.528% at 1.828125 eV. This sensitivity motivates refining the energy
grid alongside the mesh.

Use `--refine` remotely for 65 energies at 128 and 160 cells per µm.
Add `--refinement LOG` to the base replay for the log from `f82ee5bea401`.
The replay requires agreement at the 33 repeated energies in the
propagating prediction and all three 128-cell Maxwell controls on both
planes. The changes measure numerical sensitivity. Cancellation in a
paired ratio cannot bound absolute flux error or establish a 5% tolerance
for transported histories.

### Sensitivity to the electron path

Add `--native slurm-25622.out` to the replay of job 25625. Compare the
joint propagating calculation on each of the six transported histories
with the same calculation on the straight path. Use 128 direction nodes
per axis, padding factor four and 33 energies in both runs. Use two clock
cells per transport row and one for the constant-speed crossing. Each
transported primary supplies one sample. The straight denominator is fixed.

| Plane (µm) | Straight photons | Mean change (%) | Standard error (percentage points) | Range over six primaries (%) |
| --- | --- | --- | --- | --- |
| 1 | 0.00102876 | −1.877 | 1.136 | −7.289 to +0.586 |
| 2 | 0.000757933 | −0.070 | 0.334 | −1.224 to +1.151 |

The fourth primary gave 7.29% fewer photons than the straight path on
the nearer plane and 1.15% more on the farther plane. Its near-plane
absorbed energies fell by 8.36% for the ramp and 7.04% for the triangle.
Halving the padding factor changed each photon mean difference by less
than 0.002 percentage points.

These differences measure sensitivity to the path. Both predictions use
the same propagating solver. Assessing the 5% accuracy target for those
histories requires an independent calculation with the same paths.

The [direct Sommerfeld comparison](cherenkov-sommerfeld-plane.md#matched-transported-passage)
uses the same fourth primary to separate the effects of omitted modes
and Fourier sampling in an extended film.

### Testing mesh error against the direct film

Use the **straight axial control** from the
[Sommerfeld replay](cherenkov-sommerfeld-plane.md#broadband-comparison-protocol)
and add the refinement log from job 25629. This compares a continuous
angular integral with an extended Maxwell film on a spatial mesh. Both
calculations include evanescent interference. The six scattered paths
do not enter this comparison.

For each energy and plane, test the hypothesis that the leading error
in a Maxwell spectrum $M_m$ is proportional to $1/m^2$, where $m$ is the
number of cells per µm. With $a<b$ cells per µm, eliminating that term
gives the Richardson estimate

$$
M_* = M_b + \frac{a^2}{b^2-a^2}(M_b-M_a).
$$

Use only the common energy samples of the two meshes and the direct
film. Keep the absorber thickness at 1 µm. Reject nonpositive or
nonfinite estimates. Each entry compares band photons with the direct
outgoing film, in percent, at 1 and 2 µm respectively.

| Cells per µm | Energies | Fine mesh (%) | Extrapolated (%) |
| --- | --- | --- | --- |
| 64 and 96 | 17 | +2.0104 / +1.8481 | −0.04752 / −0.03691 |
| 96 and 128 | 17 | +1.1257 / +1.0356 | −0.01175 / −0.00918 |
| 128 and 160 | 17 | +0.7189 / +0.6616 | −0.00421 / −0.00330 |
| 128 and 160 | 33 | +0.7184 / +0.6610 | −0.00421 / −0.00330 |

At 33 energies the 256-node propagating Fourier prediction exceeded the
direct outgoing film by 0.2125% and 0.0033%. The larger positive error
of the finite mesh explains why the prediction fell below the raw Maxwell
film at both distances.

A sharp rim can change the convergence order. Apply the same extrapolation
to the disks only as a sensitivity check. At 33 energies and 128 and 160
cells per µm the 2 µm disk exceeded the extrapolated film by 0.2675%
and 0.3368%. The 4 µm disk exceeded it by 0.0703% and 0.1662%. The
corresponding changes on the uncorrected 160-cell mesh were 0.2655%
and 0.3345% for the smaller disk and 0.0702% and 0.1658% for the larger.
Agreement on the film does not certify a disk extrapolation or provide a
clearance rule for a rectangular radiator.
