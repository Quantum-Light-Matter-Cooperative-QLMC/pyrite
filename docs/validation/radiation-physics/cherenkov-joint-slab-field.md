# Joint downstream field of a single slab

Validation: cherenkov-joint-slab-field

## Observable and source

For one continuous electron entering at $z=0$ and leaving at either face of a
laterally infinite, homogeneous, isotropic, nonmagnetic film of thickness $d$,
find the two complex downstream amplitudes at the $z=d$ reference plane.
The squared moduli sum to photons per eV per vacuum steradian. Assume a
prescribed path, straight uniform exterior legs, reciprocal passive weak-loss
optics and a propagating vacuum observation direction.

[Chi et al., Eq. (2)](https://doi.org/10.1038/s41377-024-01712-x)
use a reciprocal optical field integrated along a straight electron line.
Their printed factor $e^{-i\omega z/v}$ corresponds to $t=-z/v$ for
positive speed $v$ in the transform used here. For a general oriented path
the sign follows directly by transforming the point current with
$e^{+i\omega t}$ (time dependence $e^{-i\omega t}$). With electron charge
$-e$, the current integrated against a unit incident reciprocal solution
$\mathbf{F}_j$ gives $-e I_j$, where

$$
I_j=\int e^{i\omega t}\mathbf{F}_j(\mathbf{r})\cdot d\mathbf{r}.
$$

Lorentz reciprocity exchanges source and detector without complex conjugation.
The outgoing vacuum Green function gives spectral field magnitude
$\mu_0 e\omega |I_j|/(4\pi R)$ at distance $R$. Positive-frequency Parseval
multiplies its square by $R^2/(\pi\mu_0 c)$ for energy per angular frequency
per steradian. Divide by $\hbar\omega$ and change variables to photon energy
$E=\hbar\omega$. Up to a common phase,

$$
A_j=\sqrt{\frac{\alpha}{4\pi^2 E}}\,k I_j,\qquad k=E/(\hbar c).
$$

With $E$ in eV and $\hbar c$ in eV mm, $k I_j$ is dimensionless.

## Reciprocal scattering solution

Write the observation direction as $u\hat{\mathbf{r}}+w\hat{\mathbf{z}}$,
where $u=\sqrt{n_x^2+n_y^2}$, $w=\sqrt{1-u^2}$ and the radial unit vector
points along the transverse projection (choose a fixed transverse axis on axis).
All waves share $e^{-iku\hat{\mathbf{r}}\cdot\mathbf{r}}$.
For relative permittivity $\epsilon$, let $q=\sqrt{\epsilon-u^2}$ on the passive
branch. A wave with axial wavenumber $\sigma kq$, $\sigma=\pm1$, has
electric vectors per unit tangential field and normalized admittances

$$
\mathbf{f}_s=\hat{\mathbf{z}}\times\hat{\mathbf{r}},\quad
\mathbf{f}_p=\hat{\mathbf{r}}+\sigma(u/q)\hat{\mathbf{z}},\quad
Y_s=q,\quad Y_p=\epsilon/q.
$$

These follow from transversality and the magnetic field proportional to the
wavevector cross electric field. Set $q=w$ in vacuum. The reciprocal incident
wave has $\sigma=-1$ and tangential magnitude $b_s=1$ or $b_p=w$,
so the incident p vector has axial component $-u$.

For either polarization label vacuum and film by 0 and 1. Tangential
continuity gives $1+r_{ab}=t_{ab}$ and $Y_a(1-r_{ab})=Y_b t_{ab}$.
Let $r=r_{10}=(Y_1-Y_0)/(Y_1+Y_0)$ and $P=e^{ikqd}$.
The left-going film coefficient at $d$ obeys $B=b(1-r)+r^2P^2 B$.
Thus the axial factors multiplying the corresponding electric vectors are

$$
\begin{aligned}
z>d &: \quad b e^{-ikw(z-d)},\quad
[-br+(1+r)rP^2B]e^{ikw(z-d)},\\
0<z<d &: \quad B e^{ikq(d-z)},\quad rPB e^{ikqz},\\
z<0 &: \quad (1+r)PB e^{-ikwz}.
\end{aligned}
$$

Each pair lists the negative axial wave first. Both internal propagation
distances are nonnegative, so passive loss attenuates both waves.

## Path integration and filters

On a straight cell of length $L$ with linear Lorentz factor, the elapsed
clock length follows by integrating $\gamma/\sqrt{\gamma^2-1}$ over distance,

$$
c\Delta t=L\frac{\gamma_a+\gamma_b}
{\sqrt{\gamma_a^2-1}+\sqrt{\gamma_b^2-1}}.
$$

Interpolate the clock linearly within each subdivision. With the initial
scalar wave factor including time denoted by $C$, the cell contributes

$$
C(\mathbf{f}_j\cdot\Delta\mathbf{r})
\frac{e^{iD}-1}{iD},\quad
D=k(c\Delta t-u\hat{\mathbf{r}}\cdot\Delta\mathbf{r}+\sigma q\Delta z).
$$

At phase matching the ratio tends to one. For a vacuum leg with oriented
unit tangent $\hat{\mathbf{v}}$, speed $\beta c$ and phase slope
$h=k(1/\beta-u\hat{\mathbf{r}}\cdot\hat{\mathbf{v}}+\sigma w\hat v_z)$,
adiabatic damping at infinity yields
$C(\mathbf{f}_j\cdot\hat{\mathbf{v}})/(ih)$ at entry and its negative
evaluated at departure, using the waves on that side of the film.
For uniform motion in vacuum, $r=0$ and the finite integral equals the
departure primitive minus the entry primitive. The two exterior terms
cancel it exactly. For normal motion the azimuthal projection vanishes.
All terms add before squaring, preserving interference between interface,
bulk and trajectory contributions.

## Implementation comparison

In `montecarlo/spectrum/_cherenkov_field.py::_joint_modes`,
`rho`, `q` and `g` denote $u,w,q$ respectively. The implementation
restricts $\operatorname{Re}\epsilon\ge1$. Its `forward` and `backward`
are $B$ and $rPB$. Tangential continuity yields `transmitted` directly
and gives `reflected` as $B+rP^2B-b$, equivalent by the equation for $B$.
The argument `axial` is $-\sigma q$ in the film, so both the longitudinal
p projection and the phase increment have the required signs.
For a growing integrand the code evaluates the same integral from the other
end using $e^{iD}(e^{-iD}-1)/(-iD)$. The upstream return subtracts only
the transmitted primitive. Downstream departure subtracts both incident
and reflected primitives.

The clock in `_cells` uses kinetic energy in keV converted to eV before
division by the rest energy, giving $\gamma-1$. Both track lengths and
`HC_EV_ANG` use the same angstrom-to-mm conversion. The final factor
$k\sqrt{\alpha/E}/(2\pi)$ matches the vacuum flux normalization.
No fitted constants or tabulated reference data enter this comparison.

For a normal straight trajectory with $\beta=1/2$, $\epsilon=1.8$,
$(n_x,n_y)=(0.6,0)$ and $kd=5\pi/6$, the internal phase factor is $P=-1$.
For p polarization $r=1/11$, $B=11/15$, the reflected amplitude is zero
and the transmitted amplitude is $-4/5$. Combining the two exterior legs
and the two film waves gives

$$
kI_s=0,\qquad
kI_p=\frac{1+e^{5\pi i/3}}{i}
\left(\frac12-\frac{11}{24}+\frac1{96}\right)
=\frac{5(1+e^{5\pi i/3})}{96i}.
$$

At 2 eV with two clock cells, the absolute deviation in $kI_p$ was
less than $5\times10^{-16}$ and the s amplitude was zero. This comparison
uses the same rounded physical constants as the implementation.

The symbolic comparison supports **rederived** for the prescribed
piecewise clock. Convergence to a continuously varying speed requires
a separate refinement check.

## Scope of the regression anchor

The anchor covers the downstream propagating amplitudes of the infinite
film with the prescribed clock. In `test_cherenkov_field.py`, a straight
inclined crossing checks both polarization densities against the planar
stack with real and complex index. A separate angular integral checks
finite acceptance. Transported passages check the complex amplitudes
against reciprocal fields for both exit faces. The vacuum, half-wave and
phase-matched cases test cancellation, subthreshold emission and the
removable pole. Clock refinement tests a separate discretization error.

### Where finite collection changes the result

The [finite-disk Maxwell reference](cherenkov-finite-disk.md) measures
signed scattered flux after subtraction of the vacuum charge field.
For a centered normal crossing at 0.8 times the speed of light, use real
index 1.46 and fix the thickness L to the 2 eV vacuum wavelength
(619.921 nm). Integrate over an annulus of radii 0.5L to 2L at each
distance from the exit. Hold all dimensions fixed over 1.5–2.5 eV.

The table gives 100 times the propagating prediction divided by the
Maxwell result minus 100, in percent. The film control extends through
the radial absorber. The last column reports the largest absolute
spectral discrepancy among the 17 sampled energies.

| Distance | Radius | Band error (%) | Peak spectral error (%) |
| --- | --- | ---: | ---: |
| L | film | +2.13 | 4.66 |
| L | L | −4.57 | 9.16 |
| L | 2L | +2.43 | 5.59 |
| L | 4L | +2.11 | 5.07 |
| 2L | film | −0.84 | 1.77 |
| 2L | L | −5.26 | 16.33 |
| 2L | 2L | −1.46 | 4.44 |
| 2L | 4L | −0.96 | 3.60 |

Reproduce with `checks.cherenkov_joint_692 --disk-band` at
`211d1ba74271`. The table uses 2048 polar nodes and 128 cells per
vacuum wavelength. The change in integrated Maxwell flux from 64 to
128 cells was up to 0.64%, larger than the smallest disk's margin
against 5% at distance 2L. Doubling absorber width at 64 cells changed
the integral by less than 0.002%. Refining from 9 to 17 energies changed
the Maxwell integral by less than 0.06% and the propagating integral by
less than 0.09%. These are refinement sensitivities. One deterministic
crossing gives no sampling uncertainty estimate.

`test_joint_band_against_finite_disks` propagates the joint amplitude
directly and checks the discrete comparisons. The spectral residuals
show why a broadband agreement cannot justify arbitrary detector
weighting. The study establishes neither a general clearance rule nor
a calibrated detector count for transported trajectories.

### Broadband collection on transported histories

Run `python -m checks.cherenkov_joint_692 --plane` on a remote CPU
at revision `fad8670afa44`. Job 25622 used six 230 keV primary electrons
in 1 µm of fused silica (seed 11). Each primary contributes a separate
spectrum over 1.5–3 eV. Integrate the signed propagating flux over
$x=0.25$ to $2.25$ µm and $y=-2$ to $2$ µm, weighting boundary pixels
by their area inside the rectangle. Place the rectangle at either 1 or
2 µm beyond the exit. Each plane is an alternative measurement.

The two calculations evaluate the reciprocal current integral separately
on the same histories. They share the propagating Fourier transform and
the aperture integration. Compare the photon yields at fixed mesh before
varying the direction grid, the number of clock cells per transport row,
the Fourier padding and the energy grid separately. Estimate the standard
error of each band mean across the six primaries, keeping all energies
from a given primary together.

Replay the complete log with
`python -m checks.cherenkov_readout_692 --plane slurm-25622.out`.
The synthetic ramp increases linearly from 20% to 80% absorption over
the band. The triangle peaks at 100% at 2.25 eV and vanishes outside
1.875–2.625 eV. Both use one primary per isolated pulse and a gain of
$10^{12}$ V/J. The spectra already include the aperture. Neither
response represents a measured calibration.

Job 25622 produced the following results at 128 direction nodes per
axis, two clock cells per row, double Fourier padding and 33 energies.
Each pulse contains one incident primary. The uncertainty column gives
the standard error of the mean photon yield across six histories.

| Distance (µm) | Photons per primary | Standard error | Ramp (J per pulse) | Triangle (J per pulse) |
|---|---|---|---|---|
| 1 | 0.00100895 | 0.00001169 | 2.11042e−22 | 9.14765e−23 |
| 2 | 0.000757045 | 0.000002527 | 1.60782e−22 | 6.84905e−23 |

The maximum relative difference across all 396 matched spectral samples
was below $6.14\times10^{-10}$. The table gives the signed percentage
change in mean photon yield, $100(Y_{\rm coarse}/Y_{\rm fine}-1)$,
varying only the named setting.

| Setting | Coarse | Fine | 1 µm (%) | 2 µm (%) |
|---|---|---|---|---|
| Direction nodes per axis | 96 | 128 | +0.0542 | +0.00845 |
| Clock cells per row | 2 | 4 | +0.000577 | +0.000605 |
| Fourier padding factor | 2 | 4 | −0.0496 | −0.0475 |
| Energy nodes | 17 | 33 | +0.0107 | +0.0266 |

The largest change in either mean absorbed energy on these comparisons
was 0.112% or less. Agreement on a common propagating grid cannot bound
the effects of near fields and lateral boundaries. The
[rectangular aperture on a disk](cherenkov-disk-rectangle.md) provides a
separate Maxwell comparison for a prescribed straight passage only.

## Independent check of the propagated window spectrum

[Chi et al., Eq. (2)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11882952/)
uses a charge moving toward decreasing $z$, so $-z/v$ is the traversal
time. With the same positive Fourier phase on a general path, a linear
cell of length $L$ contributes a scalar weight to each reciprocal wave.
Let $\phi$ be the initial phase and $\delta$ the total phase change,
including both the clock and spatial terms. Direct integration gives

$$
W = L\int_0^1 e^{i(\phi+t\delta)}\,dt
= L e^{i(\phi+\delta/2)}\frac{\sin(\delta/2)}{\delta/2}.
$$

For a real phase, the sine ratio is real and even. The weight has units
of mm, approaches $L e^{i\phi}$ at phase matching and vanishes at each
nonzero integer multiple of $2\pi$ in $\delta$. Splitting an affine cell
leaves the coherent sum unchanged. A complex phase in an absorbing film
requires the analytic continuation of the integral.

For an outgoing vacuum wave let $\mathbf{u}=(n_x,n_y)$,
$w=\sqrt{1-\lvert\mathbf{u}\rvert^2}>0$ and
$\hat{\mathbf{n}}=(\mathbf{u},w)$. With radial unit vector
$\hat{\mathbf{r}}$, take $\hat{\mathbf{s}}=\hat{\mathbf{z}}\times\hat{\mathbf{r}}$
and $\hat{\mathbf{p}}=w\hat{\mathbf{r}}-\lvert\mathbf{u}\rvert\hat{\mathbf{z}}$.
The electric amplitude and impedance-scaled magnetic amplitude are

$$
\mathbf{a} = A_s\hat{\mathbf{s}}+A_p\hat{\mathbf{p}},\qquad
\mathbf{b} = \hat{\mathbf{n}}\times\mathbf{a}
= A_p\hat{\mathbf{s}}-A_s\hat{\mathbf{p}}.
$$

Here $\lvert A_j\rvert^2$ counts photons per eV per sr per passage.
At distance $Z$ downstream, transform each tangential component by

$$
T[f](\mathbf{x})=\frac{1}{\lambda}
\int_{\lvert\mathbf{u}\rvert<1}\frac{d^2\mathbf{u}}{w}\,
f(\mathbf{u})e^{ik(\mathbf{u}\cdot\mathbf{x}+wZ)},\qquad
k=\frac{2\pi}{\lambda}.
$$

Jackson, *Classical Electrodynamics*, 3rd ed., §6.7, gives the normal
Poynting flux. In the positive-frequency photon normalization the signed
spectrum through a window $B$ is

$$
\frac{dN_B}{dE}=\int_B
\operatorname{Re}\!\left(T[a_x]T[b_y]^*-T[a_y]T[b_x]^*\right)d^2\mathbf{x}.
$$

A full plane fixes the normalization. Integration over $\mathbf{x}$ gives
$\lambda^2\delta^{(2)}(\mathbf{u}-\mathbf{u}')$, and the diagonal cross
product has normal component $w(\lvert A_s\rvert^2+\lvert A_p\rvert^2)$.
This leaves exactly $d^2\mathbf{u}/w=d\Omega$ and cancels the propagation
phase. Local interference can reverse the sign on a finite patch.
Clipping it would spoil this check.

For direction spacing $h$ and padded transform length $M$, the spatial
pitch is $\lambda/(Mh)$. A normalized two-dimensional inverse transform
needs a factor $M^2h^2/\lambda$ after the division by $w$. The flux
density in photons per eV per mm² is weighted by the intersected area of
each pixel in mm². Wavelength, offsets, window edges and distance must all
use the same length unit. Only propagating modes of the infinite film
enter this calculation.

### Comparison at `ee08c4a93`

`_cell_weight` passes $\delta/(2\pi)$ to the normalized sinc.
For real spans from $-80$ to $44$ radians, including zero and $2\pi$,
the maximum absolute difference from 96-point Gauss integration divided
by $L$ was below $4\times10^{-15}$ on CPU.

`_joint_window_spectrum` uses `q` for $w$. Its four components are the
tangential parts of $\mathbf{a}/w$ and $\mathbf{b}/w$ with the positive
propagation phase. `_window_fields` uses signed frequency indices and
separate inverse transforms in $x$ and $y$. With $h=2/128$ and $M=512$,
the field factor is $64/\lambda$ and the pitch is $\lambda/8$.
`_pixel_widths` computes overlaps in mm for each energy separately.

For an independent CPU check, turn a vacuum electron at $\beta=0.8$
from $+\hat{\mathbf{z}}$ to $(0.36,-0.48,0.8)$ halfway through 1 µm.
Project the difference of $\hat{\mathbf{v}}/(1/\beta-\hat{\mathbf{n}}\cdot\hat{\mathbf{v}})$
before and after the turn onto the transverse plane. Use the turn's
arrival phase and evaluate the Cartesian Fourier sum directly on the
same mesh. At 1.5, 2.25 and 3 eV the two window spectra agreed within
$2\times10^{-15}$ relative. At 2.25 eV the 1 and 2 µm windows gave
$1.42071374\times10^{-4}$ and $1.25391048\times10^{-4}$ photons/eV.

A second check injected two s waves with $n_x=62/64,63/64$ and $n_y=0$.
At 1.5 eV their electric contributions at the window center were $1$
and $-1.2$ in the transformed photon units. The signed integral was
$-4.9196070\times10^{-8}$ photons/eV, agreeing with a direct sum of the
two-wave interference pattern within $3\times10^{-15}$ relative.

**Verdict.** Rederived for the propagating field and signed window
integral. These comparisons test the discrete transform and normalization.
They do not bound angular discretization, missing modes or finite-rim
effects. See the [batching check](cherenkov-joint-face-energy.md#independent-check-of-the-downstream-photon-spectrum)
for the shared field evaluation.
