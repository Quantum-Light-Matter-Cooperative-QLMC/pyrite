# Propagating energy through the two slab faces

Validation: cherenkov-joint-face-energy

## Observation from either side

Use [Chi et al., Eq. (2)](https://doi.org/10.1038/s41377-024-01712-x)
with the [downstream vacuum normalization](cherenkov-joint-slab-field.md).
Keep one electron's prescribed trajectory, cell clock and straight exterior
legs. For a homogeneous isotropic nonmagnetic slab between vacuum half spaces,
reflection about its midplane preserves the dielectric profile even with
weak absorption. Let $M=\operatorname{diag}(1,1,-1)$ and
$\mathbf{r}'=M\mathbf{r}+d\hat{\mathbf{z}}$ for thickness $d$.
Under reflection the electric field transforms by $M$ and the magnetic
field by $-M$, preserving the tangential boundary conditions.
With transverse radial direction $\hat{\mathbf{h}}$, polar cosine
$w>0$ measured from the outward normal and $u=\sqrt{1-w^2}$, choose

$$
\hat{\mathbf{n}}_\pm=u\hat{\mathbf{h}}\pm w\hat{\mathbf{z}},\qquad
\hat{\mathbf{s}}=\hat{\mathbf{z}}\times\hat{\mathbf{h}},\qquad
\hat{\mathbf{p}}_\pm=w\hat{\mathbf{h}}\mp u\hat{\mathbf{z}}.
$$

Thus $M$ maps the downstream basis to the upstream basis with no
extra polarization sign. The upstream unit reciprocal solution at the
entrance maps to the downstream solution referenced to the exit, so

$$
I_{j,-}=\int e^{i\omega t}
\mathbf{F}_{j,+}(\mathbf{r}')\cdot M\,d\mathbf{r}.
$$

The clock is unchanged. The incoming electron leg now occupies the
incident optical half space. A returning electron ends there too,
while a transmitted electron ends in the other half space. Incoming
and departing semi-infinite primitives retain opposite signs.

## Energy measure and vacuum limits

The positive solid angle element is $dw\,d\phi$ on each hemisphere.
For band $[E_a,E_b]$ and vacuum wavenumber $k=E/(\hbar c)$,

$$
W_\pm=\int_{E_a}^{E_b}dE\int_0^1dw\int_0^{2\pi}d\phi\,
E\sum_{j=s,p}|A_{j,\pm}|^2,\qquad
A_{j,\pm}=\frac{kI_{j,\pm}}{2\pi}\sqrt{\frac{\alpha}{E}}.
$$

The squared amplitudes are photon densities per eV per steradian.
The result is nonnegative in eV per passage. Each mode already carries
its far-field flux, so a second projection by $w$ would undercount grazing
directions. Guided and dissipated energy lie outside these integrals.

For uniform vacuum motion the incoming and outgoing primitives cancel
the interior endpoint difference on either side. For an instantaneous
normal velocity reversal in vacuum at fixed speed $\beta c$, the s term
vanishes and the endpoint difference gives
$|kI_{p,\pm}|=2\beta u/(1-\beta^2 w^2)$.
Integrating the square yields the same energy through each face,

$$
W_\pm=\frac{\alpha(E_b-E_a)}{\pi}
\left[\frac{1+\beta^2}{\beta}\operatorname{artanh}\beta-1\right].
$$

## Implementation comparison

In `_joint_modes`, upstream observation swaps the launch planes
and negates both axial factors while preserving the passive propagation
factor. This changes the longitudinal projection and phase together.
The incident and reflected waves enter the initial primitive only for
upstream observation. They enter the subtracted final primitive exactly
when the electron exits on the observed side. These are the reflected
path rules above. The oblique vacuum return in `test_upstream_return_vacuum_kink`
uses the same p convention since the upstream direction crossed with
the s vector has positive transverse projection.

In `_joint_face_spectrum`, the mapped Gauss weights sum to one in polar
cosine and the uniform azimuth weights sum to $2\pi$. The code squares
each polarization separately, sums and integrates over solid angle.
`_joint_face_energy` applies a trapezoid rule to the energy-weighted
density over the full band. It returns downstream then upstream. The independent stack test
instead uses $\sin\theta\,d\theta$ and Gaussian energy nodes. Its 0.5%
comparison tolerance is a numerical study allowance. Refinement on one
trajectory cannot guarantee that accuracy for arbitrary passages.

**Verdict.** Rederived for propagating vacuum modes under the downstream
model assumptions. No tabulated values or hardware parity enter the
derivation. The two energies alone do not close the passage budget.

## Hemisphere comparison with a finite rim

Replay the [six constant-index crossings](cherenkov-disk-feedback.md#six-crossings-at-constant-index)
from job 25654 with the command below. The `hemispheres` report keeps
downstream and upstream columns separate from the two detector windows.

```bash
pixi run --locked python -m checks.cherenkov_rectangle_692 \
  --constant-logs slurm-25654_[1-6].out
```

The two solvers use the same seed-11 paths, two clock cells per row,
1 µm thickness, lossless index 1.46 and 33 energies over 1.5–3 eV.
The film extends laterally to infinity. The [Maxwell disk](cherenkov-bent-disk.md)
has radius 2 µm. Its two hemispheres include light from the rim.
`_joint_face_spectrum` retains the film integrand in photons/eV before
multiplication by photon energy. Divide the logged disk energy density
in eV/eV by each node energy in eV before integrating photon yield.
Neither calculation applies detector acceptance or response here.

The yield columns give millionths of a photon per incident electron.
The uncertainties are standard errors across six histories, paired
before differencing. Percentages divide the mean difference by the
disk mean for that hemisphere.

| Hemisphere | Disk mean ± SEM | Film minus disk ± SEM | Photon difference | Energy difference |
| --- | ---: | ---: | ---: | ---: |
| Downstream | 2723.84 ± 1.69 | −52.88 ± 0.20 | −1.941% | −1.920% |
| Upstream | 300.44 ± 3.50 | −182.99 ± 2.79 | −60.906% | −59.416% |

The largest sampled spectral differences occurred at 1.828125 eV,
−3.474% downstream on primary 2 and −76.932% upstream on primary 4.
Doubling the polar and azimuthal orders from 32 × 12 to 64 × 24
changed each film spectral value by less than 0.000032%. On the 17
shared energies the combined disk refinement changed individual
spectra by at most 0.331% and the two mean photon yields by less
than 0.010%. Changing from 17 to 33 energies moved the two mean
photon differences by less than 0.028 percentage points.

The mean disk energy was 0.00691402 eV. Both film faces together gave
0.00641409 eV (−7.231%). Including the film's [guided branches](cherenkov-guided-spectrum.md)
once added 0.00050139 eV at 24 azimuths. The residual was
+0.00000145 ± 0.00000005 eV (+0.021%, compared with +0.027% at
17 energies). This agreement in total energy gives no prescription
for assigning guided power to a vacuum direction. Adding it to the
disk would count the same channel twice. The [continuum ceiling](cherenkov-disk-feedback.md)
still supplies the feedback screen.

These data support the sampled downstream comparison only. They rule
out using the film's backward hemisphere as the disk's backward output.
They give no error bound for a rectangular rim or unseen trajectories.

## Independent check of the downstream photon spectrum

Let $I_j$ denote the path integral of the unit reciprocal field in
polarization $j$, in units of length. With the Fourier transform
$\int dt\,e^{i\omega t}$, [Chi et al., Eq. (2)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11882952/)
gives the far-field modulus $\mu_0 e\omega\lvert I_j\rvert/(4\pi R)$
at radius $R$. Integrating the vacuum Poynting vector in time gives
$R^2/(\pi Z_0)$ times the squared modulus per positive angular frequency
and solid angle, where $Z_0=\mu_0 c$. With photon energy $E=\hbar\omega$,
divide by $E$ for photon number and use $d\omega=dE/\hbar$. This yields

$$
\frac{d^2N_j}{dE\,d\Omega}
=\frac{\alpha k^2}{4\pi^2 E}\lvert I_j\rvert^2=\lvert A_j\rvert^2.
$$

For $w=\cos\theta$ on the outgoing hemisphere,
$d\Omega=\sin\theta\,d\theta\,d\varphi$ gives

$$
\frac{dN_{\rm down}}{dE} =
\int_0^{2\pi}d\varphi\int_0^1dw\,
\left(\lvert A_s\rvert^2+\lvert A_p\rvert^2\right).
$$

A constant unit angular density integrates to $2\pi$. An additional
projection cosine would halve that value. Independent energies return
one photon density per eV per passage at each node. Only the subsequent
band energy integral multiplies by $E\,dE$. Uniform vacuum motion gives
zero at every direction because the two exterior legs cancel the
intervening track amplitude.

At `ee08c4a93`, `_joint_downstream_spectrum` sums the squared moduli
over the last axis of `_joint_modes` and applies 64 mapped Gauss nodes
in $w$ and 24 uniform azimuths. The weights sum to $2\pi$. On CPU the
normal vacuum reversal at $\beta=0.8$ halfway through a 1 µm slab gave
$0.00193902030$, $0.00129268020$ and $0.00096951015$ photons/eV at
1.5, 2.25 and 3 eV. The largest relative difference from the analytic
reversal spectrum above was $3.2\times10^{-15}$ or less. Uniform motion
at the same speed gave less than $7\times10^{-33}$ photons/eV.

For $B$ energies and $K$ directions the field shape is $(B,K,2)$.
The energy axis broadcasts against directions. A constant permittivity
shares a single row of optical coefficients, while dispersive media
use one row per energy. A NumPy proxy exercised the larger batch sizes
used on CUDA at 11 energies over 1.5–3 eV. For constant, dispersive
and weakly absorbing media, the hemisphere and 1 µm window spectra
agreed with individual CPU calls within $9\times10^{-16}$ relative.
This tests array indexing and reduction order only.

**Verdict.** Rederived for the downstream photon density on the
propagating hemisphere. The CPU comparison establishes neither CUDA
hardware parity nor an accuracy bound for arbitrary paths.
