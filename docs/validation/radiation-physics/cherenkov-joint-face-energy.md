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

In `_joint_slab_field`, upstream observation swaps the launch planes
and negates both axial factors while preserving the passive propagation
factor. This changes the longitudinal projection and phase together.
The incident and reflected waves enter the initial primitive only for
upstream observation. They enter the subtracted final primitive exactly
when the electron exits on the observed side. These are the reflected
path rules above. The oblique vacuum return in `test_upstream_return_vacuum_kink`
uses the same p convention since the upstream direction crossed with
the s vector has positive transverse projection.

In `_joint_face_energy`, the mapped Gauss weights sum to one in polar
cosine and the uniform azimuth weights sum to $2\pi$. The code squares
each polarization separately, sums, integrates over solid angle and
applies a trapezoid rule to the energy-weighted density over the full
band. It returns downstream then upstream. The independent stack test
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
