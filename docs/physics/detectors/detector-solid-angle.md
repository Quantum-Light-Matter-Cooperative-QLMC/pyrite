# Detector solid-angle integration

The line energy `E_res = ħc·(v·g)/(1 − v·n̂)` depends on the observation direction `n̂`. A real detector subtends a finite solid angle, so different parts of its face see slightly different line energies and intensities. This page describes how that finite acceptance is represented.

## Scalar acceptance geometry

`Detector.acceptance` accepts an immutable `AngularAcceptance`,
`SensorAcceptance` or `SlitAcceptance`. All resolve to the existing polar-span and solid-angle
case fields; no acceptance-description metadata enters checkpoint identity.

### Centred spherical patch

Let $\theta$ be the central polar angle, $\Delta\theta$ the full polar span,
and $\Delta\phi$ the full azimuthal span (radians). Integrating the unit-sphere
area element gives

$$
\Omega=\int_{\phi_0-\Delta\phi/2}^{\phi_0+\Delta\phi/2}
\int_{\theta-\Delta\theta/2}^{\theta+\Delta\theta/2}
\sin\vartheta\,d\vartheta\,d\phi
=2\Delta\phi\sin\theta\sin(\Delta\theta/2).
$$

Any two of `polar_deg`, `azimuthal_deg`, and `solid_angle_sr` determine the
third at the detector's observation angle:

$$
\Delta\phi=\frac{\Omega}{2\sin\theta\sin(\Delta\theta/2)},
\qquad
\Delta\theta=2\arcsin\frac{\Omega}{2\Delta\phi\sin\theta}.
$$

Require $0<\Delta\theta\le2\min(\theta,\pi-\theta)$ and
$0<\Delta\phi\le2\pi$. These bounds make positive centred patches at either
pole impossible, and can make a requested solid angle unreachable. For small
spans, $\Omega\simeq\Delta\theta\Delta\phi\sin\theta$. The API accepts spans
in degrees and converts to radians for calculation.
Validation: `detector-angular-acceptance`; [independent derivation](../../validation/detectors/detector-angular-acceptance.md).

### Source-facing rectangle

For a point source a distance $d$ along the normal through a rectangle's
centre, with full width $w$ and height $h$, integrate projected area:

$$
\Omega=\int_{-w/2}^{w/2}\int_{-h/2}^{h/2}
\frac{d\,dy\,dx}{(d^2+x^2+y^2)^{3/2}}
=4\arctan\frac{wh}{2d\sqrt{4d^2+w^2+h^2}}.
$$

This is the centred special case of the four-corner expression in
[PNNL-19616, §2.3.2a, p. 9](https://digital.library.unt.edu/ark:/67531/metadc829646/m2/1/high_res_d/1023130.pdf).
`SensorAcceptance` uses millimetres for all three positive finite lengths.
Height runs along the polar tangent and width along the local azimuthal tangent;
the local full opening angles are

$$
\Delta\theta=2\arctan\frac{h}{2d},\qquad
\Delta\phi_{\rm local}=2\arctan\frac{w}{2d}.
$$

These are local meridional openings, not the longitude bounds of the angular
patch. In the small-sensor limit, $\Omega\simeq wh/d^2$,
$\Delta\theta\simeq h/d$, and $\Delta\phi_{\rm local}\simeq w/d$.
Validation: `detector-sensor-acceptance`; [independent derivation](../../validation/detectors/detector-sensor-acceptance.md).

### Slit acceptance

`SlitAcceptance(distance_mm, width_mm, length_mm, roll_deg)` is a
source-facing rectangle with a narrow opening $w$ and a long axis $\ell$
($w>\ell$ is allowed), at radial distance $L$. The roll $\psi$ is measured
from the length axis to the local azimuthal tangent, so $\psi=0$ puts the
narrow width along the polar direction (dispersion across the polar gradient)
and $\psi=90^\circ$ along the azimuthal tangent. Rolling the slit about the line
of sight preserves every distance from the source, so the projected-area
integral of the previous section is unchanged:

$$
\Omega=4\arctan\frac{w\ell}{2L\sqrt{4L^2+w^2+\ell^2}},
$$

independent of $\psi$. With polar tangent $y$ and azimuthal tangent $x$, the
corners of the rolled rectangle are $\pm\tfrac{\ell}{2}(\cos\psi,\sin\psi)
\pm\tfrac{w}{2}(-\sin\psi,\cos\psi)$, whose full projected extents are

$$
h=w|\cos\psi|+\ell|\sin\psi|\ \text{(polar)},\qquad
b=\ell|\cos\psi|+w|\sin\psi|\ \text{(azimuthal)}.
$$

The resolved spans are the opening angles of those extents,
$\Delta\theta=2\arctan[h/(2L)]$ and $\Delta\phi_{\rm local}=2\arctan[b/(2L)]$,
the same local meridional convention as `SensorAcceptance`. Hence $\psi=0$
equals `SensorAcceptance(height=w, width=\ell)`, $\psi=90^\circ$ equals
`SensorAcceptance(height=\ell, width=w)`, and $\psi$ and $180^\circ-\psi$
resolve identically. The input roll is folded into $[0^\circ,180^\circ)$; the default is $\psi=90^\circ$ (long axis polar). For
a small slit, $\Omega\simeq w\ell/L^2$, $\Delta\theta\simeq h/L$ and
$\Delta\phi_{\rm local}\simeq b/L$.

Omissions: a point source on the slit normal, a flat slit (no line curvature),
and no source size, diffraction or grating coupling. Scoring still uses the
central direction times $\Omega$. For $0<\psi<90^\circ$ the polar
distribution across the slit is trapezoidal, but the aperture broadening of
`aperture_fwhm_eV` treats the polar span as uniform, so it is exact only at
$\psi=0^\circ$ and $90^\circ$.
Validation: `detector-slit-acceptance`; [independent derivation](../../validation/detectors/detector-slit-acceptance.md).

The legacy `PlanarDetector.scalar_detector()` projection keeps its corner-based
polar span and $wh|\hat{n}\cdot\hat{r}|/d^2$ solid-angle approximation. Its
arbitrary pose and corner convention differ from `SensorAcceptance`; replacing
that projection would change established numerical output and checkpoint
identity. This API addition leaves it unchanged. Physical face scoring already
uses its own rectangle/ray geometry.

### Resolved entrance slit

For a physical slit, the default source is the target reference point. Each
pixel-centre ray crosses a finite plate with a rectangular opening.
Subtracting the chord through the clear box from the chord through the
outer plate counts only the material in the jaws and ends. A ray can
enter through the opening and leave through a jaw. Rays missing the whole
plate are clear, so choose an outer size that covers the field of interest.
Place the entire slit before the scoring plane and forward of the source
along either the plane normal or the line of sight to its centre. The latter
accommodates a grazing pupil. The source must be upstream of the entrance face.
The [slit derivation](../../validation/detectors/slit-aperture-transmission.md)
gives the limiting cases and the edge convention.

Each pixel contributes its angular-tile spectrum times its solid angle
and primary transmission. Summing these contributions across local x
preserves the spread of line energies within each row. Variation along
local y can then move the peak between rows of the
[dispersed image](../../guides/flat-field-spectrometer.md#resolve-the-entrance-slit-by-row).
The slit width can admit different emission angles even for a point source.

With [`SlitSampling`](../../reference/python-api/config.md#experimental-finite-source-slit-sampling),
each source node has a separate direction, solid angle and material chord
to the **same** physical pixel. An electron at transverse beam coordinates
$(u,v)$ reaches normal depth $h$ on a flat slab of inward normal
$\mathbf n$ at lab $z=(h-n_xu-n_yv)/n_z$. Integrate the resulting
attenuated pixel spectra over the spot and depth. A fixed-direction
opening probability answers a different question. For example, a pixel
immediately behind the opening samples a spread of directions even when
the source has almost no effect on which rays reach it through the jaws.

The approximation requires a collimated beam, negligible sample-edge
clipping and an escaped spectrum independent of emission position.
Refine the source quadrature near narrow jaw edges. The
[independent derivation](../../validation/detectors/slit-finite-source-kernel.md)
gives the probability integral, split rule and convergence limits.

Validation: `slit-aperture-transmission`, `slit-finite-source-kernel`,
[pixel angular interpolation](../../validation/detectors/pixel-angular-interpolation.md).

## Single-angle treatment

The spectrum is computed at one `n̂` (from `montecarlo.tilted_geometry`). The finite detector enters through two separate approximations:

1. **Flux.** The per-steradian intensity is multiplied by a flat solid angle: `results.store_result` records `scale = domega_sr · PER_NA`, and `Detector.score()` applies it at read time. This assumes `d²N/dE dΩ` is constant across the face. The acceptance lives on `Detector` and is lowered to the scalar case keys, so the stored one-detector record is unchanged.
2. **Line width.** An analytic, polar-only, symmetric Gaussian (`montecarlo.aperture_fwhm_eV`, from the detector polar span Δθ) is added in quadrature with the EDS resolution and applied via `convolve_detector`.

This evaluates the spectrum at a single θ_obs and treats Δθ_obs as Gaussian line broadening. It is accurate for small acceptances such as the Timepix (Δθ ≈ 1.76°, Ω ≈ 9.5×10⁻⁴ sr).

## Face integration

The flat detector face is tiled with directions `n̂_i`, and the spectrum is integrated with solid-angle weights, `Σ_i dΩ_i · spec(n̂_i)`. The weights follow

`dΩ_i = dA_i cos ψ_i / r_i²`

(inverse-square plus obliquity, with ψ_i measured from the chip normal, the central line of sight) and are rescaled so that `Σ_i dΩ_i = Ω`, conserving the detector's total solid angle.

The result is the Ω-integrated line spectrum, already multiplied by Ω. It has different units from the per-steradian single-angle spectrum, which is the form the checkpoint workflow retains (flat-Ω flux scaling and analytic aperture broadening).

### Geometry

- An `n_side × n_side` grid lies on the flat rectangular chip at distance d, facing the source, in the lab frame (`montecarlo.detector_directions`). It supplies per-cell directions and solid-angle weights.
- One grid axis spreads in the scattering plane (the polar, Δθ direction) and the other out of plane (azimuth).
- Each direction is mapped into the sample frame through the same tilt rotation as the single `n̂`.
- `n_side = 1` returns the single central direction with weight Ω, reproducing the single-angle spectrum × Ω to machine precision.

### Per-direction quantities

These are recomputed for every direction in the grid:

- the polarization pair `e_s`/`e_p`
- `denom = 1 − v·n̂` and `E_res`
- the sinc width `a_width`
- the photon kinematics `k = ω n̂`, `k + g`, and the detuning
- the `T_abs` escape branch (the sign of `n̂_z` selects the exit face)

### Behavior

A shift of the peak can differ in both size and sign from a shift of the
centroid. The peak tracks the strongest bin, while the centroid includes
the asymmetric tails. Face integration accounts for the changing resonance
energy and intensity across the chip in a single weighted sum.

For example, `checks/detector_solid_angle_check.py` scored the same 300 HOPG
tracks (25 keV, seed 7, uncoupled radiative scoring, observation angle 119°)
along the central ray and on a 5×5 grid. The CPU run at `bed1756409bf` used
1 eV bins from 700 through 1199 eV.

- On the 20 mm chip at 30 mm (Δθ ≈ 37°), the peak moved from 962 to 914 eV
  while the centroid rose from 915.4 to 917.8 eV. The span between the
  outermost bins at or above half maximum grew from 7 to 140 eV.
- On the 14 mm Timepix-like chip at 400 mm (Δθ ≈ 2°), the absolute
  centroid shift was 0.061 eV.

These values illustrate one set of tracks and one grid. The
[polar aperture formula](../../validation/detectors/detector-line-broadening.md)
gives a Gaussian width of 112 eV for the wide chip. It estimates one
contribution to the width and places no upper bound on the integrated
line. As the angular span shrinks to zero, the aperture contribution
vanishes and the spectrum per unit solid angle approaches the central ray.

### Cost and conventions

- **Cost.** Work scales as `N_dir ×` the per-reflection sinc² matmul, which is the device hot loop. The GPU path runs serially in one CUDA context, so a 5×5 grid costs about 25× per line case. Directions are looped rather than broadcast along an `n̂` axis to keep memory flat.
- **Unit convention.** Because the integrated `spec` already includes Ω, the flat `domega_sr` in `results.store_result`'s `scale` and the `aperture_fwhm_eV` term in `fwhm` must be dropped for integrated records (the EDS-resolution term stays). The `scale`/`fwhm` fields are consumed by `detected_background`, `summary_table`, `cxr_metrics`, `best_azimuth`/`selection_score`, and the Timepix/EagleXO forward models, and bremsstrahlung (single-`n̂`, flat-Ω) shares the scale field. Integrated and single-angle records therefore need an `integrated` flag that every consumer branches on.
- **Frames.** The chip tiling is defined in the lab frame while per-direction physics is evaluated in the sample frame. The chip's in-plane roll relative to the scattering plane must be carried through the rotation, or the asymmetry is biased.
- **Bremsstrahlung.** Bremsstrahlung emission is isotropic (1/4π) and depends on `n̂` only through `T_abs`. It is kept at a single `n̂`; in the wide, grazing regime `L_esc ∝ 1/n̂_z` varies across the face and this is an additional approximation.

### Applicability

`n_side = 1` is the exact, fast default. Face integration matters for wide detectors (Δθ ≈ 12–17°), where the lineshape is visibly asymmetric and the intensity gradient across the face is significant. For the Timepix the shift and asymmetry are sub-percent and the single-angle treatment suffices.
