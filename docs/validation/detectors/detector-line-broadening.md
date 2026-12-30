# `detector-line-broadening`

**Claim.** The EDS polar aperture contributes a nonnegative Gaussian-equivalent width. In [Zhai et al. 2025, supplementary Eq. (14)](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41467-025-66063-6/MediaObjects/41467_2025_66063_MOESM1_ESM.pdf), the polar derivative carries a sign. The width uses its magnitude.

$$
\mathrm{FWHM}_{\Delta\theta_{\rm obs}} =
\frac{2\sqrt{2\ln 2}}{3}
\left|\frac{\partial E_p}{\partial\theta_{\rm obs}}\right| \Delta\theta_{\rm obs}.
$$

**Code.** `src/pyrite/montecarlo/detector.py::aperture_fwhm_eV` (prefactor corrected 2026-07-11). **Anchor.** `tests/detectors/test_response.py`. **Verifier context.** Independent session, separate from the implementation.

## Independent derivation

Write $\theta=\theta_{\rm obs}$ and $\phi=\phi_{\rm obs}$. The second line of Eq. (14) gives

$$
\frac{\partial E_p}{\partial\theta}
=-E_p\,\frac{-v_x\cos\phi\cos\theta-v_y\sin\phi\cos\theta+v_z\sin\theta}
{c-v_x\cos\phi\sin\theta-v_y\sin\phi\sin\theta-v_z\cos\theta}.
$$

For the beam along $z$, $\mathbf v=(0,0,\beta c)$. The azimuthal terms vanish, leaving

$$
\frac{\partial E_p}{\partial\theta}=-\frac{E_p\beta\sin\theta}{1-\beta\cos\theta}.
$$

The energy falls as the observer moves away from the beam. The code's `dE_dth` is the magnitude of this slope for $0\leq\theta\leq\pi$.

**Dispersion cross-check.** In $E_p=\hbar(\mathbf v\cdot\mathbf g)/(1-\beta\cos\theta)$, the numerator is constant for fixed beam and reciprocal vector. Differentiating the denominator gives the same negative slope.

**Prefactor.** Zhai's factor is equivalent to taking $\sigma=\Delta\theta/3$ in the Gaussian FWHM $2\sqrt{2\ln 2}\,\sigma$. This gives the code's factor $2\sqrt{2\ln 2}/3\approx0.7849$. Matching the variance of a uniform span would give $\sigma=\Delta\theta/\sqrt{12}$ and a factor $\sqrt{2\ln 2/3}\approx0.6798$. The adopted convention gives a width about 15% larger. It describes the aperture term alone. A sum of angle-dependent ray spectra can have multiple disjoint intervals above half peak.

## Filters

- **Units and sign.** The output is in eV for energy in eV and angular span in radians. Widths were positive for $0<\theta<\pi$ at $\beta\in\{0.1,0.5,0.9,0.99\}$.
- **Point check.** At $E_p=400$ eV, $\beta=0.55$, $\theta=119^\circ$ and $\Delta\theta=16.6^\circ$, the independent expression and implementation both give 34.5469 eV at relative tolerance $10^{-14}$.
- **Limits.** Width vanishes at zero span or zero speed.
- **Monotonicity.** At fixed $E_p$ and positive span, $\partial_\beta[\beta\sin\theta/(1-\beta\cos\theta)]=\sin\theta/(1-\beta\cos\theta)^2>0$ for $0<\theta<\pi$ and $0\leq\beta<1$. The numerical check at $119^\circ$ covered $10^{-4}<\beta<0.999$.
- **Pinning tests.** Both original `tests/detectors/test_response.py` checks passed.

## Adjudication

The independent reduction and dispersion check agree with the implementation and the published prefactor. The claim remains `rederived`. Human review owns sign-off.

## Fixed-track detector regression

This is a separate numerical check in `checks/detector_solid_angle_check.py`.
It tests the centroid shift and the **outer span of bins at half height**
of a finite chip. Neither quantity is the Gaussian aperture term above.

### Independent full-support reference

Job 28084 on `qlmc-queen` captured the 300 seed-7 HOPG histories at
25 keV and zero tilt from `af267b2ddd63`. All 40,454 electron/flight pairs
are distinct. Each flight contributes one incoherent line per accepted
reflection. Use both signs of (002), the tabulated material factors at
$B=0.8$ Å² and the representative kinetic energy of each flight. The
reference shares these inputs with production. It computes the line
energies, currents, attenuation, shapes and chip average separately.

1. In eV, use the electron energy $E_i=T+mc^2$, momentum times $c$ equal
   to $\mathbf p=\sqrt{T(T+2mc^2)}\,\hat{\mathbf v}$ and lattice transfer
   $\mathbf G=\pm\frac{4\pi\hbar c}{6.711\,\text{Å}}\,\hat{\mathbf z}$.
   For backward rays $\mathbf n$, the escape gradient is
   $\mathbf h=-\hat{\mathbf z}/n_z$. Solve the
   [first-order Snell recoil equation](../radiation-physics/line-recoil-in-medium-root.md)
   with three updates of the tabulated index decrement $\delta$ starting
   in vacuum. Keep the same padded window $600.2 < E_r < 1298.8$ eV.
2. Form $\mathbf K=E_r(\mathbf n+\delta\mathbf h)$ and the three momenta
   $\mathbf p-\mathbf G$, $\mathbf p-\mathbf K$ and
   $\mathbf p-\mathbf G-\mathbf K$. Evaluate the two
   [time orderings and PXR current](../radiation-physics/cbs-amplitude.md#source-and-conventions)
   directly with on-shell intermediate energies. Sum polarizations using
   $\lvert\mathbf n\times\mathbf A\rvert^2$. Use the
   [flight-averaged transmission](../radiation-physics/segment-escape-average.md)
   between the two endpoint depths.
3. Sum every [finite-time line](../radiation-physics/finite-time-lineshape.md)
   $W\sin^2(v)/v^2$, including its wings, on all 500 integer eV nodes from
   700 through 1199. Here $v=a(E-E_r)$, $a$ is the recoil-corrected slope
   in rad/eV, $W$ is the positive line weight and the factor at zero is one.
   Construct the face midpoints separately at 119° and average the rays
   with [projected-area weights](planar-face-solid-angle.md).

Job 28087 matched the 50 individual rays by direction. Its worst error
against production with `node_support_cutoff=None` was $4.0\times10^{-13}$
of the corresponding peak. Extending three index updates to nine changed
the integrated profiles by at most $8.4\times10^{-11}$ of peak. Inputs
and the replay script are in `~/runs/344-validation/ci-28084/` and
`ci-28087/job.sbatch` respectively. The latter writes `direct.npz`.

### Allowance for automatic node support

For the [automatic window](../radiation-physics/node-support-window-tail.md)
a far node has $\lvert v\rvert>100$ and $a\le\pi/4$ on the 1 eV grid.
The exact radius is at least 128 nodes. Every in-band centre therefore
covers at least 125 nodes and takes the full-grid path. All retained
centres lie inside the padded convolution grid.

Let $E_k$ be the nearest node to $E_r$ on the padded 1 eV lattice.
Set $x=E-E_k$, $\epsilon=E_r-E_k$ and $z=\epsilon/x$.
For far nodes $\lvert z\rvert\le1/256$. Multiplying the three tail
moments by $(1-z)^2$ gives $1-4z^3+3z^4$. Since
$2\sin^2(v)=1-\cos(2v)$, the per-unit-weight error is bounded by

$$
\left|\frac{1+2z+3z^2}{2a^2x^2}-\frac{\sin^2(v)}{v^2}\right|
\le \frac{1+4/256^3+3/256^4}{2\cdot100^2}.
$$

For each ray multiply the bound by the sum of weights of all potentially
affected rows. Include $a\le0.786$ with either $E_r<700.01$ or $E_r>1198.99$ eV
to cover rounding at the cutoffs. Average with the same positive face
weights and add the adopted numerical allowance of $10^{-9}$ times the
reference peak. Call the resulting uniform bin bound $b$. For reference
density $F_i$, centroid $C$ and trapezoid weights $w_i$, the error in
the centroid is at most

$$
\frac{b\sum_i w_i |E_i-C|}{\sum_i w_i(F_i-b)}.
$$

| Profile | Centroid (eV) | Bound as fraction of peak | Centroid allowance (eV) | Outer span (eV) | Intervals |
|---|---:|---:|---:|---:|---:|
| Central ray | 915.439895 | 1.916e-6 | 0.003650 | 7 | 2 |
| 20 mm at 30 mm, 5×5 | 917.841594 | 7.520e-6 | 0.004234 | 140 | 6 |
| 14 mm at 400 mm, 5×5 | 915.500562 | 2.614e-6 | 0.003686 | 11 | 1 |

Adding the unrounded central and chip allowances bounds the two signed
shifts by 0.007884 and 0.007335 eV about +2.401699270 and +0.060666574 eV.
The check rounds the shared tolerance up to **0.01 eV**. No bin can
cross half height because the smallest margin is 0.00283 of peak,
larger than $1.5b/\max F$. Check the discrete spans and interval
counts exactly. With a single central direction the shift is zero.

These bounds apply only to this numerical fixture. Seed 8 changed the
small-chip shift to −0.016423 eV. Changing the seed-7 wide grid to 9×9
changed the span to 137 eV. A fixed-track pass cannot establish angular
convergence, transport accuracy or physical calibration.
