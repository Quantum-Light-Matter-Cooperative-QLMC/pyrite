# `bremslib-angular-model`

## Scope and independence

Validation: `bremslib-angular-model`. Fresh-context validation on 2026-09-22. The independent expression below was derived from the ledgered source, quantity, units, assumptions, and limiting cases before the implementation bodies were inspected. This validates PyRITE's interpolation and directional track-length estimator against the BremsLib definitions; it does not establish experimental accuracy or authorize human `signed-off` status.

## Source quantity

Poškus, *Atomic Data and Nuclear Data Tables* **166** (2025) 101734 and the BremsLib v2.0.8 manual define the scaled single- and double-differential cross sections

$$
\chi(T,x)=\frac{k}{Z^2}\frac{d\sigma}{dk},\qquad
D(T,x,\theta)=\frac{k}{Z^2}\frac{d^2\sigma}{dk\,d\Omega},
\qquad x=\frac{k}{T}.
$$

For an unpolarized beam incident on an unoriented target, the distribution is azimuth-independent. Its solid-angle integral is therefore

$$
I[D]=2\pi\int_0^\pi D(\theta)\sin\theta\,d\theta.
$$

Define the normalized shape $S=D/I[D]$. The physical cross sections are

$$
\frac{d^2\sigma}{dk\,d\Omega}
=\frac{Z^2}{k}\chi(T,x)S(T,x,\theta),\qquad
\frac{d\sigma}{dk}=\frac{Z^2}{k}\chi(T,x),
$$

and hence

$$
\int d\Omega\,\frac{d^2\sigma}{dk\,d\Omega}=\frac{d\sigma}{dk}.
$$

## Piecewise-linear normalization

On one angular interval write $D(\theta)=a+b\theta$. Its exact contribution is

$$
2\pi\left[
-a\cos\theta+b\left(\sin\theta-\theta\cos\theta\right)
\right]_{\theta_0}^{\theta_1}.
$$

Summing this expression over the staged angular grid gives the normalization used for each node. Division by that integral makes every staged shape have unit solid-angle integral under the same piecewise-linear representation.

The incident-energy refinement constructs a geometric shape interpolant and renormalizes it before multiplying by the correspondingly interpolated $\chi$. Original normalized $(\chi,S)$ nodes are retained unchanged; raw vendor DDCS values are deliberately rescaled to close against their parent SDCS. Runtime interpolation is linear in $\theta$, $x=k/T$, and locally in $\ln T$ on the refined grid. Because DDCS and SDCS use identical linear weights at runtime, the solid-angle integral commutes with both the $x$ and $\ln T$ interpolation. Normalization therefore holds at off-grid $(T,k)$, not only at library nodes.

For the vendor's last ratio $x_{\rm top}<1$, both DDCS and SDCS hold their top node through $x=1$ and vanish for $x>1$. The shared rule preserves angular closure at the kinematic tip.

## Segment estimator, conventions, and units

For segment direction $\hat{\mathbf v}_s$ and detector direction $\hat{\mathbf n}$,

$$
\cos\theta_s=\hat{\mathbf v}_s\cdot\hat{\mathbf n}.
$$

The attenuated track-length estimator is

$$
\frac{d^2N}{dE\,d\Omega}
=\frac{1}{N_e}\sum_{s,Z} n_Z L_s
\frac{Z^2}{k}\chi(T_s,k/T_s)S(T_s,k/T_s,\theta_s)
\exp[-\tau_s(k)].
$$

The stored scaled cross section is in mb or mb/sr, so multiplication by $10^{-27}$ converts it to cm$^2$ or cm$^2$/sr. Division by photon energy in eV gives cm$^2$/eV or cm$^2$/(eV sr). With number density in cm$^{-3}$ and segment length in cm, the estimator returns photons/(eV sr incident electron).

The implementation's directional path temporarily multiplies the DDCS by $4\pi$ and then applies the reducer's common $1/(4\pi)$ factor. Those factors cancel exactly. Integrating the directional result over $4\pi$ therefore recovers the SDCS estimator.

## Source-to-code comparison

`prepare_bremslib_table` applies the exact piecewise-linear solid-angle integral, normalizes each shape, refines incident energy, and rebuilds DDCS from the interpolated SDCS and normalized shape. `bremslib_segment_state` uses $\arccos(\operatorname{clip}(\hat{\mathbf v}\cdot\hat{\mathbf n},-1,1))$ and linear angular interpolation. `evaluate_bremslib` applies the common $x$ and incident-energy interpolation, the $10^{-27}Z^2/k$ conversion, and the physical support $0<k\le T$. The FP32 portable reducer in `mc_brem_spectrum` requests the cells in millibarn (`unit_cm2`) and folds $10^{-27}$ into the row weight, because backward cells near a 30 MeV tip (about $10^{-42}$ cm²/eV/sr in carbon) lie below the FP32 normal range in cm² (#979); binary64 keeps cm² unchanged. Every other FP32 caller uses the same millibarn cells (#1019). Hard-radiative photon angle sampling builds a scale-free angular CDF, and the hard-radiative event scorer forms the unit-free ratio DDCS/SDCS, so neither folds the unit back.

The `angle-f64-v1` numerical policy retains binary64 direction components,
their dot product and inverse cosine before converting the recovered angle
to table precision. Binary32 cosine rounding otherwise maps angles below
approximately $\sqrt{2^{-24}}=0.244$ mrad to zero; the derivative of inverse
cosine diverges at one. The regression
`test_forward_angle_survives_float32_table_staging` checks a 0.1 mrad ray
against the angular interpolant, using binary32 tables without requiring a
GPU. The exactly forward and backward limits remain zero and $\pi$;
interpolation, solid-angle normalization and physical units are unchanged.
The BremsLib model identity advances because directional scores can change.
This is a numerical correction within the existing derivation, not new
independent physics validation. The later `fp32-cell-mb-v1` suffix (#1019)
records the millibarn FP32 cells above. Default CUDA FP32 hard-photon angle
sampling changes at the rounding level; binary64 output is unchanged.
The `fp64-segment-sum-v1` suffix (#1305, also on `BREMSSTRAHLUNG_MODEL`)
records that the fused CUDA reducers sum their FP32 cells in FP64 (per
thread, shared tree and output spectrum). FP32 sums made the continuum depend
on how segments were split between calls: retained and streamed adaptive
scoring of hopg 300 keV/20M differed by 2.4e-5 of peak. Binary64 output is
unchanged.
The `cpu-fused-f64-v1` suffix (#1429) records that covered float64 CPU
scoring runs through the fused Numba reducer `spectrum._brem_cpu_fused`. Its
cells repeat the portable expressions; only the summation order changes
(sequential per photon bin over rows, per row over photon bins), so default
CPU BremsLib output moves by at most a few ulps (4.5 eps observed on the
synthetic-table agreement tests, which assert 1e-12 relative). FP32 CUDA output
is unchanged.
The `cuda-fused-algebra-v1` suffix (#1633, #1636) records that the FP64 CUDA
fused scorers rearrange each cell's algebra. They hoist the row invariants
(`T`, `1/T`, `s²`, the track factor), cut off at the exact test `k > T`, fold
4π into the per-node scale and evaluate the dielectric factor as `k²/(k²+s²)`,
sharing one division with the escape factor. The cells model the same physics;
default CUDA BremsLib output moves by rounding only (6e-16 relative on the
frozen W 1 MeV case; see `docs/repo-design/compute/bremslib-precision-profile.md`).
CPU output is unchanged.
The `cuda-fp32-shallow-escape-v1` identity suffix (#1634) applies to the
default fused scorer on CUDA and ROCm. Both evaluate escape in FP32 at
admitted shallow photon nodes. The admission bound caps the relative change
in the escape factor at 1e-5. See the [validation record](fp32-escape-depth-admission.md)
for the bound and backend qualification.

`mc_brem_spectrum` evaluates the angle per segment, preserves EEDL as the warned isotropic fallback for a missing element table or uncovered incident energy, applies attenuation, and divides by the incident-electron count. The portable path and the fused CUDA mirror use the same staged rows, interpolation fractions, tip rule, unit conversion, fallback state, and $4\pi$ cancellation. This derivation is a static source-to-code comparison. Separately, the hardware-gated CUDA comparison passed on an RTX 5080 on 2026-09-22; the full neighboring CUDA spectrum regression file passed (7 tests, SLURM job 1796).

No divergent factor, sign, exponent, unit, interpolation order, angle convention, limiting case, or fallback scope was found.

## Evidence and verdict

The focused CPU/table anchors cover node and off-grid normalization, angular averaging, forward peaking, tip support, warned fallback, chunk invariance, loader resolution, and vendor-oracle comparison. The CUDA-gated anchor compares the fused directional reducer with the portable CUDA path on the same synthetic table.

- **Filters:** units pass; limits pass; signs and conventions pass.
- **Re-derivation:** matches.
- **Verdict:** `rederived`.
- **Human sign-off:** pending.

## Silicon forward cone (#2098)

Starting from the BremsLib scaling in the ledger, let $T$ be kinetic energy
in eV and $x=k/T$. For Si at 250, 300, 850 and 1000 keV the lower limits
for a 10 keV photon floor are respectively $1/25$, $1/30$, $1/85$ and
$1/100$. With scaled SDCS $\chi$ in mb and scaled DDCS $D$ in mb/sr,
define at each node

$$
I[D]=2\pi\int_0^\pi D(\theta)\sin\theta\,d\theta,\qquad
S=D/I[D],\qquad B=\chi S .
$$

For an affine angular panel $D=a+b\theta$ the primitive before the
azimuthal factor is $b\sin\theta-D\cos\theta$. Geometric refinement of
the shape requires a fresh normalization. After that, any common linear
blend of $B$ and $\chi$ in $x$ and $\ln T$ preserves $I[B]=\chi$ by
linearity. The interpolated conditional density is therefore the ratio
of the blended quantities. Holding the final scaled values through
$x=1$ still leaves a factor $1/k$ in the cross section.

Let $\alpha$ be the tilt of the local electron relative to the incident
axis. In a cone of half-angle $\delta=30^\circ$ about that axis, a ray at
polar angle $\psi$ and azimuth $\phi$ has electron-relative angle

$$
\cos\theta=\cos\alpha\cos\psi+\sin\alpha\sin\psi\cos\phi .
$$

For unpolarized electrons and an unoriented target the accepted fraction
$P$ and source cross section per atom in $\mathrm{cm}^2$ follow directly,

$$
P(T,x,\alpha)=
\int_{\cos\delta}^{1}d(\cos\psi)\int_0^{2\pi}d\phi\,
\frac{B(T,x,\theta)}{\chi(T,x)},\qquad
\sigma_C=10^{-27}\,14^2\int_{10^4/T}^{1}\chi P\,d\ln x .
$$

Here $dk/k=d\ln x$ absorbs the energy scale. The directional density
before integration is in $\mathrm{cm}^2/(\mathrm{eV}\,\mathrm{sr})$.
Alignment gives $\theta=\psi$, a full sphere gives $P=1$, and an
isotropic shape gives $(1-\cos\delta)/2=0.0669873$ at every tilt. The
floor leaves zero measure at $T=10$ keV. A single forward ray cannot
supply the cone integral.

### Cone comparison and verdict

The table preparation normalizes the angular panels in radians, then
applies the same electron-electron multiplier to both scaled arrays.
The evaluator interpolates each incident bracket with its own top knot
and converts kinetic keV to eV. The dot product in the directional
scorer gives the angle above. Its internal $4\pi$ cancels the common
isotropic divisor. The benchmark in `perf/_source_cone.py` instead
integrates in electron coordinates. Its accepted azimuth length is
$2\arccos[(\cos\delta-\cos\alpha\cos\theta)/(\sin\alpha\sin\theta)]$
with saturation to full or empty rings and separate axial limits.
Multiplication by $\sin\theta\,d\theta$ gives the same measure.

For the released Si table (digest prefix `07e5423a92f371ab`), six-point
Gauss–Legendre integration of the FP64 directional evaluator on each
angular panel gave these aligned fractions. Across the same twelve
points the full-sphere integral differed from the SDCS by at most
$3.2\times10^{-15}$ relative.

| Kinetic energy (keV) | 10 keV | Half kinetic energy | Endpoint |
| ---: | ---: | ---: | ---: |
| 250 | 0.314705 | 0.317120 | 0.257341 |
| 300 | 0.345534 | 0.364591 | 0.308968 |
| 850 | 0.570831 | 0.690317 | 0.665897 |
| 1000 | 0.611996 | 0.736275 | 0.710971 |

At $20^\circ$ tilt, independent lab quadrature of the same angular
interpolant used Gauss–Legendre nodes in $\cos\psi$ and uniform azimuth.
Doubling the grid from $128\times512$ to $256\times1024$ reduced the
largest relative difference from order-12 ring integration from
$2.1\times10^{-7}$ to $2.9\times10^{-8}$ (rounded up). These are
numerical comparisons within one model. They leave the absolute
accuracy of the screened Si angular law open.

**Verdict for #2098** — `rederived`. Units, limits, signs and angular
normalization agree.
