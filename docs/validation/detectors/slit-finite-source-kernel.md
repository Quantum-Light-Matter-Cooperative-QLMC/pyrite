# Slit transmission from a finite source

The claim `slit-finite-source-kernel` covers two integrations of the same
normalized source. One asks which emission positions send a given direction
through the clear opening. The other asks how much flux reaches each physical
pixel. Use the second for spectra. The first is an independent geometric
diagnostic and excludes photons that miss the entire plate.

## Source and assumptions

Assume a straight collimated beam along lab $+z$, a planar entrance face
through the origin with inward unit normal $\mathbf n$, $n_z>0$, and
separable escaped yield

$$
\frac{d^5N}{du\,dv\,dh\,dE\,d\Omega}
\simeq S(u,v,h)\,I(\hat{\mathbf k},E).
$$

Here $S$ is the probability density per unit beam area and normal depth,
integrating to one with respect to $du\,dv\,dh$. $I$ is the escaped photon
spectrum per incident electron, eV and sr. Lengths below are in mm. For beam
offsets $(u,v)$ and normal depth $h$, solve $\mathbf n\cdot\mathbf s=h$ along
the beam to obtain

$$
\mathbf s =
\left(u,v,\frac{h-n_xu-n_yv}{n_z}\right).
$$

No additional area projection multiplies the normalized incident beam.
Gaussian widths are FWHM, so $\sigma=w_{\rm FWHM}/\sqrt{8\ln 2}$.
The uniform option uses full widths. Set $h=0$ for surface emission or
integrate uniformly over a declared depth. This approximation assumes the
illuminated paths fit the sample. It omits electron deflection and lateral
spread as sources of position variation. Do not assume uniform escaped
yield through a thick absorbing target or apply a second attenuation factor
for escape already included in $I$.

## Fixed direction

For a slit centred at $\mathbf c$ with downstream normal $\mathbf N$,
thickness $t$, tangent $\mathbf e_j$ and clear half-width $a_j$, define

$$
p_j=\frac{\mathbf e_j\cdot\hat{\mathbf k}}
           {\mathbf N\cdot\hat{\mathbf k}},\qquad
q_j=(\mathbf e_j-p_j\mathbf N)\cdot(\mathbf s-\mathbf c).
$$

Require $\mathbf N\cdot\hat{\mathbf k}>0$ and
$\mathbf N\cdot(\mathbf s-\mathbf c)\le -t/2$. The two faces are hit at
$q_j\pm p_jt/2$. Convexity gives the clear condition
$|q_j|\le A_j=a_j-|p_j|t/2$ on both axes. A negative $A_j$ closes the slit.

At fixed depth these are linear inequalities in $(u,v)$. For independent
projected coordinates, upstream sources and offsets $b_j$ the clear fraction
is the product of CDF differences

$$
T(h)=\prod_{j=1}^2
\left[F_j(A_j-b_j)-F_j(-A_j-b_j)\right].
$$

For a Gaussian $F(x)=\Phi(x/\sigma)$, and for a uniform width $w_s$ it is
$\operatorname{clip}(1/2+x/w_s,0,1)$. In the zero-spot limit recover the
rectangular indicator away from the lips. The point rule includes the lips,
using the material chord's transverse tolerance for projection roundoff.
Continuous transverse spots use the physical opening without padding.
For a symmetric shrinking spot centred on one straight lip, the fraction
tends to one half while a point exactly on that lip is clear.
As $A_j\to0^+$ the single-axis fraction divided by $2A_j$ approaches the
density at $-b_j$ wherever continuous.

Roll and tilt can correlate the projected coordinates. The implementation
conditions on $u$, intersects the allowed $v$ intervals and integrates the
conditional mass, splitting at boundary crossings. It integrates each linear
piece exactly for a uniform spot and uses one-dimensional quadrature for a
Gaussian, omitting tails beyond $12\sigma$ in each coordinate. It averages
the joint probability over depth last. Multiplying two depth-averaged
marginals loses their common depth.

## Fixed detector pixel

For an emission node $\mathbf s_i$ with normalized probability $w_i$, a pixel
of area $A_p$ centred at $\mathbf P_p$ and detector normal $\mathbf N_D$,
use projected area and the [material chord](slit-aperture-transmission.md).

$$
\begin{aligned}
\mathbf r_{ip}&=\mathbf P_p-\mathbf s_i,\qquad
\hat{\mathbf k}_{ip}=\mathbf r_{ip}/|\mathbf r_{ip}|,\\
\Omega_{ip}&\simeq A_p\frac{\mathbf N_D\cdot\hat{\mathbf k}_{ip}}
                              {|\mathbf r_{ip}|^2},\\
F_p(E)&=\sum_i w_i\Omega_{ip}I(\hat{\mathbf k}_{i,q(p)},E)
 \exp\!\left[-\sum_j\mu_j(E)\ell_{ipj}\right].
\end{aligned}
$$

The directional runner evaluates a representative ray for each angular
tile $q(p)$ at each origin. The chord and solid angle use the actual
centre ray. Translate the detector and all plates together by
$-\mathbf s_i$ to reuse the point-source geometry. Positive detector
obliquity is required. The attenuation coefficients have units of inverse
mm. Each row sum of $F_p$ has units of photons per incident electron per eV.
The special case $\mathbf s_1=0$, $w_1=1$ recovers point-source scoring.
A pixel and source on parallel planes at $D$ and zero give slit intercept
$(1-L/D)\mathbf s_\perp+(L/D)\mathbf P_\perp$ at distance $L$. As $L$ tends
to $D$, the source changes the sampled directions while the intercept
tends to the fixed pixel. Multiplying by the fixed-direction fraction
would apply a second aperture.

## Resolving edges

Plain Gauss–Hermite nodes can miss a narrow opening. For a selected pixel,
write the source as $\mathbf s(q)=\mathbf a+\mathbf bq$ while varying one
beam coordinate at mid-depth. Use coordinates relative to a slit face,
with the subscript $N$ denoting the normal component. The crossing of an
edge $e$ on transverse axis $j$ satisfies

$$
P_N(s_j-e)-s_N(P_j-e)=0.
$$

This is linear in $q$. The code uses the axis of greatest projected
variation for each edge. On a split axis, integrate each interval $[l,r]$
in CDF space with Gauss–Legendre nodes, inverse-transforming the nodes and
preserving interval mass $F(r)-F(l)$. The split is exact for clear-opening
boundaries whose inequalities each depend on one beam coordinate. Other
pixels, correlated axes, finite depth, outer edges and partial jaw chords
still require convergence checks. Neither weights nor spectra are
renormalized after clipping.

## Independent verification

- Clipping synthetic uniform squares by the projected half-planes and
  computing polygon areas agreed to $2.3\times10^{-16}$ absolute probability.
  An independent boundary integral of the Gaussian density over clipped
  polygons agreed to $8\times10^{-15}$. Each comparison included 256
  geometries with the upstream condition.
- Direct intersections checked 1,214 synthetic lip coordinates within
  $8\times10^{-16}$ mm. Coincident lips are merged at floating-point precision.
- For 306 synthetic rays at six slit rolls, the point rule and material
  chords agreed with the two-face test. These included entrance and exit
  lips, rays touching opposite lips, and perturbations of $10^{-9}$ mm.
- For a centred pixel at 10 mm, an opaque 0.1 mm thick slit at 5 mm with
  0.01 mm gap and a Gaussian of 0.1 mm rms width in the narrow direction,
  the admissible offsets satisfy $|u|\le0.01/1.01$ mm. Direct integration of
  the projected area gives transmission $0.07888138$ in the negligible
  vertical-width limit. Unsplit orders five and six give about $0.533$ and
  zero. Orders five, six and twelve per split interval recover accepted flux
  to floating-point precision. The maximum relative error of the normalized
  transmission was $5.3\times10^{-6}$ from the unfiltered denominator.
- A separate two-node test checks a half-thickness material chord, different
  spectra at the two origins and an opaque energy. Observation tests reopen
  the weights, material paths, tile directions, spectra and acquired counts.

The [ledger](../ledger-detector-forward-models.md#slit-finite-source-kernel)
lists the regression anchors. Verification covers the separable operator.
Hardware calibration and the adequacy of any specific escaped-source model
require independent data.
