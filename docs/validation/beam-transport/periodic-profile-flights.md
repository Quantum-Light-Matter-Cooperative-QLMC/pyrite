# Periodic profiles over finite flights

The internal reference traces a straight unit ray for a requested distance
$D$ in Å. The front repeats along sample x, with pitch $L>0$ and a cell
origin at $\phi$. First fold the starting coordinate to
$u=(x-\phi)\bmod L$. At distance $t\in[0,D]$ the local coordinate is
$u+t d_x$. Since $|d_x|\le 1$, the cells with indices from
$-\lceil D/L\rceil$ through $\lceil D/L\rceil$ cover the entire flight.
The number of cells is independent of the absolute launch coordinate.

When the full distance exceeds the dense array budget, let $b_i$ be
the last distance within $[0,D]$, the footprint and the
[depth band](#depth-bound-on-reachable-periods) for ray $i$.
Use zero for a miss. Every point
that can contribute satisfies $|t d_{x,i}|\le b_i|d_{x,i}|$.
The symmetric period bound can therefore use
$1+\lceil\max_i(b_i|d_{x,i}|)/L\rceil$. The extra period covers
rounding of the projection, division and folded origin for resolved
binary64 cells within the array budget. Only the maximum needs to
return to the host. Using the length inside the footprint would omit
vacuum travel before entry, shifting indices relative to the folded
launch position. At zero transverse speed only the launch cell matters.

Intersect the original ray with any centered rectangular footprint.
Its dimensions convert from mm to Å by multiplication by $10^7$.
Intersect that distance interval with $[0,D]$ before evaluating the
[affine front test](general-profile-navigation.md). This gives finite
endpoints even for a ray parallel to the extrusion axis. A level front
reduces to slab clipping. A visit ending at $D$ can continue in material.
The caller must distinguish truncation from escape.

For a facet starting at $(x_i,z_i)$ in the tiled frame, signed depth
multiplied by the horizontal width is

$$
F(t)=(z_0-z_i)\Delta x-(u-x_i)\Delta z
     +t(d_z\Delta x-d_x\Delta z).
$$

When the two computed products in the slope agree, use $F(0)$ for both
endpoint signs. Clamping the reconstructed horizontal coordinate before
computing the depth can introduce a spurious sign change. An independent
review found a missed chord on a triangular profile with knots $(0,0)$,
$(1,1)$ and $(2,0)$ Å. From $(-7,0,-7)$ along $(1,0,1)/\sqrt{2}$, the ray
first meets the front at $7\sqrt{2}$ Å and follows it to $8\sqrt{2}$ Å.
The regression includes the reflected ray and parallel rays displaced
into vacuum. The angular convention below only handles near ties at launch.

For a launch exactly on the front, the two products
$a=d_z\Delta x$ and $b=d_x\Delta z$ can differ through independent
rounding of the direction and knots. Treat
$|a-b|\le4\epsilon(|a|+|b|)$ as parallel at that launch, where
$\epsilon$ is binary64 machine epsilon. This allows a few rounding steps
in the trigonometric construction and products. It is a numerical
convention with no spatial displacement. The apex regression covers
integer tilts from 5 to 85 degrees and a resolved angular offset of
$10^{-9}$ radians.

For disjoint visits ordered along a ray, let $r_j$ be the physical region
of visit $j$ and $[s_j,e_j)$ its interval. The
[photon first-flight law](photon-scene-navigation.md) gives cumulative
optical depth $T_k=\sum_{j\le k}\mu_{r_j}(e_j-s_j)$ for rates in inverse Å.
Select the first $T_k> -\log(1-U)$ with a single uniform draw $U$.
Gaps contribute zero. Equality continues to the next positive interval.
Channel and element selection use region $r_k$ even on a return visit.
A miss means no interaction within the supplied intervals.

## Independent comparison

The independent clipping derivation agreed with the tiled cell bounds
and found the collinear entry discrepancy above. After the correction,
the original interval and 2,304 forward and 768 reverse probe cases
passed, including displacements on both sides of the surface. Multiplying
the survival factors for successive visits gives the same cumulative
optical depth and first strict crossing as the photon implementation.
The regression tests retain the physical region index across interleaved
visits and exercise identical draws across chunk sizes.

Dense arrays scale with the number of rays times the number of tiled
facets. The reference refuses more than $2^{22}$ ray-facet pairs per call.
Production admission, full charged histories and performance qualification
remain open.

On revision `ef9a264e8b88`, the region interval, photon CUDA and photon
navigation test modules passed all 69 cases with one CUDA device. This
includes the collinear entry regression on both NumPy and CUDA.


## Shared cell for legacy previews

The working and relief facets obey $z=x\cot\theta$ and
$z=(\lambda-x)\tan\theta$. Their intersection is
$x=\lambda\sin^2\theta$ and $z=\lambda\sin\theta\cos\theta$.
The periodic reference and finite preview use this same cell in Å.
The preview converts the cell to mm and chooses a display window.
The periodic reference clips the original ray to the physical footprint.

The independent check covered 685 pitch and angle pairs. The periodic
knots were bitwise identical to their previous calculation and agreed
with the two-plane solution to relative tolerance $5\times10^{-15}$.
The preview valley moved by at most two binary64 ULPs after the order
of unit conversion changed. For a 400 Å pitch at 30°, the axial ray at
$x=8100$ Å lay beyond a three-period preview, entered the periodic target
at flight distance 173.20508076 Å and left at 4000 Å.
Control rays outside the physical footprint missed.

## Resolved slab visits

The live driver and bremsstrahlung repair take thickness in Å, tilt
in radians, the two full widths in mm and the original groove specification
from the same resolved slab. The finite-flight reference converts widths
to Å before clipping. It uses the [flat slab interval](photon-scene-navigation.md#flat-flight-budget)
when the pitch is absent. This migration keeps the production kernels,
including their existing working-direction escape assumptions.

For pitch 8 Å and tilt 45°, the front depth at x is the distance to
the nearest multiple of 8 Å. At depth 2 Å a lateral ray from $x=-12$
enters the 20 Å wide footprint at distance 2 Å. Material intervals
up to a budget of 19 Å are $[2,6)$, $[10,14)$ and $[18,19)$ in Å.
Reflection about zero gives the same result from the other side.
The last endpoint is a budget cut. The tolerance of 32 binary64
epsilons at the flight scale covers the trigonometric cell calculation
and affine intersection.

## Depth bound on reachable periods

A linear facet takes its minimum depth at an endpoint. With minimum knot
depth $z_{\min}$ and planar back at $H$, every material point satisfies
$z_{\min}\le z_0+t d_z<H$. For $d_z\ne0$, sort the two crossing
distances $(z_{\min}-z_0)/d_z$ and $(H-z_0)/d_z$ in Å and intersect
the resulting interval with the footprint and $[0,D]$. Sorting handles
either flight direction. For $d_z=0$ the depth condition admits the
whole flight inside the envelope and excludes it outside.

Use the upper endpoint of this intersection for $b_i$ above, or zero
for an intersection of zero length. Every material point still obeys
$|t d_x|\le b_i|d_x|$, including travel before entry. A flat front makes
the depth bound exact. For a corrugated front the facet tests still
determine the actual visits.

This agrees with the overflow branch of `PeriodicProfile.visits`.
In `test_long_blaze_depth_envelope` both oblique rays cross the depth
band from 10 to 22.5 Å, so their maximum displacement is 13.5 Å.
The 45° front at the relevant crossings has depth $|0.6t-8|$ in Å.
Equating it to $-8+0.8t$ and $18-0.8t$ gives entry at $80/7$ Å and
reverse exit at $130/7$ Å, respectively. Neither changes when the
budget grows from 24 to $10^{10}$ Å. Horizontal rays at depths
$-1$ and $H=10$ Å both miss the half-open depth band.

## Distant side entry

For a finite width $W$, every material point also satisfies
$-W/2\le x<W/2$. Reduce the cell phase to a representative
$r=\phi-kL$ with $|r|\le L/2$. Relative to that representative
all material lies within $|x-r|\le W/2+L/2$. Therefore cells
$-N,\ldots,N$ with $N=\lceil W/(2L)+1\rceil$ cover the target
regardless of launch distance. This fallback applies only when the
launch-based allocation exceeds the ray-facet budget. Shift the knots
by $r$ and clip against the original half-open footprint. Keep the
launch position and the flight parameter unchanged, so no vacuum
distance disappears. Knots and absolute crossing distances must
remain resolved in binary64.

For the launch-based calculation reduce the origin and phase
separately before subtraction. Independent review exposed a batch
dependency with phase $2^{60}$ Å and pitch 8 Å. Subtracting first
lost the 2 Å launch coordinate. After correction the vertical ray
from depth $-2$ Å reaches the 45° surface at 4 Å both alone and
beside a ray launched $2^{32}$ Å away. The horizontal regression
also checks reversed travel, phase $-7$ Å, both y boundaries and
a budget ending inside the final visit. Independent re-derivation
confirmed the centred bound and the corrected entry time.

Promote the input ray before clipping either a flat or a periodic
slab. At a launch distance of $2^{32}$ Å the neighbouring binary32
distances are 256 Å below and 512 Å above. The two faces of a
20 Å footprint would round to the same distance. Relative to that
launch distance a budget ending 9 Å beyond the centre leaves
$[-10,9]$ Å in the flat target. At depth 2 Å the symmetric 45°
blaze intersects this range in $[-10,-6]$, $[-2,2]$ and $[6,9]$ Å.
Promotion preserves these intervals for exactly represented inputs.
It cannot recover offsets already lost when storing the ray.

## Distant depth entry

For a slab without lateral limits, let $a$ be the first forward
distance in the enclosing depth band and $b$ the last, including
the flight budget. If the launch-based grid would overflow, move
the origin to $a$. Set both distances to zero on a miss. For a
positive $a$, use $Z=z_{\min}$ when $d_z>0$ or $Z=H$ when $d_z<0$.
The new transverse coordinate modulo the pitch is

$$
u_a=\left[x_0-\phi+(Z-z_0)\frac{d_x}{d_z}\right]\bmod L.
$$

Reduce the launch, displacement and phase separately. Computing the
slope first preserves an exact unit slope on a 45° facet. For a
subnormal depth direction use $a d_x$ to avoid overflow in the ratio.
For $a=0$ keep the original depth and apply no displacement.
Within the band, $(b-a)|d_x|$ replaces $b|d_x|$ in the period bound.
Add $a$ to both endpoints of each positive visit, leaving padding
zero. A positive chord or gap that collapses during that addition
raises an error. The fallback refuses displacements of $2^{50}$
pitches or more, where binary64 spacing can already reach a substantial
fraction of a period. Short features still require resolved coordinates.

For the [depth envelope](#depth-bound-on-reachable-periods) example,
prepend $5\cdot2^{26}$ Å of vacuum. Travel in x adds or subtracts
$3\cdot2^{26}$ Å, an integer number of 8 Å pitches. The crossing
distances increase by exactly the prepended flight in real arithmetic.
The regression allows two units in the last place at that distance.
A ray from $(-47,0,-47)$ Å along $(1,0,1)/\sqrt{2}$ meets the
rising unit-slope facet at $47\sqrt{2}$ Å. Rounding $a$ before
multiplying by $d_x$ previously lost the first facet in a mixed batch.
