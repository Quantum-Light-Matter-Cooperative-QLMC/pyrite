# Periodic profiles over finite flights

The internal reference traces a straight unit ray for a requested distance
$D$ in Å. The front repeats along sample x, with pitch $L>0$ and a cell
origin at $\phi$. First fold the starting coordinate to
$u=(x-\phi)\bmod L$. At distance $t\in[0,D]$ the local coordinate is
$u+t d_x$. Since $|d_x|\le 1$, the cells with indices from
$-\lceil D/L\rceil$ through $\lceil D/L\rceil$ cover the entire flight.
The number of cells is independent of the absolute launch coordinate.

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
