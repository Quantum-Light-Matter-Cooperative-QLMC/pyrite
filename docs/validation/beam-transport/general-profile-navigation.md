# Finite profile slabs in the CPU assembly preview

The claim `general-profile-navigation` concerns `ProfileSlab` ray spans
and section membership. All lengths are in mm. Assume strictly increasing
knot abscissae, a positive extrusion height $H$, and a back plane $B$
above all front depths. The local $+z$ axis points into the slab.

## Independent derivation

On segment $i$ define $m_i=(z_{i+1}-z_i)/(x_{i+1}-x_i)$ and
$f_i(x)=z_i+m_i(x-x_i)$. Extruding the region between this line and the
back plane gives the point test

$$
x_i\le x<x_{i+1},\qquad -H/2\le y<H/2,\qquad f_i(x)\le z<B.
$$

The half-open strips assign a shared knot to the right segment. Both
adjacent lines give the same front depth there. For local ray
$\mathbf{p}+t\hat{\mathbf{d}}$ with $t\ge0$, the front test becomes

$$
p_z-f_i(p_x)+t(d_z-m_i d_x)\ge0.
$$

The constant term has units of mm and the coefficient is dimensionless.
A positive coefficient gives a lower bound on distance, a negative one
an upper bound. With zero coefficient the origin must meet the inequality,
including equality on the front. The same calculation applies to the side
and back planes, using strict inequalities on upper faces for parallel
rays. Each strip therefore contributes at most one forward interval.
Collect positive-length intervals, order by entry and merge touching
intervals. An isolated contact has no length. A horizontal front recovers
the box chord, while a nonmonotone front can split a single visit into
several. Reversing a through-ray reverses the order of material lengths.

## Finite witness for the legacy blaze

For the [legacy blaze](../geometry/blazed-groove-geometry.md), let
$u=x-kL$ denote position within period $L$ and let $0<\theta<\pi/2$.
The working facet is parallel to the beam and the relief facet is
perpendicular to it. Their depths are $u\cot\theta$ and
$(L-u)\tan\theta$, respectively. Equating the two yields

$$
u=L\sin^2\theta,\qquad z=L\sin\theta\cos\theta.
$$

Alternating these valleys with apexes $(kL,0)$ reproduces the front
within the chosen footprint. Legacy lengths in Å convert to mm by
multiplication by $10^{-7}$. The finite side walls and back plane bound
this comparison. It establishes no periodic continuation or transport
equivalence.

## Implementation comparison and independent checks

`ProfileSlab.from_case` places the first apex at period index
$-\lfloor N/2\rfloor$ for $N$ periods. Multiplying the legacy depth by
$\tan\theta$ gives the valley offset $L\sin^2\theta$ derived above.
Tilt sets the slopes in the sample frame. A rigid placement subsequently
preserves distances and needs no extra angular correction.

The shared `_side` predicate multiplies signed front depth by the positive
strip width. Its units are square mm. The sign is unchanged and the
width cancels in a ratio of two values on one strip. `profile_contains`
selects the strip to the right of an internal knot and applies this test
alongside the half-open bounds.

`profile_intervals` clips a bounding box per segment, using the shallower
endpoint depth as its lower $z$ bound. This retains every possible hit
since the interpolant lies between the two endpoint depths. For signed
front values $a,b$ at the resulting chord endpoints, the crossing fraction
is $a/(a-b)$ when their membership differs. This is the zero of the affine
front test. `profile_visits` orders the strips by the sign of the ray’s
local x component and removes both ends of a shared seam. Since the
strips have disjoint interiors, independently sorting the remaining
starts and ends pairs each entrance with its own exit. `_visits` skips
zero padding. Joining equal
endpoints avoids internal events at extra knots along a straight edge.

- A rational reference split rays at intersections with all extended
  planes and classified each interval midpoint by a cross product.
  Two profiles used $H=4$ and $B=5$ mm. The nonperiodic knots were
  $(-3,0),(-1,2),(2,-1),(3,3),(6,0)$ in mm. The second profile used two
  periods of length $25/8$ mm, each with a valley at offset $9/8$ mm
  and depth $3/2$ mm. All 448 axial and oblique rays agreed in visit
  count and endpoint distance within $10^{-13}$ mm, allowing for the
  arithmetic on unit directions with components $3/5$ and $4/5$ over
  distances of order 10 mm. All 6,320 section labels agreed exactly.
- At tilts $15,30,45,60,75$ degrees, a pitch of 25,000 Å and a back
  depth of 80,000 Å, 375 normal rays sampled the 15 interior sixteenths of
  five periods at each tilt. Entry agreed with both the two-line formula
  and legacy `surface_depth_ang` within $10^{-16}$ mm. This allowance
  covers conversion and periodic phase rounding at a scale of $10^{-2}$
  mm and slopes below 4 in magnitude.
- A front-parallel ray at $(2,0,3)$ mm on the segment from $(0,1)$ to
  $(5,6)$ and another at $(7,0,29)$ mm on the segment from $(0,0)$ to
  $(14,58)$ expose rounding in weighted interpolation or slope division.
  With the signed area test, both rays along $+y$ start inside and leave
  after 2 mm when $H=4$ mm. Both section points have the same owner.

**Verdict** — `rederived` for resolved binary64 geometry with representable
intermediate products and distinct crossings or exact ties. The checks
cover the CPU assembly preview only.

## Finite flat limit

For full footprint dimensions $w,h$ in mm and thickness $T$ in Å,
the sample occupies $[-w/2,w/2)$ and $[-h/2,h/2)$ transversely and
$[0,T/10^7)$ in depth. A centred box therefore needs a translation of
$T/(2\times10^7)$ mm along sample z. Tilting the beam relative to this
frame leaves these bounds unchanged. For a 2 by 3 mm footprint and
40000 Å depth, the axial path from the entrance is 0.004 mm and the
positive x path from the centre is 1 mm. The assembled box retains
these bounds after manifest reload. This conversion makes no claim
about transferring a lattice cut or a complete simulation case.
