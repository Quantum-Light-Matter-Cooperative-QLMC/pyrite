# Triangle shell reference for inspection rays

The `general-mesh-navigation` claim covers the experimental CPU probe of
reviewed snapshots. A display mesh remains separate from any prepared
transport representation.

## Signed volumes

Let $o$ and $d$ denote a lab origin in mm and a unit direction. Apply each
stored placement to its local triangle vertices $a,b,c$. For the resulting
lab triangle, use the outward area vector $n=(b-a)\times(c-a)$. The plane
contains $o+td$ when

$$
n\cdot(o+td-a)=0,\qquad
t=\frac{n\cdot(a-o)}{n\cdot d}.
$$

The numerator has units of cubic mm and the denominator square mm. Project
the triangle along $d$ onto a plane perpendicular to the line. The projected
origin lies within the closed triangle exactly when all three oriented
edge areas have a common weak sign. For the first edge the signed double
area is $d\cdot[(a-o)\times(b-o)]$. Cycle the vertices for the other two.
Their sum equals $n\cdot d$. A parallel line off the plane misses. In the
plane, test the signs of $n\cdot[d\times(a-o)]$ at all three vertices.
If they straddle zero or include zero the contact is ambiguous.

Negative $n\cdot d$ marks entry. Equal distances with identical sense
count once, including a face diagonal. Conflicting senses at an edge
or vertex cause refusal. Start outside at negative infinity and require
alternating entry and exit on the entire line. Clip the resulting pairs
to positive forward length. The first surviving pair starts at zero
when the origin is inside or entering. Equal endpoints of distinct
occurrences exchange owners in one step. Gaps contribute vacuum spans.
Overlaps have no unique owner and cause refusal.

## Precision and limits

The mesh implementation converts the stored binary64 coordinates, affine
map and normalized ray components to exact fractions before arithmetic.
This preserves determinant signs for those inputs. Input quantization,
rotation error and surface approximation remain. Optional analytic visits
enter the merge at their existing binary64 distances. A gap lost in
analytic clipping cannot be recovered at this stage. Sort before rounding
mesh distances to nearest binary64. Each finite rounded distance has at
most half a local spacing of error. A chord also incurs subtraction
rounding. Reject collapsed gaps, collapsed visits and coincident reported
endpoints. The lab points are reconstructed in binary64.

The probe assumes closed, outward, non-self-intersecting shells. It checks
topology and the sampled crossing sequence. It cannot establish global
absence of intersections, detect missing CAD features or certify arbitrary
grazing contacts. Work per ray scans every triangle. Saved CPU triangle filters also use this calculation.

## Fixture comparisons

Run the optional Trimesh comparison in a contributor checkout with
`pixi run --locked test tests/campaign/test_stl.py -k trimesh`.
The fixture scales a tetrahedron by 2 mm per STL unit, cycles its axes
and moves its origin to (10, 20, 30) mm. An independently placed lab
mesh supplies the bounds and volume (8 mm³). Cutting it at z = 31 mm
and then y = 20.5 mm gives the probe chord from x = 10 to 13 mm.
Trimesh processing and repair are disabled. Reversing one face leaves
the shell watertight but breaks its winding, which PyRITE rejects.
These transverse cuts leave edge ownership and transport admission
to PyRITE.

The two-copy STEP fixture was also read directly with Open CASCADE 7.9.2
`STEPControl_Reader`. Intersecting the original shapes at lab z = 3 mm
with `BRepAlgoAPI_Section` yielded rectangles spanning x = 0 to 2 and
7 to 10 mm, both containing y = 1 mm. The corresponding mesh probe from
x = −1 mm returns material distances 1 to 3 and 8 to 11 mm when both
instances are included. This comparison bypasses display tessellation
for the section and uses the same CAD kernel for input.

For a concentric annulus of radii 1 and 2 mm, at y = 0.5 mm each side has
length $\sqrt{4-0.25}-\sqrt{1-0.25}$ mm. A regular inscribed polygon of
radius $r$ lies between circles of radii $r\cos(\pi/N)$ and $r$.
Expand both limits outward from the allowed interval by $2r\epsilon_{32}$
to cover binary32 STL rounding of both coordinates. Sum the changes in
$\sqrt{r^2-y^2}$ across these bounds for the two radii to bound chord
error. The observed maximum errors over both sides were as follows.

| Sides | Absolute error (mm) |
| ---: | ---: |
| 12 | 0.0704663 |
| 24 | 0.00231793 |
| 48 | 0.00113159 |
| 96 | 0.000527411 |

A separate fixture places an analytic foil of thickness $2^{-30}$ mm
after a mesh cube with a $2^{-32}$ mm vacuum gap. Both lengths are
exactly representable at these probe distances.

## Independent comparison

The independent derivation divided the three projected edge areas by
their sum $n\cdot d$ to recover the barycentric weights. Their signs
and the plane solution agree with `_intersection`. Grouping same-sense
ties, alternating entry and exit, and clipping at zero agree with
`_chords`. The check reproduced the four annulus errors and eight cube
cases. The combined regression stacks two annuli on a shared face before
a vacuum gap and foil. At both resolutions, reversing the ray reverses
the owner sequence and preserves material lengths. An axial ray in the
bore reaches only the foil.

## Saved triangle shells

Let $R$ map sample axes to lab axes. With a common origin, the lab
line in mm is $10^{-7}Rp+tRd$ for a sample origin $p$ in Å and unit
direction $d$. Orthogonality preserves speed, so $t$ is in mm. Place
the outward triangles in the lab and apply the signed-volume quotient
above. Every transverse crossing lies on a triangle. Sorting distinct
hits needs no plane-count limit.

Independent interpolation on the 33-sided annulus at $x=0$ gives
inner intercept $h=0.9966007265356246$ mm from the stored binary32
vertices. From $y=\pm3$ mm toward the centre, the two intervals are
$[3-2h,3-h)$ and $[3+h,3+2h)$ mm. Both directions matched exactly.

## Triangle shadows

For source $p(u)=p_0+u(p_1-p_0)$ and direction $d$, each oriented edge
test $d\cdot((a-p(u))\times(b-p(u)))$ is affine because the quadratic
cross product vanishes. Intersect its signed nonnegative band with
those of the other edges and with positive depth. Exact rational
bounds separate the open pieces. Coincident copies of the same plane
count once. Persistent conflicting normals and coplanar contacts are
refused. Independent review checked the signed projection and its
[escape integral](../radiation-physics/segment-escape-average.md#direct-triangle-projection).
