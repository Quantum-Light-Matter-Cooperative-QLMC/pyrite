# Boolean solid navigation in an assembly preview

**Claim** `general-csg-navigation` covers CPU preview of a bounded Boolean
expression over placed finite boxes, cylinders and spheres. The inputs to
`Assembly.trace` are a lab origin in mm and a unit direction. Its spans end
at the last material exit. `Assembly.section` samples the same expression at
plane-local coordinates in mm.

## Independent derivation

[OpenMC, Geometry §2.1](https://docs.openmc.org/en/latest/methods/geometry.html#constructive-solid-geometry)
gives the sphere in Eq. (2), the plane and cylinder in the surface table,
and the Boolean operations on regions. Endpoint ownership below is a
PyRITE preview convention following [ADR-0025](../../adr/0025-general-geometry.md#query-and-ownership-contract).

For a primitive with local-to-lab rotation $R$ and translation $\mathbf{c}$,
the ray in local coordinates is

$$
\mathbf{q}(s)=R^T(\mathbf{o}-\mathbf{c})+sR^T\hat{\mathbf{u}},\qquad s\ge 0.
$$

Rotations preserve length, so $s$ remains a distance in mm. For nested
placements compose the child first. Its center in the lab is
$\mathbf{c}_p+R_p\mathbf{c}_c$ and its rotation is $R_pR_c$.
A box intersects three slabs with lower-inclusive and upper-exclusive
bounds at the signed half lengths.
A cylinder intersects its axial slab with $q_x^2+q_y^2<r^2$.
Adding $q_z^2$ to the left side gives the sphere test without a slab.
These convex sets restrict to at most one interval each. Clip at zero
and discard zero-length contacts. Represent a retained chord by
$[s_{\rm in},s_{\rm out})$ in increasing ray distance.

Let $a$ and $b$ be child membership indicators. Pointwise evaluation gives

$$
I_{A\cup B}=a+b-ab,\qquad I_{A\cap B}=ab,\qquad
I_{A\setminus B}=a(1-b).
$$

Between consecutive distinct endpoint distances every leaf is constant.
Induction on the expression shows that the root is constant there too.
At each distance update all leaves together and emit a boundary only if
the root changes. This yields ordered maximal positive spans. Coincident
operands cancel in a difference and reduce to one chord in either symmetric
operation. Touching chords have zero intersection length and merge in a
union. Distinct binary64 distances remain distinct. Section samples use
the point indicators directly, so comparison to ray interiors excludes
points on surfaces where directional endpoint ownership can differ.

## Comparison with the implementation

`_compose` and `compile_solid` compose parent and operand poses in that
order. Left and right subtrees each contribute their own leaves, including
repeated references. `Program.evaluate` consumes these in traversal order.
Its difference uses $a\land(a\mathbin{\oplus}b)$, which vanishes for
$a=0$ and equals $1-b$ for $a=1$. This agrees with subtraction for both
scalar and array inputs.

`_interval` clips boxes in mm. For cylinders and spheres it scales local
lengths by a common power of two before squaring and restores the distance
in mm. The cylinder origin shift adds back the same distance after
clipping. For a sphere, project the center onto the ray line and call its
perpendicular distance $h$. Pythagoras gives a half-chord
$\sqrt{(r-h)(r+h)}$ when $h<r$. Rotation leaves that distance invariant.
`Program.intervals` groups equal crossing distances before evaluating
membership, so the 64-leaf limit bounds the sweep at 128 endpoints.
`trace` combines the results by occurrence path, preserving repeated visits
and intervening vacuum. `section` supplies Boolean masks in the same leaf
order, excluding curved surfaces.

## Numerical witnesses

- For a central transverse ray starting 5 mm from the axis of concentric
  cylinders with radii 3 and 1 mm, subtraction leaves $[2,4)$ and $[6,8)$ mm
  in either direction. For a radius 5 mm sphere at offset 3 mm, the chord
  runs from $x=-4$ to $x=4$ mm. Clipping at $x=2$ and removing $-1<x<1$
  leaves lengths 3 and 1 mm in forward order.
  `tests/campaign/test_assembly_csg.py` checks both cases, shared faces, a
  $2^{-40}$ mm gap and a transformed bore. The expected distances in these
  fixtures are binary fractions, so exact equality is appropriate.
- A central ray from $x=-2r$ through identical spheres or cylinders in
  union gives $[r,3r)$ for $r=10^{-200}$ and $10^{200}$ mm. Direct
  squaring underflows or overflows. With scaling, both cases pass the
  regression check. Four binary64 machine epsilons of relative tolerance
  allow rounding of the quadratic roots and no absolute floor can hide
  loss of the tiny chord.
- An independent point check in the plane $z=0$ used
  $A=(\lvert x\rvert<2\land\lvert y\rvert<2)\lor((x-2)^2+y^2<4)$
  and $B=(x^2+y^2<2.25)\land(-0.5<x<1.5)$ with coordinates in mm.
  Each axis sampled $(2i+1)/8$ mm for integers $-20\le i<20$.
  All three operations agreed at 4,800 section samples and 9,600 ray
  samples from $x=\pm6$ mm along the two inward directions. The grid
  avoids boundary points, and membership comparisons used no tolerance.

**Verdict** — `anchored` for well-scaled, resolved binary64 geometry in
the experimental CPU preview. Exact ties concern computed endpoints.
Ill-conditioned intersections and unresolved gaps are outside this check.
There is no transport, GPU parity or global disjointness claim.

## Rectangular Scene filters

In a local frame with translation-only operands, a box supplies a band
$[c_i-s_i/2,c_i+s_i/2)$ along each axis in mm. Sum translations along
each branch. Intersection commutes with taking a ray preimage, and the
product of the three band intersections is one rectangle in each section.
For each axis let $a$ be the largest lower endpoint and $b$ the smallest
upper endpoint. Require $b>a$. Identical boxes recover the original box.

The adapter computes these bounds as exact fractions of the stored
binary64 inputs. It accepts only representable centres $(a+b)/2$,
widths $b-a$ and half-widths $(b-a)/2$. A positive subnormal width can
round to the wrong nonzero half-width. Independent review caught that
case and verified the exact comparison after correction.

For parent pose $(R,t)$ the resulting filter has centre $t+Rc$ and
axes $R$, with ordinary binary64 placement arithmetic. The rotated
fixture maps local centre $(1,0.5,-0.5)$ to $(0.5,3,4.5)$ mm.
The result matches the same directly authored rectangular filter.
Instrument and transport consumers retain their own boundary rules.
The aperture observation stores the original construction. The tests
check its identity, checkpoint reload and a CPU primary re-entry run.

For a union, form the smallest enclosing axis-aligned box $H$. The
operand faces partition it into half-open cells of positive volume.
Each cell lies wholly inside or outside the union, including its lower
faces. Thus $|H|=|A|+|B|-|A\cap B|$ is necessary and sufficient for
equality. Exact rational arithmetic keeps even a one-step gap visible.

For subtraction, disjoint boxes leave the first box unchanged.
Otherwise compare the six bounds of $A\cap B$ with those of $A$.
Each unequal bound leaves a slab. Zero slabs means empty, one slab is
rectangular, and two or more leave a split or a notch. In the latter
case the enclosing box of the remaining slabs contains removed points.
Apply these tests at every node before converting the final local box
to binary64. No internal seam survives as a transport boundary.
