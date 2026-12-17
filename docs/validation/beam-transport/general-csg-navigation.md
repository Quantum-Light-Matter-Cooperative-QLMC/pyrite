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

## Convex STL filter planes

For an outward triangle with vertices $a,b,c$ in mm let
$n=(b-a)\times(c-a)$. Every other vertex must satisfy
$n\cdot(v-a)\le 0$, with strict inequality for at least one vertex.
Thus each triangle lies on a hull face. For triangles on a common
support, an edge from $u$ to $v$ has inward vector $n\times(v-u)$.
The triangles have disjoint interiors if an edge of either triangle
places the other entirely in the closed outer half-plane. Check this
with exact rational arithmetic. A closed oriented shell pairs all
edges, so the covered part of the hull has no exposed boundary.
Its coverage is constant on the connected hull away from seams and
is one by the disjoint-interior check. Keep one plane per face.

With clip centre $p$ and local position $x$, the plane polynomial is
$n\cdot x+n\cdot(p-a)$. Its terms have units of cubic mm. Clearing
binary denominators and dividing by a positive common factor preserves
the sign. Only exactly representable reduced coefficients are stored.
The outward-rounded local box contains all vertices and hence their
convex combinations. The conversion assumes resolved local binary64
rays and at most 64 distinct oriented supports. Equal reduced tuples
represent positive multiples of the same polynomial, so all vertex
signs agree. Check vertex signs once per support and test every pair
of triangles on that support for overlapping interiors. The latter
check remains quadratic in the number of triangles on one face.
A bipyramid with a convex 32-sided ring uses exactly 64 planes.
A 33-sided ring exceeds the persisted program limit.

For lab placement $(R,t)$ put the
clip centre at $Rp+t$ and use local ray $R^T(o-Rp-t+sd)$. The
identity placement restores the original coordinates. Normalization of
binary64 axes and subtraction of large offsets can affect grazing ties.
A parallel ray needs a strictly negative polynomial. A coplanar ray
therefore has no material chord. The independent mesh probe refuses
ambiguous contacts, so comparisons use transverse intersections.

## Rectilinear STL cells

For a closed outward shell tiled by pairs of triangles, check that the
two halves share a rectangle diagonal, cover the four corners and have
the same orientation. Group by exact local coordinates in mm. Each
rectangle lies in a coordinate plane. The sorted vertex coordinates
partition space into open cells. Starting outside at negative infinity,
a sweep along axis $i$ adds $-n_i$ at every tile covering the transverse
cell, with $n_i$ the signed component of the outward unit normal. A
negative-facing wall enters material and a positive-facing wall leaves it.
Reject duplicate faces, nonbinary sums or disagreement among the three
sweeps. On the upper exterior slice the transverse sweeps are zero, so
their agreement also forces the longitudinal sweep to end at zero.

The Scene adapter represents each occupied cell by six half-spaces
with the same origin and exact local offsets. A lower cut includes
equality and an upper cut excludes it. Adjacent cells therefore exchange
ownership without a gap. Their union has no internal crossing. At most
ten six-plane blocks fit the 64-leaf program.

For shells above 64 triangles with more than ten occupied cells after
subdivision removal, take the first remaining cell in lexicographic
order. Extend along each positive axis in turn, stopping before the
first incomplete cross-section. On every line through the common
cross-section, $[a,b) \cup [b,c) = [a,c)$. Removing that block from
the remaining cells preserves the union and disjoint ownership by
induction. The greedy cover can exceed the budget even if some other
cover fits. After ten blocks, the compiler retries the entire grid
by grouping slices with identical nonempty transverse occupancy $S$.
For each group take the maximal runs $R_S$ of adjacent slice indices
on the chosen axis with grid coordinates $g_i$ in mm. The solid is

$$
\bigcup_S \left(\left(\bigcup_{[i,j)\in R_S}[g_i,g_j)\right)\times S\right).
$$

Each point inside the grid selects a unique slab even at a seam.
Recursion on the transverse axes costs two planes per run plus one
copy of the transverse expression per group. Permuting axes preserves
membership. A single filled cuboid still needs six planes. Independent
verification recovered 28 plane uses in xyz order for the seven-by-seven
plate with nine bores. A row through 32 holes alone requires 66 cuts
and exceeds the budget in every order.

Independent verification recovered eight blocks for the 21 occupied
cells of a five-by-five plate with four square bores. Horizontal rays
at $y=-1.5$ mm meet three unit lengths. At $y=-0.5$ mm they meet one
5 mm chord. Both directions give the same lengths after manifest reload.

For more than 64 triangles the compiler validates the same sweeps on
up to one million grid points before removing subdivision planes.
A coordinate with no normal tile has zero jump on every transverse
cell. Both adjacent slabs therefore have identical occupancy. Keeping
the first fine cell in each merged slab preserves lower-face ownership,
including at the deleted cut. Applying this independently on each axis
preserves their Cartesian product. At 64 triangles or fewer all cuts
remain to preserve saved programs.

Independent verification rederived the winding and ownership
rules. For the square frame at $y=-0.5$ mm, a horizontal ray sees the
two arms. At $y=0.5$ mm it sees one continuous chord. The lower outer
wall belongs to the frame and the upper wall does not.

## Embedded STL partitions

For a closed oriented manifold in local mm, each triangle $(a,b,c)$ has
outward normal $n=(b-a)\times(c-a)$. Check $6V=\sum n\cdot a>0$ and
check pairs of triangles for contact. A point of a triangle is a convex
combination of its vertices. Its coordinate on each axis therefore
belongs to the closed interval between the minimum and maximum vertex
coordinates in mm. These extrema select existing binary64 inputs. Only
a strict gap on some axis proves that two triangles cannot meet.
For the remaining pairs, clip one triangle to the other's plane
using both signs, then to its three inward edge regions. Only a shared
vertex or edge may remain. This rejects a dent that pierces the opposite
wall even when the index topology is still manifold.

The scan admits up to 4096 triangles and up to 4096 candidate pairs.
Independent review counted 270, 1196 and 4706 candidate pairs for the
same sheared frame subdivided into 32, 128 and 512 triangles. The last
case exceeds the pair budget. Contact checks precede the plane count.
Only an embedded shell can use direct photon flights when partitioning
would exceed 64 distinct oriented face planes.

Split the open current cell at $n\cdot(x-a)=0$ for a remaining facet.
A straddling edge with signed values $u,v$ crosses at fraction $u/(u-v)$.
Retain positive-area fragments in each child. A child without fragments
is connected and contains no surface. Its membership is therefore the
membership immediately adjacent to the chosen facet, material on the
negative side and vacuum on the positive side. Every split removes at
least its own plane. A convex surface gives a single intersection.

Take the union of the material cells. For an exact tie evaluate as if
shifted by $(\epsilon,\epsilon^2,\epsilon^3)$ in local coordinates for
positive infinitesimal $\epsilon$. The first nonzero outward normal
component decides the sign, so even multiple cuts have one owner.
The compiler uses the original dyadic facet anchors, reduces plane
coefficients exactly and requires representable binary64 coefficients.
Line escape visits the partition depth first. Every subtree occupies a
consecutive range of paths. The common prefix with the preceding path
therefore contains exactly the already counted edges. Charge the remaining
suffix against the 64-plane budget and keep all cell boundaries for scoring.
For persistence, preserve the expanded program whenever it fits.
Otherwise use $(A\cap B)\cup(A\cap C)=A\cap(B\cup C)$ to share initial
cuts. Each distinct nonempty sequence of oriented cuts from the root
contributes one plane use to the 64-leaf limit. No terminal cell can be
a prefix of another. Positive rescaling preserves the sign at ties.
The budget depends on facet order. Comparisons require resolved local rays.

The octagonal frame has outer half-width $\min(4,6-|y|)$ mm for
$|y|<4$ mm and a bore of half-width $\min(2,3-|y|)$ mm for $|y|<2$ mm.
At $y=0$ a ray from $x=-5$ mm travelling along positive $x$ reaches
material at distances 1–3 and 7–9 mm. At unit attenuation per mm a
sampled optical depth of 3 gives a collision at 8 mm after replay.

Independent verification checked the cube $[-1,1]^3$ with its positive
corner pulled to the origin. For a vertical ray with distinct transverse
magnitudes the exit height is minus the transverse coordinate of larger
magnitude. Forward and reverse chords matched exactly on all three axes
over 336 directed probes with dyadic coordinates.

## Array first-flight qualification

The internal binary64 comparison uses the prepared box expression or
a union of convex STL cells. For an outward plane with anchor $a$ in Å,
normal $n$ and unit ray $o+td$, write $h=n\cdot(a-o)$ and $s=n\cdot d$.
Then $st\le h$ gives an upper bound for positive $s$, a lower bound
for negative $s$, and requires $h\ge0$ for zero $s$. Clip at zero.
The comparison refuses coplanar mesh rays and unresolved parallel
projections. For $S=\sum_i |n_i(a_i-o_i)|>0$ it also refuses
$|h|\le16\epsilon S$ for either direction of travel, with binary64
machine epsilon $\epsilon$. This extends the parallel-ray cancellation
screen to transverse launches. A zero from all-zero products still
permits a transverse crossing. For example, the point
$(x,1/2,9/4-3x)$ mm at $x=2^{-37}$ mm lies on $6x+3y+2z=6$
in millimetres. Conversion to Å and evaluation of the dot product
can give a spurious positive outward distance.
The roundoff screen is not an exact predicate. Qualification
excludes ill-conditioned orderings and unrepresentable distances.

For every sorted endpoint $e$ evaluate all leaf indicators
$[a_i\le e<b_i]$ together. Apply the prepared set operations to these
right limits. Repeated equal endpoints have identical indicators.
Only a change from false to true opens a visit, and only the opposite
change closes one. Thus $2L$ endpoints can give at most $L$ visits for
$L$ leaves. Sorting the openings and closings separately pairs them.
Independent review confirmed the signs, half-open ties and count in
{source}`src/pyrite/montecarlo/transport/_assembly_intervals.py::_coalesce`.
The tie regression merges touching intervals, preserves a one-ulp gap
and empties a self-difference.

## Grid cost for feedback

For $N$ aligned boxes there are $n_a\le 2N$ distinct endpoints on
each axis $a$. The exact Boolean grid uses $G=\prod_a(n_a-1)$
cells. The reduction checks $NG\le16\cdot31^3=476656$ before
allocating membership masks. This retains the worst-case allowance
for 16 boxes while admitting shared cuts through 64 leaves.
Each filled rectangular range replaces only occupied cells.
After removing those cells, the next range cannot claim them again.
The union remains unchanged. Independent review verified this
invariant for overlapping leaves. A 127 mm bar with 63 transverse
slots leaves 64 unit bars with one material owner in
{source}`tests/campaign/test_geometry_photons.py::test_many_transverse_slots_share_grid_cuts`.

## Repeated void sections

The checked grid partitions its envelope $B$ into half-open cells.
For each distinct nonempty void cross section $V$, let $X_V$ be
the union of axial bands having that section. Every point in $B$
belongs to exactly one cell, so the material set is

$$
S=B\setminus\bigcup_V(X_V\times V).
$$

The same lower-inclusive cuts apply to the envelope and voids.
Subtracting removes precisely the zero cells. Outside the envelope
there is no material. The compiler tries this form only after
occupied sections exceed the budget, preserving older successful
encodings. Fourteen disjoint runs on each transverse axis and
one axial run cost $28+28+2=58$ plane uses. The enclosing box
adds six. Independent review checked 62 lateral traces with
material lengths of 0, 15 or 29 mm.

### Grid in the occurrence frame

A common rigid transform commutes with union, intersection and difference
because it is bijective. Applying its inverse to a ray preserves the
distance parameter. The same half-open grid proof therefore holds for
translated leaves under a [common rigid placement](photon-charged-reentry.md#common-rigid-placement).
Intermediate solids can contain holes. Only final occupancy determines
the blocks. Independent review confirmed that a contained plug restores
one block and that a pair of crossed through-slots leaves four.
