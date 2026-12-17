# First photon interactions in an assembly

The [assembly flight claim](../ledger-transport-background.md#assembly-photon-flights)
concerns one straight CPU photon flight at fixed energy. The inputs to
`PhotonGeometry.first_interactions` are origins in Å, unit directions, energies
in eV and pairs of independent uniforms. The first draw determines where the
flight ends. The second selects the process conditional on a collision.

## Independent derivation

The ledger cites PENELOPE-2024 §1.4 for exponential flights. For a constant
conditional collision rate, survival obeys $S'=-\mu S$ with $S(0)=1$.
Thus survival across a
homogeneous distance $l$ is $\exp(-\mu l)$ for total interaction rate
$\mu\ge0$ per Å. For ordered disjoint forward visits $[a_j,b_j)$ to
occurrences $r_j$, multiply the conditional survival probabilities up to
distance $s$. This gives

$$
S(s)=\exp[-H(s)],\qquad
H(s)=\sum_j \mu_{r_j}\max\{0,\min(s,b_j)-a_j\}.
$$

The cumulative depth $H$ is dimensionless and nondecreasing. Inverting
$1-S$ for $0\le U<1$ gives a single threshold $T=-\log(1-U)$. For visit
$j$ let $q=T-H(a_j)$. The first visit satisfying

$$
0\le q<\mu_{r_j}(b_j-a_j)
$$

owns the interaction at $s=a_j+q/\mu_{r_j}$. Equality at the upper bound
passes to the next visit. A zero rate can never trigger division.
If no visit qualifies the photon escapes, with probability
$\exp[-\sum_j\mu_{r_j}(b_j-a_j)]$. A single chord recovers homogeneous
transport and an empty list gives certain escape. Splitting a chord around
a vacuum gap preserves survival for fixed total material length and shifts
any later collision by the gap length. Repeated visits retain the same
rate and owner even when their distances differ.

## Geometric conditions

`prepare_photon_geometry` takes a static assembly or reviewed STL snapshot
and a material catalog. One mm equals $10^7$ Å. A rigid pose preserves
ray lengths. Disjoint enclosing bounds suffice to exclude simultaneous
interior owners. The [Boolean](general-csg-navigation.md) and
[mesh](general-mesh-navigation.md) intersection rules supply the visits
for resolved crossings.

For an unrotated box, the original bounds in mm are its physical planes.
Along axis $i$ with $d_i\ne 0$, the crossing of plane $f$ occurs at
$(f-p_i)/d_i$. Neighbouring boxes sharing that plane therefore use
identical operands, including for reverse rays. For $d_i=0$ the lower
face belongs to the box and the upper face does not. This applies only
to identity poses up to translation. A rotated box still needs local
clipping. The [charged contact check](general-scene-coupling.md#comparison-with-the-prepared-cpu-route)
exercises the same interval provider.

For an outward triangle with vertices $a,b,c$, every other vertex $v$
must satisfy

$$
[(b-a)\times(c-a)]\cdot(v-a)\le 0.
$$

The sign places all remaining vertices inside the supporting plane. The
determinant scales as length cubed, so a positive unit conversion preserves
its sign. At least one vertex must lie strictly inside each support.
On a shared support the [coplanar separation test](general-csg-navigation.md#convex-stl-filter-planes)
excludes overlapping triangle interiors. Closure then forces the triangles
to tile the hull. A transverse diagonal crossing produces two coincident
events of the same sign, counted once. A tetrahedron recovers the strict
opposite-vertex test.

## Comparison and numerical check

`_supporting_planes` rejects positive determinants and groups exact plane ties.
`prepare_photon_geometry` checks the bounding boxes and distinct occurrence
paths. `first_interactions` divides origins by $10^7$ for the intersection
queries and `_distances` multiplies endpoints by $10^7$ on return. Each
visit column retains its occurrence index. Padding has zero length.

In `photon_navigation.py`, `_coefficients` multiplies number densities
in Å⁻³ by cross sections in Å². `_interval_first_interactions` sums these
rates, indexes them by occurrence for each visit and computes the threshold
once per ray with `-np.log1p(-uniforms[:, 0])`. Both `_collision_distances`
and Ferrite's `collision_distances` sort by entry distance and take the
first positive depth whose cumulative sum strictly exceeds the threshold.
They subtract the previous sum before dividing by the visit rate. The
caller maps the selected column back to its occurrence before using the
second uniform for element and channel selection.

In `tests/campaign/test_geometry_photons.py::test_repeated_visits_spend_one_depth`,
a ray starting at $x=-4$ mm travels along positive $x$. The faces at
$\pm3$ mm and bore at $\pm1$ mm give distance intervals $[1,3)$ and
$[5,7)$ mm. At $10^{-7}$ Å⁻¹ each consumes two units of depth. Thresholds
$1,3,5$ therefore give $2\times10^7$ Å, $6\times10^7$ Å and escape,
respectively. Both hits belong to `/plate`. These are the test's expected
values. Its relative tolerance of $10^{-14}$ allows binary64 rounding
in the exponential and logarithm round trip and distance conversion.

**Verdict** — `rederived` for resolved CPU flights. The comparison assumes
the supplied rates and unambiguous chords. It does not validate cross-section
data, charged continuation or coherent emission.


## Boolean filters beside a legacy target

For a sample-frame ray with origin $p$ in Å and unit direction $d$,
the authored lab-frame ray in mm is $Rp/10^7 + \ell Rd$ for the
sample-to-lab rotation $R$. A rigid rotation preserves arc length.
Convert the resulting half-open chord endpoints back to Å and order
them together with the native target-layer intervals. Every visit to one
filter refers to the same pinned composition and occurrence index.
A missing or zero-length span spends no optical depth.

An independent check used a 22.5° sample tilt and 45° azimuth.
A slab from 0 to 0.1 mm at 3/mm spends 0.3 of optical depth.
The first of two filter visits, from 1 to 2 mm at 2/mm, spends 2.
For a sampled depth of 3 the remaining 0.7 places the collision 0.35 mm
into the second visit, which starts at 3 mm. The live and restored
geometry give 33,500,000 Å and the same filter index. In the drilled-plate
regression, an axial bore ray escapes while the lateral ray samples the
second rim. The slab, filter envelopes and detector must pass the inherited
separation check, including its floating-point contact allowance. This
verification concerns geometry and optical-depth bookkeeping.

## Reviewed STL filter replay

For a closed convex shell with triangulated supporting faces, the
[plane intersection](general-csg-navigation.md#convex-stl-filter-planes)
gives the material chord in lab mm. No change to the optical-depth draw
is needed. For the test tetrahedron the lower face is at $z=2$ mm.
At $y=0$ the upper face is at $z=3.5-3x$ mm. A forward axial ray from
$z=0$ traverses 1.5, 0.75 and 0 mm at $x=0,0.25,0.625$ mm respectively.
The third ray crosses the bounding box. Its zero length checks that
the restored filter uses the planes. The regression compares transverse
mesh probes and restored chords at a 5° sample tilt, the central pixel
path and the clipping program selected by checkpoint occurrence path.

The placed panel regression maps both 12 and 192 triangles to the
same six planes. Two rounds of midpoint subdivision preserve face
order and the persisted manifest. The CAD bindings are renewed for
the refined mesh. Rotate
about y with cosine 0.8 and sine 0.6, placing the centre at $(0,0,4)$ mm.
An axial lab ray at $y=0$ has local coordinates
$x'=0.8x-0.6(z-4)$ and $z'=0.6x+0.8(z-4)$. Intersecting
$|x'|<1$ and $|z'|<0.25$ gives lengths 0.625, 0.3125 and 0 mm
at $x=0,0.8,1.1$ mm. A rigid rotation preserves length, so the
optical depth is $10^7\mu L$ for $L$ in mm and $\mu$ in inverse Å.
The comparison allows 128 binary64 epsilons at the 5 mm coordinate
scale for the pose, sample tilt and well-conditioned plane divisions.

## Rectilinear STL filter replay

The [three directional sweeps](general-csg-navigation.md#rectilinear-stl-cells)
check a tiled shell for the grid route. Direct flights
intersect the original triangles and refuse coplanar ambiguity. Scene
replay uses half-open cells and retains one occurrence across the
entire union. A concavity supplies no single convex envelope or
charged box. The grid conversion allows ten rectangular blocks or
a factored program of repeated sections. Independent verification
recovered four visits for a seven-by-seven plate with nine bores.
From $x=\mp4$ mm along $\pm x$ at the central row, visit $k$ starts
at $0.5+2k$ mm and ends at $1.5+2k$ mm for $k=0,1,2,3$.
The total optical depth is $4\times10^7\mu$ for $\mu$ in Å$^{-1}$.
The replay check allows 128 machine epsilons at 8 mm for rotations
and plane divisions.
Independent verification rederived the merged intervals for a four-bore
plate. After checkpoint preparation, a ray from $(-3,1,4)$ mm along
positive x enters at 0.5, 2.5 and 4.5 mm and travels 1 mm in each arm.
The 128-epsilon allowance at 6 mm covers rotation into the sample frame
and back and the plane divisions. This checks geometry only.
Subdividing the 64-triangle frame into 256 triangles gives the same
persisted program. The fine grid has 7 × 7 × 3 points and the reduced
grid has 4 × 4 × 2 points. The eight occupied cells retain the same
optical lengths. Direct concave mesh flights use the
[closed triangle bounds](general-csg-navigation.md#embedded-stl-partitions)
for contact checks.

Independent verification recovered the square frame visits from a ray
starting at $x=-2$ mm. The material spans are $[0.5,1.5)$ and $[2.5,3.5)$
mm in forward distance. With $\mu=10^{-7}$ Å$^{-1}$ and sampled depth
1.5 the first arm spends one unit. The gap spends none. Both direct
triangles and the persisted filter place the collision at $3\times10^7$
Å. The test also checks reverse traversal, a clear bore and a continuous
chord across three neighbouring cells.

## Sheared frame replay

The [plane partition](general-csg-navigation.md#embedded-stl-partitions)
retains the same occurrence across the two arms. Under the local shear
$x'=x+y/2$, the central horizontal ray is unchanged. At fixed $y$ the
launch point and both walls translate by the same amount. Thus forward
and reverse lengths and the second-arm interaction above are unchanged.
Direct triangle traversal and the saved tilted Scene both reproduce them.
A separate verification with $x'=x+3y/4$ used the unit direction
$(0.6,0.8,0)$ from $-2.5$ times that direction in mm. Each arm spans
$1/0.8=1.25$ mm. At the same rate, depth 1.75 puts the collision at
$3.125+0.5=3.625$ mm in either direction, within one binary64 ulp in Å.

## Array interval comparison

For the internal [array qualification](general-csg-navigation.md#array-first-flight-qualification),
repeat the same occurrence index for all of its padded columns.
After global ordering the first cumulative depth strictly exceeding
$-\log(1-U)$ selects the collision. With unit rate per Å and visits
$[1,2)$ and $[4,6)$ Å, depths 1 and 2 give distances 4 and 5 Å.
Depth 3 escapes. Padding and holes add no optical depth. The second
uniform selects the channel from that occurrence's partial rates.

Independent review confirmed the mapping in
{source}`src/pyrite/montecarlo/transport/_assembly_intervals.py::assembly_intervals`.
The seed 2111 regression compares 128 forward and reverse 30 keV rays
in batches of 31 and 128 with direct visits to a slotted plate and
either a tetrahedron or a hollow hexagonal STL. It compares distances
within 64 binary64 epsilons relative for these well-conditioned rays
and checks discrete outcomes exactly. Both paths use host optical
tables. This exercises geometry and packing only. General prepared
assembly queues retain their CPU restriction.

## Flight through repeated webs

Taking the preimage under the ray preserves the [void difference](general-csg-navigation.md#repeated-void-sections).
Subtract all void intervals from the envelope chord, retaining the
original occurrence and resolving simultaneous switches together.
A normal ray through a hole accumulates zero depth. At a transverse
crossing the optical clock resumes after each gap.

In the 196-hole regression a ray starts at $x=-16$ mm. The fifteen
unit webs start at $-14.5+2j$ mm for $0\le j<15$. At a test rate
of $10^{-8}$ per Å, optical depth 1.45 spends 1.4 in the first
fourteen webs and reaches $x=14$ mm in the last. The expected
distance is $3\times10^8$ Å. Independent review confirmed the
ordered intervals under subtraction.

### Refined concave frame

In the sheared square frame, subtract $y/2$ from $x$ to recover the
unsheared coordinate in mm. At $y=0.5$ mm and $z=0.125$ mm the material
bands have endpoints $-3,-1,1,3$ in that coordinate. Starting at
either $-5$ or $5$ and looking inward gives two visits at distances
$[2,4)$ and $[6,8)$ mm. Subdividing each face triangle into four
leaves these distances unchanged. The 128-triangle shell has 1196
pairs of overlapping closed bounds. Its persisted filter and direct
mesh agree in both directions, and the saved aperture record recovers
the same solid.

Independent review recovered the same collision distance in both
directions. For a synthetic rate of $10^{-7}$ Å$^{-1}$, optical depth
3 spends 2 mm in the first wall and another 1 mm in the second. The
collision occurs at $7\times10^7$ Å including vacuum.

## Saved triangle filters

Each surviving mesh interval $[a,b)$ in mm contributes
$10^7\mu_r(b-a)$ for a rate per Å. Every return retains the same
occurrence $r$. Independent verification rotated an annulus by 90°
about z and the sample around y with cosine 0.8. Both visits agreed
within $9\times10^{-16}$ mm. With depth 1.5 and rate $10^{-7}$ per Å,
the second arm contains the collision at 45,000,000 Å in either direction.
The [signed-volume check](general-mesh-navigation.md#saved-triangle-shells)
covers the placed triangles.

## Resident stack flights

A fresh review of the qualification code at `0997e1f88366` derived the
joint collision law from PENELOPE-2024 §1.4 before inspecting the code.
Let $c$ identify a constituent and channel in visit $j$. Number density
in atoms per cubic Å times cross section in square Å gives
$\mu_{jc}=n_{je}\sigma_{ec}$ in inverse Å. With
$\mu_j=\sum_c\mu_{jc}$, $\tau_j=\mu_j(b_j-a_j)$ and
$H_{j-1}=\sum_{i<j}\tau_i$, the probability of surviving to that
visit and colliding in channel $c$ is

$$
P(j,c)=\exp(-H_{j-1})(1-\exp(-\tau_j))\frac{\mu_{jc}}{\mu_j}.
$$

Zero-rate visits contribute zero probability. In
`src/pyrite/montecarlo/transport/_resident_queue.py`, `_interactions` spends one optical
depth across all visits and uses the second uniform on the selected
owner's constituent and channel rates. Upper ties advance in both
cumulative distributions. Pair production is inaccessible at these
energies. The NumPy regression `test_resident_optical_and_constituent_ties`
uses two one-Å intervals with transmission one half each. The first
interface draw lands at the start of the second interval across vacuum.
The final interface draw escapes.

The reviewer traced a ray from $(0.8,-4,0)$ mm along positive $y$.
With $r$ the STL binary32 representation of $\sqrt{3}/2$, the first
two visits in mm were $[4-2r,4-0.4r)$ and $[4+0.4r,4+2r)$.
The subsequent visits were $[8,9)$, $[11,12)$, $[13,14)$, $[16,17)$
and $[18,22)$. Owners were 3, 3, 0, 0, 1, 1 and 2. Independent linear
interpolation of EPDL reactions 522, 502 and 504 used the prepared
densities and $10^{-8}$ square Å per barn. Inverting the represented
uniform for each visit and selecting each partial-rate midpoint gave
54 exact owner, constituent and channel matches across the two stacks.
The maximum distance error was $3.56\times10^{-15}$ mm.

This rederives the bounded flight law using NumPy. The
[resident history checks](photon-history-queue.md#resident-stack-qualification)
cover device parity separately. The [automatic selection rule](photon-history-queue.md#automatic-selection-for-prepared-assemblies) covers eligible prepared batches.
