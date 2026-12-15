# Directional adjacency on bounded inspection rays

The experimental `general-csg-boundaries` claim covers the changing owner
and one face per changed occurrence on a CPU inspection ray.
This query has no effect on transport or saved identity.

## From intervals to adjacent regions

Use the [bounded Boolean derivation](general-csg-navigation.md) for each
placed leaf's forward interval in mm and the
[ownership convention](../../adr/0025-general-geometry.md#query-and-ownership-contract)
for simultaneous events. At an endpoint $s$ encode the two one-sided
indicators of leaf $i$ in an integer

$$
m_i=I_i(s^-)+2I_i(s^+).
$$

Outside both spans the code is 0, inside both it is 3. Codes 1 and 2
represent exit and entry. Bitwise union, intersection and left AND
complement of right apply the same set operation independently to both
sides. The postfix expression therefore returns both root indicators in
one evaluation. A changing parent requires at least one changing child.
Choose its first changing child recursively. This ignores a coincident
event in an unchanged subtree, including the empty difference of a solid
with itself.

At each distance take the symmetric difference of the previous owner set
and the paths whose roots changed. A singleton gives the forward owner,
the empty set denotes vacuum, and a larger set makes this ray ambiguous.
Initialize from the changes at zero but emit only positive distances.
A touching pair exchanges owners once. An internal union seam contributes
no crossing. The bound of 64 leaves gives at most 128 endpoints per
occurrence. Only equal computed distances tie.

## Face convention

For local ray $q(s)=R^T(o-c)+sR^T d$, a box face or cylinder cap has
equation $q_j=\pm h_j$. Use the endpoint's primitive entry or exit sense
to choose the sign. Skip parallel planes. Reuse the cylinder clipper's
distance shift before comparing plane roots, since rounding can change
when the origin moves. At exact ties use x, y, z order for boxes and
prefer a cylinder cap to the side.

For a sphere take $P=I$. For the cylinder side use
$P=\operatorname{diag}(1,1,0)$. The gradient of
$q^T Pq-r^2$ is $2Pq$. Rotate its unit direction, or the selected plane's
unit axis, into the lab frame and choose the sign with positive dot product
against the ray. This sign convention also applies to subtracted surfaces.
At a contact use the lexicographically first occurrence's face. A corner
normal is a deterministic representative where the surface derivative is ambiguous.

## Limits and checks

The assumptions of the underlying clipper apply. Require finite, resolved
binary64 endpoints and a unit direction. Reject a zero radial direction,
a tangent normal or a reconstructed radius with relative error above
$10^{-12}$. This is a relative resolution requirement of twelve decimal places
on radius for inspection. It bounds the accepted radial residual only. It never
merges distances and cannot bound angular error on a grazing chord.
Use a closer origin for poorly resolved probes. These tests do not prove
global disjointness or general quadric support.

`tests/campaign/test_assembly_crossings.py` checks reversed and reloaded
rotated boxes, a fitted bore, canceled subexpressions, a corner, a
$2^{-40}$ mm gap and overlap, and oblique cap hits. The cap test aims
seeded rays at a centered cylinder. The transverse slope is at most
$0.2\sqrt{2}$, so the cap at 0.65 mm is reached inside radius 0.19 mm.
Four binary64 spacings at the largest 100 mm probe distance allow for
normalization, multiplication and subtraction when reconstructing lab z.

## Independent comparison

The independent check derived the two one-sided indicators separately.
Propagating each through the Boolean expression agreed with the two-bit
evaluation in `_witness`. The rotated surface gradients in `_face` agreed
after choosing the sign with positive projection on the ray. A 14 mm
cube with a 5 mm radius bore, probed 3 mm off axis from 9 mm on either
side of its center, gave distances 2, 5, 13 and 16 mm. The bore normal
components in the transverse plane had magnitudes 0.8 and 0.6 as expected
from the 3–4–5 triangle. The regression module also compares a rotated
clipped cylinder with photon layer and cylinder routes after converting
mm to Å.
