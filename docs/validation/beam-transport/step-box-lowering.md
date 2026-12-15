# STEP box placement in the filter scene

## Independent derivation

[ADR-0025](../../adr/0025-general-geometry.md) separates definitions from
placements. Require a valid bounded solid with six rectangular planar
faces, straight edges and eight corners forming the Cartesian product
of finite endpoint pairs $a_i<b_i$ in mm. Write each local point as
$x=m+u$ with $m=(a+b)/2$ and $|u_i|\le (b_i-a_i)/2$.

For a dimensionless rotation $R$ with $R^TR=I$ and $\det R=1$, apply
the occurrence placement $y=Rx+t$. Then

$$
y=c+Ru,\qquad c=Rm+t,\qquad u=R^T(y-c).
$$

The axes are the columns of $R$. Each full side length $b_i-a_i$
survives because rotation preserves norms. Parent after child gives
$R=R_pR_c$ and $t=R_pt_c+t_p$. Resolve substance and path per
occurrence even when definitions repeat. Identity placement preserves
the centre. A quarter turn about z swaps the projected x and y widths.

For $a=(1,2,3)$, $b=(3,6,9)$, a positive z quarter turn and
$t=(10,20,30)$, the centre is $(6,22,36)$, local lengths are
$(2,4,6)$ and lab spans are $(4,2,6)$, all in mm.

## Checks

The converter reads each placement into the lab frame. The Python adapter
uses columns three and one for the normal and x axis. The two copies in
`tests/data/two_instances.step` give x chords of 2 and 3 mm at y = 1 mm
and z = 3 mm after a JSON round trip. The worker receives analytic boxes.

An independent negative probe tilted a supporting plane while retaining
all eight vertices. Edge and face types plus corners alone falsely
admitted that solid. The converter now checks the supporting planes and
lines against the vertices. The tilted plane and tilted line regressions
in `tests/campaign/test_cad.py` both reject box lowering. The display
mesh provides a consistency check only. This scope excludes tessellated
transport, rounded corners, holes and arbitrary orientation within a
definition.

Verdict **rederived** for the transferred XDE solid. The verifier also
checked a displaced plane. During import, XDE may reconcile conflicting
raw entities. This check cannot establish consistency of the original
file before transfer.
