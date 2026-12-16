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

For an outward triangle with vertices $a,b,c$, every other vertex $v$
must satisfy

$$
[(b-a)\times(c-a)]\cdot(v-a)<0.
$$

The sign places all remaining vertices inside the supporting plane. The
determinant scales as length cubed, so a positive unit conversion preserves
its sign. Each triangle is then a full convex hull facet. Since every edge
of the reviewed closed manifold has two incident facets, no adjacent hull
facet can be missing. A tetrahedron needs only the opposite vertex test
on each face. Coplanar subdivisions fail the strict inequality.

## Comparison and numerical check

`_check_convex` rejects nonnegative determinants for nonincident vertices.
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
