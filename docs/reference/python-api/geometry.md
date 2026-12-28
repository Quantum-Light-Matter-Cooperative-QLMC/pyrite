# Geometry and targets

Construct targets, crystalline cuts, solid bodies, footprints, and filters. See [scene recipes](../python-scene-recipes.md).

The entries below use generated docstrings, signatures, and source links. API support and scientific validation are separate contracts.

```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.geometry.Assembly
   pyrite.geometry.Box
   pyrite.geometry.CSG
   pyrite.geometry.Cylinder
   pyrite.geometry.PhotonSceneInspection
   pyrite.geometry.Placement
   pyrite.geometry.prepare_photon_geometry
   pyrite.geometry.ProfileSlab
   pyrite.geometry.Quadric
   pyrite.geometry.RayCrossing
   pyrite.geometry.RaySpan
   pyrite.geometry.Sphere
   pyrite.geometry.Slab
   pyrite.geometry.Stack
   pyrite.geometry.load_target
   pyrite.geometry.load_filter
   pyrite.geometry.load_filters
   pyrite.geometry.SubstanceRef
   pyrite.geometry.RectangularBody
   pyrite.geometry.Filter
   pyrite.geometry.Slit
   pyrite.geometry.Layer
   pyrite.geometry.Footprint
   pyrite.geometry.BlazedGrooves
   pyrite.geometry.CrystalCut
```

`pyrite.geometry.FilterPlate` is the supported passive plate owner; see its
[generated class reference](../../_autosummary/pyrite.detectors.FilterPlate.rst). Its
`pyrite.detectors.FilterPlate` compatibility import retains identity and
advanced-stable status; neither spelling is a response or acquisition request.

## Experimental entrance slit

Use {py:class}`pyrite.geometry.Slit` in `Scene.filters` with a planar detector.
The plate's outer `size_mm` is ordered along local x and y. Its centred
opening measures `width_mm` along x and `length_mm` along y. Place the entire
plate between source and scoring plane. Other plates may pass through the
opening if the material interiors remain disjoint.

The opening, body, material composition and pose enter observation identity.
The name is a display label. This primary-attenuation model excludes
photon transport and the electron navigator. Promotion needs review of
sampling convergence and measured instrument comparisons. See the
[resolved spectrometer recipe](../../guides/flat-field-spectrometer.md#resolve-the-entrance-slit-by-row)
and [chord validation](../../validation/detectors/slit-aperture-transmission.md).

## Shared bodies and explicit roles

`RectangularBody` describes a solid; `Target` and `Filter` assign its scene role.
For quantity construction, import `Q_` from `pyrite.units`:

```python
from pyrite.geometry import RectangularBody, SubstanceRef
from pyrite.units import Q_

body = RectangularBody(
    SubstanceRef("crystal", "silicon"),
    size=Q_([5, 6], "mm"),
    thickness=Q_(100, "um"),
)
body.size.to("cm")  # detached two-component quantity
body.thickness.to("um")  # scalar quantity
thicker = body.with_thickness(Q_(200, "um"))
wider = body.with_size(Q_([7, 8], "mm"))
```

Semantic inputs require Pint lengths; size has exactly two components and
thickness is scalar. Read-back uses mm. Numeric `size_mm` and `thickness_mm`
fields, positional arguments, sweep paths and serialization remain supported.
Each semantic keyword conflicts with its corresponding numeric spelling;
`dataclasses.replace` uses the numeric fields.

See [body construction and limits](../../reference/python-scene-recipes.md#reuse-bodies-as-targets-and-filters).

## Experimental assemblies

Use `pyrite.geometry` to place reusable solids and assign catalog substances.
This experimental API accepts positive lengths in mm or Pint lengths. A box
takes full side lengths, a cylinder takes radius and full length along local z,
and a sphere takes radius. Each solid is centered at its local origin.

```python
import json
from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Placement, SubstanceRef
from pyrite.units import Q_

foil = Box(Q_([5000, 5000, 10], "um"))
front = Placement(
    "front",
    foil,
    PlanarPose((0, 0, 10)),
    substance=SubstanceRef("crystal", "silicon"),
    role="filter",
)
rear = Placement(
    "rear",
    foil,
    PlanarPose((0, 0, 20), x_axis=(0, 1, 0)),
    substance=SubstanceRef("medium", "aluminum"),
    role="filter",
)
mount = Assembly((front, rear))
saved = json.dumps(mount.to_manifest())
loaded = Assembly.from_manifest(json.loads(saved))
assert loaded.digest() == mount.digest()
filters = loaded.to_filters()
axis = loaded.filter_path("/rear") + ".body.thickness_mm"
assert axis == "filters[1].body.thickness_mm"
```

Pass `filters` to a [planar detector scene](../python-scene-recipes.md)
and use `Sweep(scene, {axis: [0.01, 0.02]})` to change only the rear foil.
The prefix assumes the scene uses precisely these filters in this order.
The resulting sweep uses existing filter validation and observation identities.

With a planar detector, use `Scene(beam, target, detector, assembly=loaded)`
to keep the hierarchy. This experimental keyword accepts rectangular filters
in target-centred lab mm. Omit `filters`. The explicit `scene.filters`
tuple stays empty and `scene.filter_plates` returns the resolved plates.
For the indexed sweep above, use the explicit filters form.

With CPU photon transport enabled, you can also pass a finite cylinder
through `Scene.assembly`. For example, replace the rear box in the example
above with `Cylinder(radius_mm=0.5, length_mm=0.01)` and keep its
`filter` role. The pose normal sets the cylinder axis. The radius and
length are in lab mm. A Boolean combination of cylinders with identical
resolved centres and axes is accepted if it fills one cylinder. Hollow
and stepped profiles are refused. Overlap checks use the enclosing box,
so two nearby rims can fail preflight even when the cylinders are disjoint.

Use `assembly.inspect_photon_scene(scene)` to check this route.
`to_filters()`, `filter_issues()` and `scene.filter_plates` describe the
rectangular adapter only. The photon queue and the detector's centre-ray
attenuation both use circular chords. CUDA and ROCm refuse this shape.

With production photon transport enabled, the aperture checkpoint stores
the assembly manifest without display labels. Reconstruct it with
`Assembly.from_manifest(tally.provenance["assembly"])` after loading the
checked aperture tally. The observation digest includes the hierarchy,
shared definitions and occurrence keys. The primary source digest stays
unchanged. Scenes using explicit filters retain their existing identities.

To nest a group, use `Assembly((Placement("stage", mount, pose),))`.
Local poses rotate then translate into the parent. Root coordinates for
filters are target-centred lab mm. `occurrences()` maps absolute keys such
as `/stage/rear` to the composed placements. Display labels may repeat.
Sibling keys must be unique. Use letters, digits, underscores, dots or hyphens
and start with a letter, digit or underscore. Bind each leaf to a substance
and a role. A placement does not set the crystal lattice cut.

For rectangular Scene filters, assign the `filter` role to a box or an exactly rectangular
Boolean combination of translated boxes. The experimental
[CPU photon route](#track-photons-through-an-assembly) accepts bounded solids
with the `transport` role. Each adapter rejects unsupported assemblies as a whole.

The experimental `pyrite.assembly.v1` JSON object stores a `definitions`
mapping with a `root` assembly. Ordered placements reference definitions by
document-local key. Save the returned manifest to retain sharing and labels.
The digest covers ordered paths, shapes, poses, substance references and roles.
It excludes display labels, definition sharing and catalog contents. Use the
existing simulation identity for scientific replay. Promotion requires stable
file migration, validated additional roles and geometry-specific backend tests.

### Combine solids

`CSG(operation, left, right)` accepts `"union"`, `"intersection"` and
`"difference"`. A difference cuts the right operand out of the left.
The optional `left_pose` and `right_pose` transform each operand into the
combined solid's local frame. Nest expressions to model more complex shapes.

```python
from pyrite.detectors import PlanarPose
from pyrite.geometry import CSG, Assembly, Box, Cylinder, Placement, SubstanceRef

plate = CSG(
    "difference",
    Box((20, 12, 1)),
    Cylinder(radius_mm=0.5, length_mm=2),
    right_pose=PlanarPose((1, 0, 0)),
)
part = Placement("plate", plate, substance=SubstanceRef("medium", "aluminum"), role="transport")
fixture = Assembly((part,))
assert fixture.trace((1, 0, -2), (0, 0, 1)) == ()
visits = fixture.trace((-10, 0, 0), (1, 0, 0))
assert [visit.length_mm for visit in visits] == [10.5, 1.0, 8.5]
```

The first ray passes through the off-center hole. The transverse ray visits
`/plate` twice with a 1 mm vacuum gap. Internal faces of touching operands
in a union produce no extra crossing. Separate placements retain distinct
paths even when touching. Simultaneous means exactly equal binary64 distances.
No fixed tolerance bridges a narrow gap. Avoid features smaller than the
precision available at the chosen coordinates and probe distance.

All operands share the enclosing placement's substance and role. A cavity
can hold another placement. Preview supports up to 64 expanded primitives per
Boolean solid, including repeated uses of a shared definition. The manifest
records the operation, child references and local poses. The Scene filter
adapter accepts translated boxes when every operation yields one nonempty
box. For example, join two halves along a full face or trim a slab off one
end. Gaps, notches and internal voids fail this check. Use identity rotations
for operands. The placement of the entire solid can rotate. The final local
centre, widths and half-widths must be exactly representable in binary64.
The aperture checkpoint retains the authored expression, including operands
that do not change the final box. See the
[geometry claim and limits](../../validation/ledger-transport-background.md#general-csg-navigation).

### Track photons through an assembly

<!-- Autosummary generates the tracker reference from its signature and docstring. -->
```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.montecarlo.transport.photon_histories.track_photon_histories
```

Use `pyrite.geometry.prepare_photon_geometry` for experimental
photon histories. The assembly axes define the tracking frame. For the
drilled plate above, launch a photon at the left edge along positive x.
Convert positions from mm to Å and supply the photon energy in eV.

```python
from pyrite.geometry import prepare_photon_geometry
from pyrite.materials.catalog import load_material_catalog
from pyrite.montecarlo.transport.photon_histories import track_photon_histories

geometry = prepare_photon_geometry(fixture, catalog=load_material_catalog())
result = track_photon_histories(
    position_ang=[[-1e8, 0, 0]],
    direction=[[1, 0, 0]],
    energy_eV=[30000],
    weight=[1.0],
    history_id=[0],
    event_id=[0],
    layers=geometry,
    seed=341,
    photon_cutoff_eV=1000,
    electron_cutoff_eV=1000,
)
owners = [geometry.paths[i] for i in result.interactions["layer"]]
```

Each straight flight spends a single optical depth across the ordered
visits. Both sides of the hole have the same occurrence ID. The queue
tracks scattered and daughter photons. Charged daughters are handed off
in `result.charged`. This route does not run charged transport, coherent
emission or the Scene aperture runner.

By default, the direct tracker uses the configured CUDA or ROCm device
for [qualified batches](../../validation/beam-transport/photon-history-queue.md#automatic-selection-for-prepared-assemblies)
of at least 4,096 photons. Use `backend="cpu"` to force the reference
path. Explicit `backend="cuda"` requests CuPy on either GPU platform
at any size and raises on unsupported input.

Automatic selection requires planar boxes or resolved planar cells,
one unit-weight photon per history, canonical EADL relaxation, both
cutoffs at 1 keV and incident energies above 1 and at most 100 keV.
Materials may contain Al, Si, Cu, Ge, Ga, As, Se, Au and Pb. Smaller
or unsupported batches and ambiguous plane intersections use the CPU.
The device processes up to 8,192 roots per chunk. This selection
applies only to direct prepared photon histories.

The CPU reference supports charged feedback for boxes, resolved
Boolean solids, spheres, quadrics, reviewed STL shells and finite cylinders. A cylinder
can tilt or reverse. Use the local lower cap as the included end
to preserve which cap owns a ray travelling in the cap plane. Pass the prepared geometry as `layers` to
`pyrite.montecarlo.transport.photon_reentry.scene_feedback_stage` and
`pyrite.montecarlo.transport.photon_coupling.track_coupled_histories`.
Use the returned stage as `charged_stage`. Supply the shell material keys
and per-body tables to the stage in `geometry.paths` order. The caller
owns table provenance. Omit extra boxes and footprint dimensions.
A pure union of boxes and cylinders can share one path when every pair
has a resolved gap along a lab axis, a local face normal or a direction
perpendicular to an edge from each bounding box. For example, two
parallel tilted plates can share a path
even if their lab-axis bounds overlap. Touching plates do not qualify
as separate visits.
For a cylinder paired with a box or another cylinder the CPU also
checks the centre line and its projections onto the two local xy planes.
It uses the circular cross section for each cylinder and the actual
half lengths for each box. For example, two parallel
rods of radius 1 mm with centres 2.02 mm apart along a transverse
diagonal qualify even when their bounding boxes overlap. These checks
can miss a gap along another direction.
For Boolean combinations of up to 64 translated box
leaves, the CPU reference also recognizes up to 64 separated boxes.
The whole occurrence can rotate. The local grid requires exact sums of
child translations and agreement with the composed world poses. Keep
face separations resolvable at the scale of the scene. A plug that
exactly refills a cut restores a single charged visit through that box.
A union can join touching or overlapping pieces into one filled box
per separated component. Its internal faces do not restart transport.
The grid reduction requires the leaf count times the number of cells
to be at most 476656. Count cells by multiplying the numbers of intervals
between distinct face coordinates on each axis.
Each resulting centre and half size must be exactly representable in mm.
For example, a slot across the entire width and thickness leaves two
separate bodies. For an axis-aligned partial notch, the CPU per-electron
core joins touching cells during every flight. A track that crosses the
void and enters the same part again starts a new material visit. Rotated
connected grids remain unsupported.
Supply each table once per path. All components report the same occurrence
index in the coupled interaction table.
The charged stage requires orthonormal axes to within $10^{-12}$.
Boolean cylinders with the same resolved centre and axes can also enter
feedback and line scoring when the entire expression fills one cylinder.
For example, intersecting a long narrow rod and a short wide rod keeps
the smaller radius and shorter length. Hollow tubes and drilled plates
can use the CPU ray navigator for feedback. This path also handles
spheres, quadrics and reviewed STL shells. It runs the per-electron
event loop in Python and calls the photon navigator at each step.
Expect higher costs for large meshes. Unresolved entry chords and
ambiguous contacts raise errors. Pure unions of boxes and cylinders
still require one of the reductions above. A reviewed cuboid with
exactly representable local centre and half sizes keeps the compiled
box path.
This interface does not persist a Scene.

For retained CPU runs, a case mapping can supply a prepared geometry
as `abs_layers` to `pyrite.montecarlo.runner.run_case` with
`transport_core="per-electron"`. Match the entrance crystal and composition.
Place the first occurrence with its front bound at sample $z=0$ and
the last with its back bound at `thickness_ang`. Include vacuum gaps
in this depth. Keep all bounds between those planes. Omit the transverse
dimensions or match the first occurrence's full bounding widths in mm.
For multiple occurrences supply `layer_radiators` in occurrence order,
with a crystal record per radiator and `None` for each medium. For
example, a HOPG film and aluminium backing use `[film, None]`.

Touching centred boxes with a common footprint and coaxial cylinders
of equal radius retain the specialized stack path. For separated or
offset bodies, unequal footprints and reviewed STL shells, set
`inelastic_model=None` and `secondary_threshold_eV=None` for continuous
stopping. This CPU reference loop traces the prepared material intervals
in Python. A primary can miss the first occurrence, enter another or
return through a gap. Vacuum advances the flight clock without adding a
material segment. The adaptive monitor and final spectra use the same
geometry and count incident primaries, including misses.

Use the same geometry for fixed-count replay and check `assembly_digest`
in the result. This route requires retained segments and excludes
trajectory capture, streaming and coupled photon transport. The escape
constraints below also apply to adaptive runs.

For CPU line spectra, pass `layers=geometry` to `mc_cxr_spectrum` with
transport boxes, Boolean combinations of boxes, finite cylinders or
closed, embedded STL shells. A ray that stays on an edge or in
a facet plane can be refused even on an extension of an internal cut.
For a cylinder, observe along the axis for a circular shadow. Oblique
views work when the signed transverse offset of the ray from the axis
is constant along the flight, or when the extended rays cross both cap
disks strictly inside their rims for the whole flight. For a flight
inside the cylinder, only the forward cap matters if the source and
the forward exit stay strictly inside the disk. A passive
cylinder also contributes zero when both endpoint rays pass on the
same side of its axis at least one radius away.

For varying side normals, the CPU line scorer splits flights at changes
of face and approximates each curved length by straight sections. It
uses a [mean gradient](../../validation/radiation-physics/xray-in-medium-resonance.md#curved-cylinder-panels)
for the dispersive root on each section. The geometric bounds per cylinder
are 0.01 Å in path length and 0.001 in gradient variation. These bounds
do not set a relative error on spectral bins. If uniform spacing exceeds
the remaining budget, the CPU retries that interval with shorter sections
where curvature is higher. A side contact reaching
tangency or a flight requiring over 4096 sections raises `ValueError`.

Each call scores one crystal occurrence. Set the
integer `layer` on each flight to its zero-based index in `geometry.paths`.
Use the same crystal catalog for preparation and scoring. Express positions
(Å), directions and crystal orientation in the assembly frame. The box
pose rotates the boundary only. Each flight must stay in one continuous
material interval. A Boolean crystal uses one lattice origin and orientation
across all visits. Split a track at gaps and retain its clock and ID.
On each open piece, the CPU scorer cancels parallel entries and exits
across all occurrences with identical ordered element densities, including
Boolean solids. If only the emitting material has unmatched crossings, the scorer
adds its remaining signed path gradients. If any residual face has a larger gradient magnitude than
the sum, the scorer refuses the piece to preserve the critical-angle check.
For example, a second piece of the same crystal can intercept the ray
through a face parallel to the first exit. Its side face can then set the
line energy. For a wedge of another material, the CPU scores each
reflection separately. Each material contributes its own refractive
decrement times its path gradient. The scorer rejects roots near critical
incidence using a [conservative bound](../../validation/radiation-physics/xray-in-medium-resonance.md#mixed-material-escape).
Avoid persistent edge hits and rays in a
mesh supporting plane. The CPU reference partitions at pairwise changes
of face order, so use small meshes.

For coherent scoring with transverse offsets, supply `physical_electrons`
and equally weighted independent histories. Include misses in `Ne`.
Use the realized positions in `r_mid` and the sampled arrival delay on
each row in `t0_ang` (Å of light travel, default zero). Population arrays
such as `initial_t0_ang` do not set row phases. Omit `longitudinal_rms_fs`
for physical pairs. Assembly scoring retains the correlation between
position, delay and the material crossed.

For characteristic radiation on CPU, pass `layers=geometry` to
`pyrite.montecarlo.mc_characteristic_spectrum`. Select rows from one
emitting occurrence and retain the original `Ne`. Set `layer` to its
index and supply its ordered `composition` in atoms per cubic Å.
A cylindrical emitter contributes only the forward distance from each
source point to its exit. The same ray can cross several passive
cylinders. Material behind the source contributes nothing. For oblique
views each ray can enter or leave through a cap. For rays
parallel to the caps the source can cross either cap height. The
lower cap includes the chord and the upper cap excludes it. Overlapping
shadows can have different radii and offsets. The scorer sums their
optical depths along each ray before averaging transmission.
This route integrates the
[nonlinear intensity](../../validation/radiation-physics/characteristic-radiation.md#assembly-escape)
without pruning. It refuses unresolved tangencies and requests beyond
the quadrature budget. These conditions apply to characteristic lines.

For continuous bremsstrahlung on CPU, pass `layers=geometry` to
`pyrite.montecarlo.mc_brem_spectrum`. Select one emitting occurrence
as for characteristic radiation. Keep the original occurrence index in
`layer`, even if a passive absorber comes first. When applying a new
electron cutoff, supply either a single source stopping table or one
table per occurrence in geometry order. For a varying cylinder side
path, the CPU uses [bounded secant panels](../../validation/radiation-physics/segment-escape-average.md#continuum-from-one-assembly-occurrence)
with a path error limit of 0.01 Å per cylinder. Active tangencies and
flights requiring more than 4096 panels are refused.

For sampled hard bremsstrahlung events, pass the same `layers=geometry`
to `mc_hard_brem_event_spectrum` with host segment rows in the assembly
frame (Å). Include the emitter in the assembly. The scorer checks material
immediately upstream of each endpoint and counts all forward visits.
This endpoint rule applies only to the hard-event scorer.

Supply an assembly, a reviewed `stl=` snapshot from `freeze_inspection`, or
both. Use explicit `transport` roles. Place all solids in the same mm frame
with disjoint bounding boxes and keep any aperture outside those boxes.
Analytic occurrences come first in declaration order, then included STL
occurrences sorted by source path. Direct flights need no partition.
Beyond the partition budget the CPU scorer projects each oriented
triangle along the observation ray and sums signed crossing distances.
Contact checks during preparation can take quadratic time.
Triangles may tile a face. STEP display triangles
and cropped periodic profiles are refused. Ambiguous mesh contacts raise
during tracing. Exact mesh predicates scan every triangle on every flight.

Save the input manifests, catalog, source arrays, seed and cutoffs. Check
the reconstructed `geometry.digest` and `geometry.paths` before comparing
histories. The digest binds geometry, assignments and resolved compositions.
It does not cover the source, transport tables or run settings. See the
[flight derivation and limits](../../validation/beam-transport/assembly-photon-flights.md).

### Identify both owners at a crossing

For the drilled plate above, inspect the boundary faces along the same
transverse ray in lab mm.

```python
hits = fixture.crossings((-10, 0, 0), (1, 0, 0))
assert [(h.distance_mm, h.before, h.after) for h in hits] == [
    (10.5, "/plate", None),
    (11.5, None, "/plate"),
    (20.0, "/plate", None),
]
assert hits[0].faces == (("/plate", 1, "side"),)
assert hits[0].normal == (1, 0, 0)
```

Each experimental `RayCrossing` records a positive distance, a lab point
in mm, and the paths immediately before and after it. `None` means vacuum.
A probe starting on a boundary takes the forward owner. It skips the
zero-distance event. A direct handoff lists both faces in path order.

A face key combines the occurrence path, the zero-based leaf index in
left-to-right expression order, and a local face name. The names are
`-x`, `+x`, `-y`, `+y`, `-z`, `+z` for box planes, `-z`, `+z`, `side`
for a cylinder and `sphere` for a sphere. A clipped quadric uses the box
names on its clipping planes and `quadric` on its polynomial surface.
The clipping plane wins an exact tie. Keys survive manifest reload.
Editing the expression can renumber leaves. For tied changes the first
changing child wins at each changing Boolean node. Box corners prefer x,
then y, then z. Cylinder rims prefer a cap. The first listed face supplies
a lab unit normal pointing toward the next owner.

Use `trace()` to diagnose overlaps or inspect profiles. `crossings()`
refuses sampled overlaps, profile slabs and unresolved normals. It only
checks ownership along this ray. See the
[boundary conventions and evidence](../../validation/beam-transport/general-csg-boundaries.md).

### Clip a quadric or plane

Use experimental `Quadric(size_mm, coefficients, include_surface=False)`
for a polynomial cut inside a centered box. Its three full lengths define
physical boundaries. The ten coefficients multiply $x^2$, $y^2$, $z^2$,
$xy$, $xz$, $yz$, $x$, $y$, $z$ and $1$ in that order, in local mm.
A plane has six leading zeros. Keep the negative side. For complementary
cuts, negate all coefficients and set `include_surface=True` on exactly
one side to assign coplanar rays and section points.

```python
from pyrite.geometry import Assembly, Placement, Quadric, SubstanceRef

# Keep the part of the box outside a bore of radius 1 mm.
block = Quadric((6, 4, 4), (-1, -1, 0, 0, 0, 0, 0, 0, 0, 1))
mount = Assembly(
    (Placement("mount", block, substance=SubstanceRef("medium", "aluminum"), role="transport"),)
)
hits = mount.crossings((-4, 0, 0), (1, 0, 0))
assert [h.distance_mm for h in hits] == [1, 3, 5, 7]
```

Place or combine these solids like other CSG operands. The preview rejects
constant polynomials and unresolved chords. Move the origin closer if
two hits round to the same distance or the normal is unresolved.
Plotly and VTK use the sampled Boolean mesh. Production transport and
filter lowering remain unavailable for quadrics. See the
[derivation and limits](../../validation/beam-transport/bounded-quadric-navigation.md).

### Probe an assembly before transport

A CPU preview can use unresolved substance references. With the two foils above,
inspect the lab z axis and sample a section at the front foil's center.

```python
parts = loaded.occurrences()
for span in loaded.trace((0, 0, 0), (0, 0, 1)):
    media = [parts[path].substance.key for path in span.paths]
    print(span.start_mm, span.end_mm, media, span.length_mm)

plane = PlanarPose((0, 0, 10))
labels = loaded.section(plane, x_mm=[-3, 0, 3], y_mm=[-3, 0, 3])
assert labels[1, 1] == 0
assert not loaded.filter_issues()
```

The two material spans are each 0.01 mm thick with a 9.99 mm gap. A
`RaySpan` with multiple paths identifies an overlap along that interval.
For a section image, plot the label array with the first row at the bottom
for increasing y. Nonnegative values index `list(parts)`. Vacuum is −1
and sampled overlap is −2. The same absolute paths identify filter names
in trajectory metadata. Neither a clean image nor a single trace proves
global disjointness. Finite precision can affect nearly coincident faces.

`filter_issues()` lists every shape or role that blocks the filter adapter.
Neither CPU nor GPU transport of general assemblies is enabled by preview.
The existing solver chooses a backend only after lowering supported inputs.

### Inspect an enabled photon scene

For an experimental photon aperture scene built with
`filters=loaded.to_filters()`, call `report = loaded.inspect_photon_scene(scene)`
before running histories. This checks the exact filter order, paths and
bodies, runs production lowering and resource preparation, and checks the
aperture and material regions for overlaps. Preparation can load physics
tables. Unsupported configurations raise the production error.

`report.backend` is the production execution family (`cpu` or `cuda`, the
latter including CuPy on ROCm). `report.charged_feedback` indicates whether
photon-born charges can return through the scene. Primary charges stay in the target by
default. The [CPU continuum option](../../repo-design/compute/photon-aperture.md)
extends target exits through supported filters.

Use `report.saved_box("/rear", record)` with a loaded checkpoint record
containing its case and photon aperture. It checks the saved tally checksum,
case selection and observation digest before returning a copy of the
matching sample-frame body. Boxes store `axes` and `half_extent_ang`.
Cylinders store `frame`, `radius_ang` and `half_length_ang`. Each frame
lists local x, y and z directions as rows. The centre and lengths are in Å
and composition uses atoms per cubic Å.

For the CPU continuum, enable charged feedback and primary re-entry on
a Boolean filter made of translated lab-axis-aligned boxes. Use the
per-electron core. The same grid budget and resolved-cut checks as
for prepared box cells apply. Sample tilt rotates the incoming ray
into this grid. A slot can give several material visits under one
filter ID. Replaying the saved observation reconstructs the occupied
cells from its clipping program.

With `Physics.photon_transport` enabled for the CPU continuum,
`Scene.assembly` also accepts bounded Boolean filters. Curved and
triangulated filters use the CPU ray navigator for charged feedback
and primary re-entry.
Give the drilled plate above a `filter` role and place it between the
source and detector. All material visits to the plate share one occurrence
ID. A ray through the open bore contributes zero plate length; both spans
of a ray that crosses the bore laterally contribute to attenuation.
Conservative filter envelopes must clear the target, each other and the
aperture. `saved_box` returns the sample-frame envelope and a `solid`
clipping program in lab mm. The full authored assembly manifest is stored
with the observation. Replay uses the clipping program to restore the
actual material spans.
A changed physical placement or source invalidates the match. The paths
come from the supplied assembly. Keep its manifest to preserve the original
names, since a rename alone leaves physical identity unchanged.
The spectrum covers the whole aperture. No per-box yield is stored.

For CPU primary re-entry, new aperture records store the nominal target
orientation in `provenance["charged_feedback"]["target_crystal_frame"]`.
Region zero identifies the slab on every return. The record includes the
crystal key, direct or reciprocal axis, roll and miscut in radians, and
target tilt and tilt azimuth in degrees. Mosaic draws are separate.
Positive region IDs index filter bodies starting at one. A body pose
does not imply a crystal cut. Older records retain their source case digest.

### Render a section and a material path

The experimental Matplotlib helper draws the same section and the continuous
path of a horizontal probe. This example deliberately overlaps a copper pin
and a gold insert. Red shows the overlap, gray shows vacuum, and the legend
maps each colored region to its occurrence and substance.

```python
from pyrite.detectors import PlanarPose
from pyrite.geometry import Assembly, Box, Cylinder, Placement, Sphere, SubstanceRef
from pyrite.plots import plot_assembly_section


def body(key, shape, x, y, material):
    return Placement(
        key,
        shape,
        PlanarPose((x, y, 0)),
        substance=SubstanceRef("medium", material),
        role="transport",
    )


fixture = Assembly(
    (
        body("foil", Box((1, 6, 1)), -5, 0, "aluminum"),
        body("pin", Cylinder(2, 5), -1.5, 0.6, "copper"),
        body("insert", Sphere(1.5), 1.1, -0.4, "gold"),
        body("window", Box((1, 5, 1)), 5, 0, "kapton"),
    )
)
fig = plot_assembly_section(fixture, PlanarPose((0, 0, 0)), size_mm=(14, 8))
for span in fixture.trace((-7, 0, 0), (1, 0, 0)):
    if len(span.paths) > 1:
        print(span.paths, span.start_mm, span.end_mm)
```

`size_mm` is the full section width and height. Use `probe_y_mm` to move the
probe and `pixels=(columns, rows)` to refine sampling without changing the ray.
The plot uses the plane's own x and y axes. The returned figure can be saved
or displayed in a notebook.

### Inspect assemblies in 3D

Reuse `fixture` above in a WebGL browser or in ParaView. For the full
example, run the script with `pixi run --locked -e viz python example.py`.
The browser view uses Plotly. Boolean surface extraction also needs
scikit-image. Both are available in the optional viz environment.

```python
from pyrite.plots.plotly.assembly import assembly_figure
from pyrite.plots.assembly_vtk import export_assembly_vtm

view = assembly_figure(fixture, probe=((-7, 0, 0), (1, 0, 0)), resolution=48)
view.write_html("fixture.html", include_plotlyjs=True, config={"displaylogo": False})
export_assembly_vtm(fixture, "fixture.vtm", resolution=48)
```

Open `fixture.html` offline. Drag to orbit, choose an axial view, or switch to
translucent surfaces. Hover for the occurrence path, role and substance.
Click a legend entry to hide that part. The bar below still reports the
original analytic probe from its origin through the last exit, in mm.
Gray marks vacuum and red marks overlapping occurrences.

For a cutaway, open `fixture.vtm` in ParaView, click **Apply**, select
**Slice** and set the origin to (0, 0, 0) and normal to (0, 0, 1).
Compare with the section above. Keep the adjacent directory of VTP files
with the VTM when moving it. Export to a new filename on a filesystem
that supports hard links. The bundle contains geometry in lab mm only.

For a Boolean example, reuse a plate with a 1 mm diameter hole.

```python
from pyrite.geometry import CSG

plate = CSG("difference", Box((20, 12, 1)), Cylinder(0.5, 2))
al = SubstanceRef("medium", "aluminum")
plates = Assembly(
    (
        Placement("front", plate, PlanarPose((0, 0, 3)), substance=al, role="transport"),
        Placement("rear", plate, PlanarPose((1, 0, 6)), substance=al, role="transport"),
    )
)
probe = ((0, 0, 2), (0, 0, 1))
assembly_figure(plates, probe=probe, resolution=64).write_html("plates.html")
for span in plates.trace(*probe):
    if span.paths:
        print(span.paths, span.entry_mm, span.exit_mm)
```

The ray clears the front bore and crosses only `/rear` from 3.5 to 4.5 mm.
Move the origin to (1, 0, 2) to cross only `/front` from 0.5 to 1.5 mm.
Resolution is a multiple of four from 8 to 256. It counts angular divisions
for curved primitives and cells per local axis for Boolean solids.
Small holes can disappear in a sampled surface. Check critical features
with analytic probes. Display meshes do not establish transport eligibility.
See the [3D inspection plan](../../research/instrumentation/general-geometry.md#inspect-a-scene-in-three-dimensions)
for CAD and saved history overlays.

### Convert a finite flat target

Pass a single flat slab to `Assembly.from_slab` without window arguments.
The box at `/target` retains the crystal key and full physical footprint
in the sample frame. Its entrance is at zero. The adapter leaves the
beam, tilt relative to the lab, lattice cut and mosaic settings to the
caller. Infinite flat slabs and sweep dimensions require a separate
choice of finite geometry.

```python
from pyrite.geometry import Assembly, Footprint, Slab

slab = Slab("silicon", thickness_ang=40_000, footprint=Footprint(2, 3))
sample = Assembly.from_slab(slab)
assert sample.trace((0, 0, 0), (0, 0, 1))[0].length_mm == 0.004
```

### Inspect a legacy grooved target

Use the original slab as the source of the crystal key, thickness, pitch
and tilt. This example displays six periods in the sample frame. The
horizontal ray repeatedly exits the material and enters the next tooth.

```python
from pyrite.geometry import Assembly, BlazedGrooves, Slab
from pyrite.plots.plotly.assembly import assembly_figure

slab = Slab(
    "mose2",
    width=None,
    height=None,
    thickness_ang=20_000,
    tilt_deg=35,
    tilt_azim_deg=180,
    entrance_face=BlazedGrooves(20_000),
)
sample = Assembly.from_slab(slab, periods=6, height_mm=0.004)
probe = ((-0.007, 0, 0.00045), (1, 0, 0))
for span in sample.trace(*probe):
    print(span.paths, span.length_mm)
assembly_figure(sample, probe=probe).write_html("grooves.html")
```

The entrance apex at x = 0 fixes the phase. Local +z points into the
target. The preview and periodic ray reference use the same apex, valley
and pitch. Negative x follows the same period convention as positive x.
The finite x and y edges crop the preview. Ignore crossings of those
edges when comparing with the laterally infinite reference. The finite
preview never replaces a simulation target. The crystal reference
identifies the substance only. A sample-to-lab placement and the lattice
frame are separate decisions.

For a sweep, select one resolved case and call
`ProfileSlab.from_case(case, periods=6, height_mm=0.004)`. The mapping
needs `thickness_ang`, `groove_spacing_ang`, `tilt_deg`, `tilt_azim_deg` and
`theta_obs_rad`. To inspect a nonperiodic face, define
`ProfileSlab(((-2, 0), (0, 1), (1, 0.2), (3, 0)), height_mm=2, back_mm=3)`
in mm. Place either solid with an explicit substance and role. The
piecewise-linear front is rendered directly from the knots at any display
resolution. The current profile solid is a standalone placement and
cannot be nested in a Boolean expression.

### Inspect a single STL shell

The experimental inspector reads binary or ASCII STL. Supply the physical
scale from the originating drawing or exporter. For example, use
`mm_per_unit=1.0` for mm, `10.0` for cm or `25.4` for inches.
Check the printed bounds against a known dimension before placing the part.

```python
from pyrite.campaign.stl import inspect_stl
from pyrite.detectors import PlanarPose
from pyrite.plots.plotly.assembly import stl_figure

mesh = inspect_stl("collar.stl", mm_per_unit=1.0)
print(mesh.bounds_mm, mesh.digest())
pose = PlanarPose((0, 0, 0))
stl_figure(mesh, pose=pose).write_html("collar.html")
```

The pose places the **file origin** in lab mm. It does not recenter the part.
To compare with an authored assembly, pass `reference=fixture` to
`stl_figure`. Both surfaces use the same fixed lab axes. Click legend entries
to isolate parts without changing scale. The STL stays unbound, with no
substance, role or effect on reference rays. Changing the source bytes or
scale changes the mesh digest. Placement is recorded separately in the view.

The reader merges exactly coincident vertices and checks for one connected,
closed shell, consistent triangle order, nonzero triangle areas and positive
signed volume. It applies no gap tolerance or automatic repair. An open seam,
reversed face or multiple shells require review in the source model.
Self-intersections and agreement with the original CAD tolerances remain
unchecked. Passing inspection does not authorize transport.

### Compare a section and saved steps

Use a plane in lab mm to cut the placed STL. For a collar spanning
0 to 2 mm in lab z, try a plane at 0.75 mm. Pick a height clear of mesh
vertices. A missed shell or numerically unresolved vertex cut raises an
error. The lines show individual triangle intersections. They establish
neither interior ownership nor a transport boundary.

```python
from pyrite.montecarlo.trajectory_selection import select_trajectories

tracks = select_trajectories("saved.h5", first=2)
plane = PlanarPose((0, 0, 0.75))
view = stl_figure(mesh, pose=pose, section=plane, comparison=tracks)
view.write_html("comparison.html", include_plotlyjs=True)
```

Use **Translucent** or hide the surface to inspect the cut. Both
`assembly_figure` and `stl_figure` accept `comparison`. The title reports
selected versus total material steps. Hover for recorded lineage and layer.
The default `max_segments=10000` includes dashed vacuum legs. Select whole
histories to include those legs. Each step has independent endpoints.

The viewer rotates sample coordinates into lab axes, converts Å to mm
and applies the recorded sample origin (zero for captures without a scene).
A comparison does not establish that the capture belongs to the displayed
assembly. Incompatible recorded units, frames or assembly digests raise an
error. Very small offsets can disappear at overview scale. For a separate
lab Å view, use the [trajectory scene export](../trajectory-workflows.md).

### Experimental CAD functions

Use `pyrite.campaign.cad` to inspect STEP or STL geometry, review material
assignments and prepare supported STEP boxes for filter transport.

<!-- Autosummary generates a reference page for each governed CAD function. -->
```{eval-rst}
.. autosummary::
   :toctree: ../../_autosummary
   :nosignatures:

   pyrite.campaign.cad.inspect_step
   pyrite.campaign.cad.inspect_stl_part
   pyrite.campaign.cad.inspection_report
   pyrite.campaign.cad.binding_template
   pyrite.campaign.cad.freeze_inspection
   pyrite.campaign.cad.trace_inspection
   pyrite.campaign.cad.step_filter_assembly
```

### Review STEP occurrences and freeze an inspection

The experimental `pyrite.campaign.cad` interface accepts trusted,
self-contained STEP files with one reported length unit and one solid
per leaf. A separate converter uses Open CASCADE XDE. Build it on the
conversion host only. For example, on Linux with Open CASCADE 7.9 and
nlohmann/json development headers in the system include directories:

```bash
c++ -std=c++17 -I/usr/include/opencascade scripts/step_xde.cpp -o step_xde \
  -lTKDESTEP -lTKXSBase -lTKXCAF -lTKCAF -lTKLCAF -lTKCDF -lTKMesh \
  -lTKTopAlgo -lTKBRep -lTKG3d -lTKG2d -lTKMath -lTKernel
```

The fixture contains two instances of one 2 × 3 × 4 mm box. Both carry
the label `duplicate`. Use occurrence paths from the report to distinguish
them. The second box turns 90° about lab z and spans x = 7 to 10 mm.
Linear and angular deflections are meshing inputs. Check the resulting
surface against the drawing before accepting any small features.

By default, `inspect_step` waits for the converter without a time limit
(`timeout_s=None`). Pass a positive finite limit in seconds, such as
`timeout_s=60`, to stop a stalled conversion. On timeout, PyRITE kills the
converter, removes the temporary output and raises `ValueError`.

```python
import json
from pathlib import Path

from pyrite.campaign.cad import (
    binding_template,
    freeze_inspection,
    inspect_step,
    inspection_report,
)
from pyrite.materials.catalog import load_material_catalog

data = inspect_step(
    "tests/data/two_instances.step",
    converter="./step_xde",
    chord_mm=0.01,
    angle_rad=0.1,
)
print(inspection_report(data))
review = binding_template(data)
review["assignments"]["/1/1"] = {
    "path": "/holder/front",
    "role": "transport",
    "substance": {"kind": "medium", "key": "aluminum"},
}
review["assignments"]["/1/2"] = {"exclude": "Alignment gauge removed before use"}
snapshot = freeze_inspection(data, review, catalog=load_material_catalog())
Path("inspection.json").write_text(json.dumps(snapshot), encoding="utf8")
```

For a single STL, use `inspect_stl_part("collar.stl", mm_per_unit=1.0)`
from the same module and review its sole occurrence `/1`. The template
requires a unique user path, a catalog substance and a role (`transport`
or `filter`) for each included part. Neither role grants solver access.
For a revised import, `changed_occurrences(old, new)` compares leaf paths,
labels, transforms and tessellations. Review a new template whenever the
source digest or conversion changes, even if the leaf comparison is empty.

Reopen the snapshot using the intended catalog without the source STEP
file or converter. Gray indicates an excluded occurrence. Pass
`comparison=tracks` for the same independent saved steps as above.

```python
import json
from pathlib import Path

from pyrite.detectors import PlanarPose
from pyrite.materials.catalog import load_material_catalog
from pyrite.plots.plotly.assembly import cad_figure

saved = json.loads(Path("inspection.json").read_text(encoding="utf8"))
view = cad_figure(saved, catalog=load_material_catalog(), section=PlanarPose((0, 0, 3)))
view.write_html("inspection.html", include_plotlyjs=True)
```

The snapshot embeds lab-mm transforms and local-mm display triangles.
The source hash, converter version for STEP, units and tolerances travel
with the geometry. Catalog keys are resolved again on display. Shell checks
use exact vertex matching. External references, automatic repair, crystal
cut inference, self-intersection certification and coupled mesh transport
are outside this inspection workflow.

### Prepare STEP filter boxes for transport

The optional converter records analytic bounds for rectangular solids
whose edges follow the definition axes. Occurrences can rotate freely.
Each active occurrence must be reviewed as a filter. For the two boxes
above, start a separate review for a silicon filter scene.

```python
from pyrite.campaign.cad import step_filter_assembly

filters = binding_template(data)
for source, name in (("/1/1", "front"), ("/1/2", "side")):
    filters["assignments"][source] = {
        "path": f"/holder/{name}",
        "role": "filter",
        "substance": {"kind": "crystal", "key": "silicon"},
    }
catalog = load_material_catalog()
reviewed = freeze_inspection(data, filters, catalog=catalog)
assembly = step_filter_assembly(reviewed, catalog=catalog)
Path("filters.json").write_text(json.dumps(assembly.to_manifest()), encoding="utf8")
```

Keep the reviewed snapshot for source provenance. On the worker, read
`filters.json` with `Assembly.from_manifest(json.loads(...))` and supply
`filters=assembly.to_filters()` to the scene. The
[photon preflight](#inspect-an-enabled-photon-scene) checks resources and
physical overlaps. Workers need no STEP reader. To review a revision,
convert it again and regenerate assignments after checking the changes.

Older snapshots without analytic bounds remain usable for inspection.
Reconvert them before lowering. STL, curved solids and bores cannot use
this route. The [placement check](../../validation/beam-transport/step-box-lowering.md)
describes the strict face and edge requirements.

### Use a reviewed STL filter in a CPU photon Scene

For a small insert, assign the inspected STL occurrence a filter
role, a unique path and an explicit catalog substance. The initial placement is the identity. If the part is in a local frame,
set `data["nodes"]["/1"]["lab_mm"]` before creating the binding template.
Its three rows store a right-handed rotation followed by a translation
column in lab mm. A changed placement requires fresh bindings.

```python
from pyrite.campaign.cad import (
    binding_template,
    freeze_inspection,
    inspect_stl_part,
    stl_filter_assembly,
)

data = inspect_stl_part("insert.stl", mm_per_unit=1.0)
bindings = binding_template(data)
bindings["assignments"]["/1"] = dict(
    path="/mount/insert", role="filter", substance=dict(kind="crystal", key="silicon")
)
reviewed = freeze_inspection(data, bindings, catalog=catalog)
assembly = stl_filter_assembly(reviewed, catalog=catalog)
```

Pass `assembly=assembly` to a Scene with CPU continuum
transport enabled and omit `filters`. The adapter tries a compact
plane representation first. It handles up to 64 distinct supporting
planes for a convex shell. A flat face may
contain several outward triangles
with disjoint interiors. The adapter stores one plane per distinct
support when the reduced integer coefficients are exactly representable. A coplanar ray in local coordinates has zero material length.
Keep translations and incidence angles within the resolution of binary64
arithmetic. Direct mesh transport with `prepare_photon_geometry` also
accepts triangulated convex faces.

A concave filter can use rectangular tiles aligned with the local axes.
Split each rectangle into two triangles sharing a diagonal. The product
of the distinct coordinate counts along the three axes must be at most
one million. Above 64 triangles the adapter validates the full grid,
then drops planes that contain no tile. This removes extra cuts from
subdividing a face. If more than ten occupied cells remain above 64
triangles, the compiler combines them into rectangular blocks. It starts
at the first remaining cell in coordinate order and extends along x,
then y, then z while every added cell contains material. This greedy
cover can use up to ten blocks. If it needs more, the compiler tries
each axis order to group identical cross sections. A perforated plate
can store the same row of holes once for several strips. If grouping
occupied cells fails, the compiler tries subtracting grouped voids
from a six-plane envelope. A 14 by 14 array of identical square
through holes fits this way. The resulting
expression must fit in 64 plane uses. The searches do not guarantee a
minimal expression.
All stored centred cuts must be exactly representable. Each block owns its
lower faces and excludes its upper faces. A square frame can therefore
produce two visits under one path. Direct CPU photon flights also accept
these tiled shells after contact checks.
Direct triangle probes still refuse ambiguous coplanar contacts.

For other concave shapes the adapter partitions an outward closed
surface along its face planes. The bounded partitioner checks at most
4096 triangles and 4096 pairs whose closed axis-aligned
bounds overlap in local coordinates. Even a single point of contact
counts. The partitioner accepts up to 64 distinct oriented face planes.
It rejects self-intersections and
limits the persisted Boolean program to 64 plane uses. If the sum
across cells exceeds 64, the compiler stores common initial cuts once.
Previously accepted programs retain their original form. Triangle
order can affect this budget. The plane representation requires exactly
representable reduced coefficients. A cell owns a plane when
the first nonzero component of its outward local normal is negative.
The same partition supports CPU crystal line escape through repeated
visits for both tiled and irregular shells. Line escape counts shared
initial cuts once toward its 64-plane budget. It evaluates the original
cells and combines their intervals before attenuation.

When the compiler exceeds its plane, triangle or contact budget, or
cannot represent a plane exactly, the manifest stores the local triangles
in mm and the rigid placement. This path validates the entire connected,
outward shell, including all candidate triangle contacts, on preparation
and assembly reload. The contact check can take quadratic time. Each
ray scans every triangle with exact signed-volume predicates. Coplanar
contacts and ambiguous edge or vertex hits raise an error. Use
`Assembly.trace` for spans. Surface normals from `Assembly.crossings`
are unavailable for these filters. CPU feedback can use these same
triangles. Direct transport and line scoring accept a reviewed transport
snapshot after full contact checks.

The assembly manifest stores the plane program or the triangle shell.
A worker can reload it with `Assembly.from_manifest` without reading
the STL. Use the original reviewed snapshot for source provenance and
repeat the review when the part changes. The aperture checkpoint pins
the clipping program and composition. Device transport remains
unsupported for these plane intersections.

For charged feedback with rectangular STL filters, use
`stl_filter_assembly(reviewed, catalog=catalog, as_boxes=True)`. Each included
shell must meet the local cuboid conditions above. This option stores
ordinary `Box` placements with analytic boundary ownership and the same
identity as equivalent authored boxes. Other shapes raise an error.


### Trace a reviewed mesh alongside analytic solids

Use the saved inspection from the preceding example. The first instance
occupies x = 0 to 2 mm. The second was excluded during review.

```python
from pyrite.campaign.cad import trace_inspection

spans = trace_inspection(saved, (-1, 1, 3), (1, 0, 0), catalog=load_material_catalog())
assert [(s.paths, s.length_mm) for s in spans] == [
    ((), 1.0),
    (("/holder/front",), 2.0),
]
```

This experimental CPU probe rechecks the snapshot and catalog, then scans
every triangle. Use it for small fixtures. Pass `reference=assembly` for
analytic parts in the same lab frame, with distinct paths. The first span
gives the forward owner at the origin. Empty paths mean vacuum. A miss
returns no spans. Adjacent material spans identify direct handoffs.
A path may recur after a gap.

The mesh calculation uses exact rational predicates on stored coordinates.
Analytic spans retain their binary64 endpoints. The probe refuses overlaps,
ambiguous edge contacts, coplanar intersections and distances that collapse
on conversion to mm. It tests the entire mesh line, including behind the
origin. See [mesh reference limits](../../validation/beam-transport/general-mesh-navigation.md).
A successful probe cannot certify a mesh for transport.

## Crystal cuts

`CrystalCut` sets the lattice orientation relative to a flat slab's entrance
face. Target tilt moves face and lattice together. See the
[cut convention and limits](../../reference/python-scene-recipes.md#crystal-cuts).

Keyword-only `roll`, `miscut` and `miscut_azimuth` take explicit scalar
plane-angle quantities, for example
`CrystalCut(surface_hkl=(1, 0, 1), miscut=Q_(0.1, "rad"))`. Each conflicts with
its `*_deg` spelling, reads back as a fresh degree quantity and is replaced by
`with_roll`, `with_miscut` or `with_miscut_azimuth`; the `0 <= miscut < 90°`
limit is unchanged. Nested paths such as `target.cut.miscut` work in sweeps and
optimization studies.

## Layer rotation quantities

`Layer("silicon", 2000, azimuth=Q_(0.125, "turn"))` sets the layer's rotation
relative to the entrance film to 45 degrees. `layer.azimuth` returns a fresh
scalar quantity in degrees; `layer.with_azimuth(Q_(-90, "degree"))` replaces it.
Signed angles and multiple turns retain their configured values. Inputs require
explicit finite plane-angle quantities: bare numbers, dimensionless quantities
and solid angles are refused. Matching `azimuth` and `azimuth_deg` keywords
conflict even when they specify the default zero angle.

The positional/numeric `azimuth_deg` field, `dataclasses.replace`, layer records
and lowering retain degree magnitudes. Indexed sweep and optimization paths
can target `target.layers[1].azimuth` through the owning replacement method.
See [quantity parameter paths](../optimization-studies.md#quantity-parameter-paths).

## Target tilt quantities

`Slab`, `Stack` and the body-role `Target` accept keyword-only `tilt` (polar) and `tilt_azimuth`
plane-angle quantities (scalar for `Target`, scalar or one-dimensional sweep
otherwise):

```python
from pyrite.geometry import Slab
from pyrite.units import Q_

slab = Slab(
    "hopg", 2000, width=None, height=None, tilt=Q_([0.5, 0.7], "rad"), tilt_azimuth=Q_(180, "deg")
)
slab.tilt  # fresh degree quantity, shape (2,)
steeper = slab.with_tilt(Q_(60, "degree"))
```

Read-back returns fresh degree quantities in configured order, without wrapping
signs or turns. Bare numbers, dimensionless quantities and solid angles are
refused; each keyword conflicts with its numeric spelling even at the default.
The zero-tilt and 90° azimuth guards apply unchanged. `Stack.on_substrate`
forwards both keywords. Numeric `tilt_deg`/`tilt_azim_deg` fields, positional
arguments, `dataclasses.replace`, cases and lowering keep degree magnitudes;
sweep and optimization paths can target `target.tilt` and `target.tilt_azimuth`.

## Groove spacing quantities

`BlazedGrooves(spacing=Q_(2, "um"))` requires a scalar length quantity.
`grooves.spacing` returns a fresh quantity in angstroms; use
`grooves.with_spacing(Q_(1, "um"))` for replacement. Import `Q_` from
`pyrite.units`. Legacy positional `spacing_ang` values, numeric records and
geometry lowering retain their existing units and behavior. Supplying both
spellings raises `TypeError`; `dataclasses.replace` uses `spacing_ang`.

Slab transverse dimensions are full widths, supplied as paired Pint lengths:
`Slab("hopg", width=5 * ureg.mm, height=5 * ureg.mm)`. Set both to
`None` for an infinite slab. The `Slab(footprint=None)` spelling and the
quantity-valued `Footprint.width` and `Footprint.height` keywords and
properties were removed in 0.29.0; `Footprint` dimensions remain available for
`Stack` through `width_mm`/`height_mm`.

## Named target definitions

`load_target(name, catalog=catalog)` returns an existing scalar `Slab` or
`Stack` from the selected catalog's `targets` table. Omitting `catalog` uses
the selected default catalog. Definitions resolve runnable entrance-material
recipes to their crystal key and validate underlying stack layers in the
crystal/medium namespace. `load_filter(name)` returns one named `FilterPlate`;
`load_filters(name)` returns an ordered tuple for a plate or sequence. See the [target preset schema](../../repo-design/materials-catalog-schema.md#named-targets).
