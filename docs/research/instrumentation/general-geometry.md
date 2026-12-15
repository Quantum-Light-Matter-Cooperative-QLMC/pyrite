# Building and running a general geometry scene

**Design proposal.** [ADR-0025](../../adr/0025-general-geometry.md) accepts
the direction. The names, examples and file schema below illustrate a proposed
interface. For runnable code today use the [geometry reference](../../reference/python-api/geometry.md).
The initial internal navigator handles one interval per convex region.

## Start with the experiment

Consider a crystal at the beam entrance, a movable plate with a hole, and
a detector downstream. An electron can leave the crystal, scatter in the
plate and return. A photon can cross the bore or the metal. Moving the plate
must update transport, escape, the preview and the labels on recorded
crossings together. Changing the detector's electronic response should leave
the particle trajectories reusable when the acquisition permits it.

Offer three entry points that resolve to the same physical description.

* **Existing scenes** keep `Scene(beam=..., target=..., filters=..., detector=...)`.
  Continue using the specialized solver for an ordinary stack. An additional
  assembly is opt-in. Give the existing target a reserved path and derive its
  placement from the same entrance frame as today.
* **Python construction** uses immutable descriptions in `pyrite.geometry`.
  Keep dimensions scalar. Sweeps replace one named field on an occurrence,
  such as plate translation, without mutating its siblings.
* **File construction** reads a versioned manifest and optional content-addressed
  assets. The same validator and resolver run for scripts, profiles, previews
  and remote submissions. A GUI can write this manifest later.

### Build a plate and reuse it

Run the [offset plate preview](../../reference/python-api/geometry.md#inspect-assemblies-in-3d) today.
The proposed full-scene Python spelling uses full lengths in mm. A cylinder's axis is
local z. Solids are centered at their local origin. The longer cutter avoids
coincident end caps. The example assumes an existing target thinner than 2 mm
at the origin and an explicit catalog reference supplied as `aluminum`.

```python
blank = Box(size_mm=(20, 12, 1))
bore = Cylinder(radius_mm=0.5, length_mm=2)
plate = Difference(blank, bore)
holder = Body(solid=plate, substance=aluminum)

parts = Assembly(
    placements=[
        Place("front", holder, pose=Pose.xyz_mm(0, 0, 3)),
        Place("rear", holder, pose=Pose.xyz_mm(1, 0, 6)),
    ],
    roles={"front": TransportBody(), "rear": TransportBody()},
)
scene = Scene(beam=beam, target=target, assembly=parts, detector=detector)
report = inspect_geometry(scene)
report.trace(origin_mm=(0, 0, 2), direction=(0, 0, 1))
```

The trace passes through the first hole. It enters the rear plate after
3.5 mm and leaves after 4.5 mm. A ray at x = 1 mm reverses which plate
it hits. This pair catches a common placement error even if the total
metal length looks right. A reverse trace starting downstream must visit
the same physical intervals in reverse order.

Start with boxes, full finite cylinders and spheres. Add tubes, cones,
wedges and extruded polygons where a native primitive improves accuracy or
cost. Use union, intersection and difference for combinations. Each operand
has a local pose. Keep unbounded planes as half-space construction tools.
Require explicit finite bounds for a general assembly, with dedicated
exceptions for existing infinite stacks and periodic targets. A cavity
formed by subtraction is empty unless another placement fills it.

### Identify what each object means

| Description | Owns | Example change |
| --- | --- | --- |
| Solid | Local boundary, dimensions, CSG or prepared mesh reference | Enlarge the bore in all copies |
| Body definition | Solid and one resolved substance or explicit void | Replace the metal for all uses |
| Placement | Unique sibling key, referenced definition and rigid pose in its parent | Translate only the rear copy |
| Assembly | Named placements and nested reusable assemblies | Move a whole instrument together |
| Binding | Occurrence path, role, optional crystal cut and object reference | Use one insert as a radiator |
| Observation | Scoring surface or region selection and response | Count crossings at the rear exit |

A definition may be shared. Its instances have distinct paths such as
`/stage/left/foil` and `/stage/right/foil`. Require unique keys within a
parent, reject cycles and retain display labels separately. A repeated
placement expands to stable indexed paths. Preserve an instance transform
and reuse solid data. Bounded arrays should eventually admit procedural
indexing without allocating a copy of every triangle.

Use a right-handed sample frame. A pose maps local coordinates into its
parent by rotation followed by translation. Compose parents outside children.
Transform a direction with rotation alone. Convert lengths to Å once at
lowering. Reject shear, accidental reflection and nonuniform scale in poses.
Importers must resolve units and any required axis conversion explicitly.
A crystal cut gives the lattice frame **relative to the body**. Rotating the
placement rotates both. Changing the cut alone leaves the boundary fixed.

Follow [ADR-0016](../../adr/0016-target-filter-body-components.md) for
substances and roles. Reuse `SubstanceRef` and existing body adapters. Keep
catalog target recipes separate from crystal and medium keys. Bind a physical
volume once. A transport body participates in the selected interactions,
including scattering and any permitted radiation. A target adds source
semantics. A ballistic filter belongs to the downstream approximation.
A scoring surface samples crossings without adding material. A housing and
its sensitive face may share a placement frame. Refuse a second attenuation
pass through an already tracked housing. A passive label cannot turn off
physical interactions in a coupled simulation.

Initially keep one primary target. To use a CAD insert as that target,
allow `Scene.target` to reference one assembly occurrence with an explicit
target binding. Do not instantiate a second copy from its recipe. Check shape,
dimensions, substance and cut against the selected model. If the requested
emission model only supports slabs, an arbitrary CAD solid must fail admission.
Allow replacing that occurrence with an exact analytic foil at the same
datum, with an explicit extent comparison and a recorded change of shape.

## Import a mechanical assembly

Prefer **STEP (.step or .stp)** for assemblies. Evaluate an optional
[Open CASCADE XDE reader](https://dev.opencascade.org/doc/refman/html/class_s_t_e_p_c_a_f_control___reader.html)
in a conversion environment. Keep CAD libraries out of the solver environment.
Support STL as a single closed shell with explicit units and a user-assigned
key. Require a sidecar for a set of STL files. Consider GDML for exchange
with detector simulations after the supported solid subset is documented.
Treat unsupported geometry as a conversion error with a path and reason.

1. **Inspect before binding.** List definitions, occurrences, source identifiers,
   units, transforms, bounding boxes, volumes and warnings. Preserve repeated
   parts. Report sheets, cosmetic details and missing external references.
   Imported names, colors and material strings are hints for the operator.
2. **Bind explicitly.** Generate a manifest template with unassigned entries.
   Use exact occurrence keys scoped to a source digest. A definition default
   may cover many instances. Require an explicit override for exceptions.
   Reject conflicting rules, unmatched selectors and unbound solids. A
   deliberate exclusion records its reason and appears in the report.
3. **Prepare geometry.** Keep recognized analytic shapes only after checking
   their dimensions and boundary deviation. Otherwise tessellate once with
   declared chord and angular tolerances. Share interface triangles and record
   adjacent volumes. Check winding, manifold edges, closed shells, containment,
   self-intersection, gaps, overlapping interiors and any loss of small features.
   A CAD repair creates a new artifact and a before/after report.
4. **Review and freeze.** Show a section through the beam, per-material lengths,
   feature sizes and the final binding table. Store canonical geometry, the
   source and conversion digests, and the mapping from IDs to user paths.
   Reimport produces a diff of moved, replaced, split, removed and added parts.
   Require review of changed bindings. Never match by traversal ordinal alone.

An illustrative manifest for two occurrences of the same part follows.
The converter issues the occurrence keys. User paths remain stable across
reviewed revisions. The digest and medium key are placeholders.

```toml
schema = "pyrite.geometry.v1"

[asset.fixture]
file = "fixture.stp"
sha256 = "<source digest>"
chord_tolerance_mm = 0.001

[[binding]]
occurrence = "fixture/holder/insert-A"
path = "/mount/front"
medium = "<catalog key>"
role = "transport"

[[binding]]
occurrence = "fixture/holder/insert-B"
path = "/mount/rear"
medium = "<catalog key>"
role = "transport"
```

For a 1 µm foil the illustrative 0.001 mm chord tolerance equals the whole
thickness. Reject that conversion unless the foil is represented exactly or
a tighter bound resolves it. Test the projected error at grazing incidence,
where a small normal offset can move the crossing a long distance. Converge
the observable as well as the mesh. Preserve the source geometry separately
from any decimated display mesh.

## Lessons from other transport programs

These are design tradeoffs for PyRITE. The cited systems serve different
workloads.

| Precedent | Adopt | Avoid in PyRITE |
| --- | --- | --- |
| [Geant4 physical volumes](https://geant4.web.cern.ch/documentation/pipelines/master/bfad_html/ForApplicationDevelopers/Detector/Geometry/geomPhysical.html) | Separate shape, reusable material-bearing definition and physical placement. Compose local frames. | Geant4 permits repeated names. A label alone cannot identify which copy emitted a photon. Use occurrence paths. |
| [PENELOPE PENGEOM, geometry modules and cloning](https://www.oecd-nea.org/upload/docs/application/pdf/2020-10/penelope-2018__a_code_system_for_monte_carlo_simulation_of_electron_and_photon_transport.pdf#page=276) | Reuse quadric surfaces and transform modules together. Make shared boundaries explicit. | Keep transformation exceptions and surface numbering out of user scripts. Express a stationary datum in its parent frame. |
| [MCNP 6.3.1, cells, universes and lattices](https://mcnp.lanl.gov/pdf_files/TechReport_2024_LANL_LA-UR-24-24602Rev.1_KuleszaAdamsEtAl.pdf#page=297) | Reuse a filled subassembly and describe material domains with Boolean sets. | Numeric surface references and nested transforms are difficult to audit after edits. Provide named expressions, resolved transforms and a point query. |
| [OpenMC geometry](https://docs.openmc.org/en/latest/usersguide/geometry.html) and [DAGMC metadata](https://svalinn.github.io/DAGMC/usersguide/codes/openmc.html) | Combine analytic and CAD regions and allow explicit material overrides. | An embedded name must not silently select a different catalog or assign a crystal cut. Preserve the resolved binding and catalog digest. |
| [OpenMC overlap diagnostics](https://docs.openmc.org/en/v0.12.0/usersguide/troubleshoot.html) | Provide boundary debugging and reproducible failed histories. | A sampled picture can miss a narrow overlap. Require topology and analytic checks alongside sampled probes. |

## Compile once and run on the selected backend

**Preparation.** Resolve the assembly and role adapters in campaign code.
Keep material lookup, interaction tables and geometry buffers separate.
Build a deterministic ID table ordered by canonical path, with one mapping
back to source occurrence and definition. Persist this table alongside
trajectory region IDs. Store the physical geometry, units, selected substance
data, active roles, crystal frames and numerical approximation policy in
scientific identity. Keep file location, display color, viewer settings,
GPU pointers and BVH layout out. Record execution backend and precision for
reproduction. Keep old keys absent when the assembly feature is unused.

**Lowering.** Compile shape tags, parameter ranges, inverse transforms,
surface IDs, region adjacency, CSG operands and conservative bounds into flat
arrays. Keep material, radiator and detector references as separate indices.
Distinguish the exterior from an explicit void. A ray leaving a body can
enter another body across vacuum. Terminate only when no reachable material
or relevant scoring surface remains. An assembly groups transforms and
provides bounds. It displaces no material. Initially reject intersecting
placements. Explicitly subtract an insert from its host before filling it.

**Traversal.** Retain the current dense forward intervals as an oracle for
small convex scenes. For CSG, keep an ordered stream of signed surface
crossings. Evaluate membership before and after each tied group. Internal
seams that leave ownership unchanged produce no physical event. A shell
can yield two spans with one region ID. Preserve their order for collision
inversion and sum only for observables that need total lengths. Use an
independent CPU implementation to check point membership, normals, distance
and both region IDs. Return diagnostic state on ambiguity or overflow.
Never turn an exhausted traversal budget into particle escape.

**Device execution.** Upload shared solid data once per prepared scene.
Use instance bounds over shared per-solid BVHs, local origins for precision
and separate queues when mesh work diverges from analytic work. Keep the
dense oracle for small batches. A production nearest-hit kernel should use
bounded per-ray storage. Count and prefix-sum variable-length escape segments
or stream them directly into the consumer. A retry resumes from the original
ray and RNG counter before tally commits. Require an explicit reason when
automatic dispatch selects CPU. An explicit unsupported GPU request fails
before the run. Qualify backend, shape, precision and physics route together.
Use the [device comparison policy](../../adr/0025-general-geometry.md#device-and-qualification-policy)
before enabling a faster default.

**Transport and scoring.** A geometric crossing competes with the current
physics step. Preserve elapsed time through gaps, secondary ancestry, original
primary normalization and residual optical depth under the appropriate flight
law. A numerical face cannot create a new random draw, a new particle or a
new coherent source. Keep lattice orientation, phase and attenuation ownership
with their existing physics owners. Distinguish a visit from a physical
crystal. Qualify re-entry coherence separately before admitting that mode.
Attach crossing records to observations by occurrence and face, with a stated
direction and first-crossing or all-crossings policy.

## Migrate blazed targets through shared navigation

Keep `Slab(entrance_face=BlazedGrooves(...))` as a concise authoring form.
A blaze is a periodic instance of a piecewise-linear profile. Use the same
navigation queries for uneven pitch, an asymmetric notch, a flat entrance
and a periodic blaze. The [finite preview](../../reference/python-api/geometry.md#inspect-a-legacy-grooved-target)
already exercises the profile with CPU rays and sections. It is an inspection
window only.

1. **Compile the physical domain.** Store one unit cell in sample coordinates,
   period and phase separately from the macroscopic footprint. Convert lengths
   once at the interface. Keep the original launch phase independent of the
   footprint coordinate. For an infinite repetition, locate the active cell
   by floor division, including negative x. Advance across cell seams in
   ray order. An unchanged region at a seam produces no event. Detect a
   repeated state on a parallel trapped ray and report an unbounded path.
   Skipping complete cells requires a certified bound on the front.
2. **Share the interaction loop.** All backends consume ordered changes of
   region, distance, face and material. Compare the next true boundary with
   the sampled interaction using the same tie policy. Advance time through
   vacuum while preserving unused optical depth. Re-locate secondaries using
   their outgoing directions. Artificial seams consume no random numbers.
   Test shell interactions, radiation, backward re-entry and continuation
   against the same histories, including vacuum energy closure.
3. **Share scoring and scheduling.** Compute attenuation across every
   material visit. Use the existing single-direction blaze escape formula
   as a reference within its angular assumptions. Retain transverse offsets
   and phase continuity. Compare per-line, batched and streamed scores on
   identical tracks. Verify block partition invariance, adaptive estimates,
   table accuracy, memory and wall time for the same profile and irregular
   scenes. Dispatch on supported navigation and physics capabilities.
4. **Retire specialized paths only after parity.** Preserve the legacy
   identity and explicit refusals during migration. Include apex and valley
   ties, nearly parallel rays, multiple periods in both directions, a flat
   limit, nested poses and replay. Measure performance on pinned hardware.
   Keep an optimized periodic navigator behind the common interface if
   justified. A new runner per target shape would duplicate this work.

## Inspect a scene in three dimensions

**Decision for inspection.** Use [Plotly](https://plotly.com/python/is-plotly-free/)
for an interactive browser view and [ParaView](https://www.paraview.org/license/)
for desktop inspection of VTK blocks and recorded histories. Both are free.
Plotly's MIT-licensed library can produce a [standalone HTML file](https://plotly.com/python/interactive-html-export/)
without a service account. ParaView uses a BSD three-clause license. A
recipient can open the HTML without installing PyRITE. A headless solver
needs neither a display server nor a visualization session.

The [working 3D example](../../reference/python-api/geometry.md#inspect-assemblies-in-3d)
covers authored solids. This section also defines the future CAD and
trajectory behavior. Keep the distinction visible in every viewer.

### Why these tools

| Tool | Best use | Cost and decision |
| --- | --- | --- |
| Plotly WebGL | Rotate an assembly, isolate a part, compare a ray with a section and send a portable view | Reuses the optional plots stack and camera controls. Browser memory, transparency sorting and trace count limit large assemblies. Default quick view. |
| ParaView | Inspect large recorded datasets by block, clip, slice and threshold in physical coordinates | Separate desktop installation. Reuses the existing VTK trajectory workflow. Preferred detailed view. |
| PyVista | Programmatic inspection, VTK reader tests and future scripted snapshots | Useful in the existing optional viz environment. A second mandatory Python renderer would duplicate VTK installation and graphics setup. |
| Dedicated CAD viewer | Review the original assembly tree, annotations and exact CAD faces before conversion | Retain for engineering review. It does not know the resolved PyRITE roles, cuts, scoring surfaces or histories. |

### One source of geometry

1. Resolve an immutable snapshot. Keep one stable path per occurrence, the
   definition digest, substance namespace and key, role, frame, pose, bounds
   and approximation policy. Snapshot the catalog digest and scientific case
   separately at simulation time. Use paths for selection, never mesh order,
   triangle IDs or colors. The display palette can repeat.
2. Generate each local primitive in binary64. Boxes have twelve triangles.
   Cylinders use two rings and cap centers. Spheres share pole vertices.
   For a circle of radius r with n divisions, the maximum radial chord error
   is $r(1-\cos(\pi/n))$. Choose n to resolve the feature being inspected.
   This circle bound does not certify sphere facets or sampled Boolean surfaces.
3. For a Boolean tree, compute conservative bounds in the solid frame.
   Union combines extents, intersection clips them and subtraction keeps the
   left bounds. Sample the same membership function as the section probe on
   a cell-centered grid, pad with outside samples and extract the half-level
   with marching cubes. Label the grid resolution. Refuse empty sampled
   surfaces. A lost hole can still leave a plausible solid. Compare two
   resolutions and run analytic rays through every critical aperture.
4. Apply each composed placement once. Emit lab mm to both renderers.
   Save the display resolution in figure or file metadata independently
   of simulation identity. Preserve outward winding and reject unsupported
   types. Never use display triangles for collision, containment or optical
   depth.
5. For future CAD inputs, reuse verified converted surfaces where possible.
   Cache by source digest, converter version and tessellation policy. A
   decimated copy must retain a reverse map to source faces and volume IDs.
   Display both a coarse overview and selected full-resolution blocks.
   Preserve shared faces during simplification and flag unavailable metadata.

### Interaction and interpretation

Start with an orthographic overview at equal physical scale. Offer axial
presets and free orbit. Select a path in the legend to hide or isolate it.
Hover identifies its role and catalog reference. Transparency is a visual aid.
Use the analytic ray endpoints and section labels to decide what a ray crosses.

In the browser the path strip measures distance from the probe origin through
the last exit. It retains vacuum, repeated visits and overlaps even if a
surface hides the probe. Hiding a part changes the picture only. To compare
a modified assembly, rebuild it and repeat the query. For a suspect region,
take two perpendicular sections through the reported point, then trace in
both directions. A narrow feature can fall between pixels in both sections.

A future linked inspector should select by path from the tree, mesh, ray
interval or saved event. Highlight all four views, show local and lab
coordinates, and distinguish the geometric normal from the lattice frame.
Provide explicit visibility switches for crystals, external volumes,
detector faces, beam axes, selected tracks and diagnostic overlays. Distinguish
original CAD, converted surface and analytic replacement. Separate color
scales for categorical material and continuous deposited energy avoid
suggesting that a material color measures intensity.

### Recorded tracks and scale

Use the [trajectory capture contract](../../reference/trajectory-workflows.md)
for saved histories. Keep a laboratory overview in mm and a linked close-up
in Å, with a labeled focus origin. One mm is $10^7$ Å. Apply the stored
sample-to-lab rotation before adding the laboratory origin. A close-up
already in lab Å needs unit conversion alone. Do not rotate it twice.
Rebase coordinates in binary64 before sending small offsets to WebGL.
Use independent camera ranges for the two scales. Never inflate a thin
foil to make it visible without labeling the exaggeration.

Require compatible case, assembly, unit and frame metadata before presenting
a track as belonging to a scene. Reject mismatches and offer a separately
labeled comparison for historical files without an assembly digest. Display
only selected histories, preserving primary, parent, track, generation, time
and material IDs. Draw each step from its own endpoints. Keep vacuum legs
distinct and never connect unrelated tracks. Show the selection rule and
fraction retained. Use full histories for derived tallies even when the
display samples fewer tracks. The initial assembly export carries geometry
only. Automatic track association remains future work.

### Qualification before expanding the viewer

- Compare transformed extents, closed edges and winding for rotated nested
  parts. Check a moved VTK bundle with an independent reader. Verify that
  offline HTML embeds its runtime and renders with network access disabled.
- Compare a bore at two grid resolutions with an analytic cross-section and
  a transverse ray. Confirm both traversals of the same path remain visible.
  A completely unresolved body must produce a diagnostic.
- For CAD, compare original and converted bounds, sections, minimum wall
  thickness, instance counts and IDs across revisions. Make visible any
  excluded or repaired part.
- For tracks, use a tilted scene with a nonzero origin and known entrance
  and exit points. Check both scales, path picking, time selection and gaps.
  Measure preparation time, peak memory, file size and first interaction
  latency versus triangle and segment counts. Set browser budgets from
  measurements and offer an explicit VTK route when exceeded.

## What a user should be able to verify

Before a simulation, print a compact table of path, role, catalog key, bounds,
representation and selected backend. A point probe reports the owning region
and local coordinates. A ray probe lists ordered entrances and exits, normals,
length per material, void distances and scoring crossings. A failed overlap
check gives both paths, a witness point or uncertain interval, and a command
or Python expression that reproduces it. Show a geometry-only preview even
when a physics route is unavailable. Label that distinction in the report.

| Qualification case | Required evidence |
| --- | --- |
| Legacy stack and tilted box | Same resolved case, seeded histories, default identities and replay |
| Offset two-plate example | Correct occurrence and chord for each ray after rotation, serialization and reimport |
| Tube, cavity and adjacent bodies | Two spans, no spurious zero step, correct reversed ownership and total lengths |
| Crystal, gap and scatterer | Charged return visits, closed energy ledger, preserved lineage and one attenuation pass |
| STEP assembly with one changed insert | Exact binding diff and refusal of stale or ambiguous assignments |
| Shared-face mesh and microscopic foil | Converged paths and observables across tessellation tolerances and large translations |
| Accelerated scene | Host/device transition agreement, seeded tally uncertainty, cold and warm runtime, memory and retry counts |
