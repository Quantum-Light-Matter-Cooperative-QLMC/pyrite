# 0025 — General geometry in transport

- **Status:** Accepted
- **Date:** 2026-12-14
- **Supersedes:** [ADR-0008](0008-no-arbitrary-target-geometry.md). Retain its source-interchange safeguards.

## Decision

Make arbitrary placement, orientation, multiple materials, constructive solid
geometry (CSG) and validated mesh import design goals for PyRITE. Own the
region semantics and binary64 analytic reference in-tree. Compile descriptions
once into numeric tables shared by charged flight, photon flight and escape.
Keep specialized kernels for simple scenes. A scene may contain passive
amorphous material that a scattered electron can enter and leave before
returning to a crystal. A downstream file cannot reproduce that history.

This decision establishes direction. Today the photon reference clips stacks,
oriented boxes and host-only axial cylinders. Charged feedback has its own
admission limits. General primary charged scenes, arbitrary meshes and automatic
device dispatch across all shapes remain future work. The existing
[box](../validation/beam-transport/photon-scene-navigation.md) and
[cylinder](../validation/beam-transport/cylinder-scene-boundary.md) evidence
covers only the documented routes.

## Integration order

1. **Share analytic queries.** Derive the queries below from existing forward
   intervals. Compare host and device with identical rays before replacing any
   traversal. Keep the fused first-flight implementation as a comparator.
2. **Connect one charged scene.** Start with a finite crystal, vacuum gap and
   tilted amorphous plate. Preserve particle, clock, energy, random stream,
   lineage and original-primary weight across visits. Limit each proposed step
   at the boundary, carry remaining hazard across vacuum where applicable and
   resample only as required by the active interaction law. Test backscatter,
   secondary production, both ledgers and replay. Reject missing material tables
   before launch. Leave detector-only elements out of charged navigation.
3. **Extend solids.** Lower rigid instances of planes and quadrics to bounded
   Boolean expressions in postfix order. Validate bounds, stack depth and
   disjoint cells at preparation. Reject cases where ownership cannot be
   established. Use ordered crossings for holes and repeated visits. Retain
   periodic groove arithmetic until facet ties, re-entry, escape and timings
   agree. Route periodic and irregular profiles through the same navigation
   interface. Legacy blazed targets are required regression cases for every
   backend. Do not add groove-specific runners. Bent crystals also require a separately verified lattice orientation
   and strain field. A curved surface alone cannot supply those.
4. **Scale by workload.** Use a bounding volume hierarchy (BVH) over many
   irregular bodies, grid stepping for regular voxels and direct tests for
   small scenes. Admit STL with explicit scale and STEP through a controlled
   converter. Require closed, consistently oriented, manifold surfaces, check
   self-intersections, gaps and overlaps, and bind every volume to a material.
   Record source hash, conversion version, tessellation error and units.
   Reject unresolved thin features. Display tessellation never silently
   becomes transport geometry.

## Query and ownership contract

Use sample-frame Å, unit directions and nonnegative forward distance. Keep
stable region IDs separate from material IDs, crystal orientation, role and
boundary IDs. Compile transforms, shape tags, parameter offsets, adjacency and
material indices to contiguous arrays. Hash canonical physical descriptions
and numerical tolerance policy for replay. Exclude transient device addresses
and BVH layout. Preserve default case keys for legacy scenes.

- `locate` assigns the forward side of a surface using direction. A region
  contains the ray at zero when its interval starts at zero and ends later.
  Parallel slab faces use lower-inclusive, upper-exclusive bounds. Discard
  zero-length tangencies. Preserve each primitive's documented edge rule.
- `distance_to_boundary` returns the nearest positive transition and the
  region immediately beyond. Use −1 for unoccupied space and infinity for
  no crossing. At contact process coincident exits and entries together.
  For surface interactions extend the result with a stable face ID, oriented
  normal and both adjacent IDs. Resolve ties by canonical face order. Never
  advance by a fixed world-space epsilon that could skip a foil.
- `escape_path` accumulates lengths by region, including repeat visits.
  Keep ordered intervals for attenuation and interface-sensitive calculations.
  A declared empty composition has a geometric ID and contributes zero hazard.
  Unbounded paths require explicit treatment. Skip zero rates before multiplying
  by infinity.

Geometry consumes no random numbers. Keep segment provenance and formation
phase across numerical splits, and preserve existing independent-crystal and
amorphous emission rules. Score attenuation once along the actual outgoing ray.
Follow [ADR-0020](0020-photon-transport-source-and-scoring.md) for sampled
sources. Spectral bins cannot establish joint photon phase space. Interchange
still requires a consumer, normalization, reference surface and closure tests.
Keep [body roles](0016-target-filter-body-components.md) distinct even when
they share shapes. An instrument surface may score crossings without occupying
a volume. Visualization consumes a snapshot with stable IDs.

## Alternatives by consumer

The assessment concerns integration cost and semantics. No timing ranking is
implied. Every external navigator would need PyRITE tie, material, replay and
coherent path tests.

| Candidate | Target and flight | Instrument | Display and packaging |
| --- | --- | --- | --- |
| Native analytic table | Selected. Reuse clipping and explicit ordering, add CSG incrementally | Share volumes and keep scoring planes separate | Generate previews from the table, no new runtime |
| [Celeritas ORANGE or VecGeom](https://celeritas-project.github.io/celeritas/user/usage/installation.html) | Strong GPU transport comparator, requires native build and state translation | Useful for large detector comparisons | Excess dependency for preview |
| [Geant4 and pyg4ometry](https://pyg4ometry.readthedocs.io/en/stable/manual/converting.html) | Independent tracking reference, avoid coupling two particle stacks | Exchange detector descriptions through GDML | Optional CAD conversion and inspection, check tessellation |
| [OpenMC CSG](https://docs.openmc.org/en/latest/methods/geometry.html) and [DAGMC](https://svalinn.github.io/DAGMC/) | Reference for cell logic and CAD tracking, native dependencies and units adapter | Compare passive shielding paths | Optional offline mesh preparation |
| [NVIDIA Warp](https://github.com/NVIDIA/warp/blob/main/warp/native/mesh.h) | Software mesh BVH candidate, JIT and separate device integration | Batched visibility | Optional prototyping, no assumption of RT-core use |
| [Embree](https://www.embree.org/) | CPU and Intel GPU mesh comparator, still needs volume ownership | Visibility and occlusion | Optional native ray renderer |
| [OptiX](https://developer.nvidia.com/blog/how-to-get-started-with-optix-7/) | NVIDIA-only candidate for large triangle scenes | Batched escape and visibility | Separate SDK and pipeline, unnecessary for basic plots |
| CAD kernels and mesh editors | Offline conversion only, no transport state | Author placements | Prefer existing trajectory exports and optional viewers |

## Device and qualification policy

Prepare once and keep tables and ray batches on the selected device. Bound
dense reference storage by chunking rays. Production traversal should stream
hits with bounded scratch and report overflow for deterministic retry.
Automatic selection may choose a qualified GPU path when available, otherwise
report the CPU choice before launch. Explicit device requests fail on
unsupported shapes. A CUDA-only accelerator leaves ROCm and dpnp/SYCL users
on their supported baseline and adds a separate parity matrix.

Compare device-resident OptiX batches interleaved with CUDA physics against a
particle loop in an OptiX ray-generation program. Batching incurs queue traffic
and launches. The latter increases pipeline coupling, register pressure and
divergence. Ordinary CUDA kernels cannot directly issue an OptiX trace.
[Built-in triangles and custom intersections](https://forums.developer.nvidia.com/t/customize-intersection-method-for-built-in-triangle/234924)
differ. Custom primitives retain BVH traversal but execute programmable
intersection code. Rebase and scale float rays locally, bound quantization
against minimum thickness and recheck ambiguous candidates in binary64.
Require conservative broad-phase bounds so a missed candidate cannot disappear
before refinement. Subdivide curved field tracks to a bounded chord error and
limit condensed-history lateral displacement near interfaces.

Require analytic thin-film, grazing, shared-edge, reversed, translated and
multi-visit cases, replay under chunking, and seeded end-to-end tally closure.
Measure geometry fraction, preparation, BVH build, transfers, launches,
peak memory and total histories per second on identical cold and warm scenes.
For baseline geometry fraction f and traversal speedup s, the optimistic total
speedup is 1 / (1 − f + f/s) before overhead. Require measured end-to-end
benefit on representative irregular scenes before adding a mandatory dependency
or switching defaults. No hardware crossover has been established.
