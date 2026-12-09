# 0024 — Texture versus CXR reflection domain

- **Status:** Accepted
- **Date:** 2026-11-26
- **Context:** [#1483](https://github.com/Quantum-Light-Matter-Cooperative-QLMC/pyrite/issues/1483), #1480 (research and opt-in model), #1301 (basal fiber domain)

## Context

The catalog's `texture = "fiber"` (HOPG, then also pyrolytic h-BN) did two jobs. It
described the material: aligned `c` axes and random in-plane grain azimuths.
It also chose the CXR approximation: only reciprocal vectors parallel to the
fiber axis, `(00l)`, were scored. #1480 showed that the second job is not a
consequence of the first. A random roll averages each non-basal reflection's
intensity; it does not remove it. Basal-only captures 2–75 % of the
roll-averaged line yield in the measured scenes. #1480 added an opt-in full
domain model (`FiberCXRModel`) with its own numerics, `FiberAverage`, but the
campaign path refused it.

## Decision

1. **Texture stays a catalog fact.** `texture` (`single-crystal` or `fiber`,
   with `surface_hkl` as the fiber axis) describes the material and is not
   changed (see the #1498 amendment below for h-BN). A future `powder` texture belongs here too.
2. **The reflection domain is a numerics choice.**
   `Numerics.cxr_reflections.fiber` selects it: `None` (default) is the
   basal-only approximation; a `FiberAverage` (required reciprocal cutoff,
   roll count, batch size) is the full fiber domain. It sits beside the mosaic
   controls because it is a quadrature over crystallite orientation. It
   excludes `n_families`, `max_reflections` and `line_yield_tolerance`: the
   fiber domain owns the line reflections. A profile spells it as a
   `cxr_fiber` table of the same fields
   (`[profiles.NAME.cxr_fiber] cutoff_invang = 8.0`), which lowers to
   `Sweep.cxr_fiber` and joins the dataset
   identity, as the case record of point 3, only when set.
3. **Identity.** A lowered case carries the resolved
   `FiberCXRModel.case_record()` as `Case.cxr_fiber`: model marker
   `FIBER_CXR_MODEL`, crystal, cutoff, roll count, tensor temperature and
   thermal source. It enters the case digest and content key. The batch size
   travels as `Case.cxr_fiber_batch_size`, which is execution-only (content-key
   denylist, like the spectrum chunks) and is omitted at its default. A basal
   case gains no key, so every existing identity, golden and checkpoint is
   unchanged.
4. **One scoring seam per channel.** The runner routes a fiber case through
   the same entry points every case uses: `_cxr_for_segments` for lines (roll
   average over the basal-route kernel) and `layer_emission_tables` for the
   matched BremsLib subtraction. Streaming, audits and line-grid derivation
   then cannot bypass the domain silently.
5. **Refuse outside the qualified envelope.** HOPG only, incoherent, single
   flat slab, BremsLib, deterministic mosaic quadrature (a mosaic target needs
   `mosaic_route="mc"`: the analytic width reads the basal geometry), fixed or
   adaptive electron counts (#1503), bin-mean lines. The line grid is explicit (`EnergyBins.cxr`) or
   automatic, resolved and audited over the roll-averaged lines (#1489).
   Stored catalog rows, derived for the basal lines, are skipped. Measured
   selection, feature windows, line attribution, line roulette,
   cone splitting, channeling, transition radiation, photon transport and
   temporal profiles refuse a fiber case, at lowering or in `Case`
   validation, never by falling back to basal-only.
6. **Diffracted bremsstrahlung and Kossel terms keep the catalog basal
   families** (`n_families = 4`), as explicit-count basal cases already do.
   Their non-basal extension is separate physics.

## Consequences

- No default, golden or basal identity changes; the option is opt-in.
- Fiber spectra equal the paired scorer
  (`fiber_case.score_fiber_case`) on the same transport to 1e-12.
- Automatic line grids and truncation audits (#1489) sum every roll node at
  its quadrature weight, so a grid resolution costs one population pass per
  roll.
- Fiber cases stream in whole-electron blocks, live and from artifacts
  (#1490). Under an exact bin mean the streamed spectrum and
  `brem_lattice_share` record equal the retained ones to summation order;
  the default host Fourier bin-mean reduction (#1192) sets its image period
  per flush, so lines agree within its declared residual.
- Cutoff convergence is the user's responsibility: #1480 measured +22 % /
  +43 % yield going from 6 to 8 / 10 Å⁻¹ at 30 keV, so no cutoff default
  exists.

## Amendment (#1498, 2026-11-27)

Catalog `hbn` is one oriented HPHT single crystal, so its `texture` is
`single-crystal`, not `fiber`. Decision 1 still holds: `texture` describes the
material. The basal-only candidate domain that h-BN had inherited from fiber
texture now has its own catalog key, `B_scope = "surface-axis"`, declaring that
`B_ang2` is a directional B33 valid along `surface_hkl`, so automatic
candidates stay on that axis (`CrystalSpec.reflection_axis_hkl`). Fiber
texture implies it. The numerics reflection domain (decision 2) is unchanged
and `FiberCXRModel` still refuses h-BN.
