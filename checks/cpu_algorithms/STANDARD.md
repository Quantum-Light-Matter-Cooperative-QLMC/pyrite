# Standard production

**Start with the first transport block and the monitor’s integration weights.** Both changes remove work while preserving the existing per-history arithmetic. They can benefit either math mode. In the tests below, standard means the scientific digest must match the current run in the same mode. These are benchmark prototypes on PyRITE `2952bed1f`, CPU FP64.

[Overview](README.md) · [Standard timings](data/standard-production.csv) · [Independent prototype](standard.py) · [Run the standard tests](README.md#reproduction)

| Priority | Change and scope | Evidence | Limit |
|---|---|---|---|
| 1 | End the first retained CPU block at the earliest eligible stop. Trim zero-weight edges of ordered monitor bands. | Full HOPG quickstart, [1 thread](data/standard-production.csv#L46 "standard_case_one") 40.41 → 35.79 s, [4 threads](data/standard-production.csv#L45 "standard_case_four") 14.19 → 12.87 s | Keep the decision sequence and threshold tests. No change to final scoring. |
| 2 | Return only the requested scalar and its contributing nodes for a fixed-window yield. | [Dense HOPG](data/standard-production.csv#L23 "objective_hp") 8.52 → 0.79 s, [optimization demo](data/standard-production.csv#L21 "objective_demo") 1.44× | Dedicated scalar request. A caller awaiting an ordinary result still needs all its fields. |
| 3 | Skip untouched incident-energy and angle entries in a cold selection table. Reuse attenuation on repeated shells. | [Cold HOPG](data/standard-production.csv#L64 "standard_shares_ha_cold") 516 → 353 ms. [Warm HOPG, 512 histories](data/standard-production.csv#L62 "standard_reuse_ha_512") 329 → 266 ms | Separate comparisons. Keep the original forward sum, decisions and final tables. |
| 4 | Store separable factors instead of full crystal matrices. | Largest MoS₂ call 1.23 GB → 0.67 MB of array payload | Memory result. One full replay verified output. |
| 5 | Reuse matching diffraction and formation fields, exact photon coefficients or the active quantum subspace. | [Repeat geometry](data/standard-production.csv#L17 "fields_same") 1.60× per batch, [planar MCWF](data/standard-production.csv#L36 "quantum_16_256_7") 2.11× per prepared solve | Gate on reuse and memory. These benefits apply to specific workloads. |

## Full runs with unchanged scoring

The [standard prototype](standard.py) wraps the CPU chunk planner and the ordered band reducer. It has no fast-scoring dependency. The [case benchmark](compare.py) times the entire run on the original HOPG quickstart. The other opportunities below were measured separately.

| Run | Current, s | Standard trial, s | Ratio | Faster pairs |
|---|---:|---:|---:|---:|
| [Full case, 1 thread](data/standard-production.csv#L46 "standard_case_one") | 40.41 (36.83–41.87) | 35.79 (32.45–38.86) | 1.13× | 4/4 |
| [Full case, 4 threads](data/standard-production.csv#L45 "standard_case_four") | 14.19 (13.34–15.32) | 12.87 (12.57–13.40) | 1.10× | 4/4 |
| [Transport, monitors and grid, 1 thread](data/standard-production.csv#L60 "standard_quick_first") | 5.59 | 2.13 | 2.63× | 4/4 |

The whole-case savings are 11.4% and 9.3% on this host. All four full outputs share the same scientific digest after excluding operational metadata. Each kept 127,018 segments, 218,127 line nodes, 2,772 continuum nodes, eight reflections, and the two converged populations of 1,821 and 267. Neither configuration issued a warning. The monitor weights in this case only removed the last of 2,772 nodes. Most of the avoidable work was in the first block.

**How far to shrink the blocks.** Limiting the first block to 267 cut simulated histories including replays from 3,869 to 2,845. Ending [every later block on the next decision](data/standard-production.csv#L59 "standard_quick_each") reduced that to 1,821 but launched 21 blocks instead of four. Transport and grid preparation slowed from 2.12 to 2.32 s. Bounds of [256 histories](data/standard-production.csv#L57 "standard_quick_256") and [512 histories](data/standard-production.csv#L58 "standard_quick_512") took 2.27 → 2.24 and 2.31 → 2.22 s against the first-only policy. Small gains on one case favor leaving later blocks alone. The [320-history control](data/standard-production.csv#L44 "standard_cap") took 1.73 → 1.39 s against the original planner. Lines hit the cap in both arms.

### Controls in both math modes

Five adaptive silicon setups exercised the same two structural changes in each mode. Every pair matched its mode’s baseline, including non-clock stopping data. Times below are warm medians of four whole-case pairs in milliseconds.

| 300 keV Si | Reproducible | Current fast arithmetic | Observed outcome |
|---|---:|---:|---|
| Continuum, ordinary | [135 → 100](data/standard-production.csv#L56 "standard_ordinary_reproducible") | [130 → 96](data/standard-production.csv#L55 "standard_ordinary_fast") | 134 retained |
| Band between grid nodes | [134 → 99](data/standard-production.csv#L54 "standard_narrow_reproducible") | [125 → 92](data/standard-production.csv#L53 "standard_narrow_fast") | 134 retained |
| Lines only | [163 → 113](data/standard-production.csv#L52 "standard_line_reproducible") | [161 → 111](data/standard-production.csv#L51 "standard_line_fast") | 134 retained |
| Independent line and continuum | [281 → 233](data/standard-production.csv#L48 "standard_joint_reproducible") | [262 → 213](data/standard-production.csv#L47 "standard_joint_fast") | 512 / 134, line cap reached |
| Tight continuum precision | [270 → 247](data/standard-production.csv#L50 "standard_limit_reproducible") | [226 → 213](data/standard-production.csv#L49 "standard_limit_fast") | Both arms hit 512 |

The boundary checks covered 12 scheduling inputs, including stricter independent and memory limits, an explicit block size, a streamed sink, a replay, a pilot, device-sized planning and fixed sampling. Only the two eligible requests changed. Sixteen tests on Si and MoS₂ kept the original band digest with full, empty, disjoint, singleton, original and unordered weights. The device check exercised sizing logic on the CPU.

## Avoid scoring unrequested outputs

### A fixed-window objective can stop after the contributing nodes

[Trial evaluation](../../src/pyrite/optimization/study.py#L389) runs the ordinary sweep. [FixedWindowYield](../../src/pyrite/optimization/scoring.py#L80) then reads the line spectrum in a window. For this specific objective a full result costs extra transport-independent work.

The prototype retained transport, electron counts, grid resolution, the original line support plan, tail deposition and convolution, and both nodes bracketing each integration boundary. It restricted the direct line sums to those nodes. It omitted the independent characteristic and full continuum products. Diffracted bremsstrahlung (DBR) belongs to `spec`, so it retained every reflection whose fine window covered a contributing node. MoS₂ retained 4 of 10, Si 4 of 20. Rebuilding an axis from the requested endpoints would move interpolation knots and potentially change selection, normalization or tails.

| Input | Objective in eV | Nodes used / available | Warm case + objective, ms | Ratio |
|---|---:|---:|---:|---:|
| [HOPG, resolved](data/standard-production.csv#L23 "objective_hp") | 1,001.1–1,103.7 | 1,275 / 90,413 | 8,523 → 788 | 10.82× |
| [HOPG, coarse](data/standard-production.csv#L22 "objective_h") | 1,001.1–1,103.7 | 4 / 400 | 831 → 352 | 2.36× |
| [MoS₂](data/standard-production.csv#L24 "objective_m") | 3,000.3–4,500.2 | 33 / 400 | 2,900 → 1,056 | 2.75× |
| [Si](data/standard-production.csv#L25 "objective_s") | 3,500.5–5,000.5 | 34 / 400 | 844 → 382 | 2.21× |
| [Repository optimization scene](data/standard-production.csv#L21 "objective_demo") | 820–900 | 41 / 126 | 50.8 → 35.3 | 1.44× |

All five returned identical objective values, grids at the selected nodes and contributing line samples. The resolved HOPG reduction visited 20,334,968 of 993,373,574 planned line–node pairs. The demo already disables the independent bremsstrahlung source. These times cover a single in-process case and its objective, excluding study scheduling, Optuna and checkpoint I/O. Production savings depend on those costs.

**Implementation boundary.** Start with an explicit scalar request for fixed sampling, fixed reflections and supported incoherent node quadrature. Keep full validation, model/source coverage, large-phase handling and refusal behavior. A trial requesting a normal result, checkpoint, arbitrary callback or additional observable needs all its dependencies. The exploratory implementation deliberately uses an internal array that is valid only on the requested interval. This does not by itself check the [full-axis finite-density condition](../../src/pyrite/optimization/scoring.py#L80). Give the production route a dedicated return type and cache identity. Re-evaluate finalists on the full route. For automatic reflection selection retain the original in-band pilot and all shell shares. A later generalization could compute the union of windows and linear response weights required by several objectives in one pass.

### Stop adaptive work at the first possible decision

The [host chunk floor](../../src/pyrite/montecarlo/runner/stream_sizing.py#L147) is 1,024 primaries. The [driver](../../src/pyrite/montecarlo/runner/block_transport.py#L539) measures a whole chunk. On an interior stop it discards the chunk and simulates its kept prefix again. This preserves the fixed-count result. It can perform substantially more work than the reported number of histories.

The [stability rule](../../src/pyrite/montecarlo/runner/adaptive.py#L480) needs at least `k + 1` decision points. With the tested minimum of 100, growth of 0.1 and three checks the first eligible point is 134. [Prototype](standard.py) ended **only the first CPU chunk** there, then restored the ordinary plan. No threshold, random stream, decision point or replay rule changed.

| Si 300 keV, shared stopping | Cap | Simulated, counting repeated histories | Kept | Warm case, ms |
|---|---:|---:|---:|---:|
| [Brem 5%](data/standard-production.csv#L35 "prefix_778") | 1,536 | 1,024 + 134 → 134 | 134 | 619 → 428 |
| [Brem 5%, second seed](data/standard-production.csv#L32 "prefix_274") | 512 | 512 + 134 → 134 | 134 | 508 → 399 |
| [CXR 10%](data/standard-production.csv#L34 "prefix_708") | 512 | 512 + 134 → 134 | 134 | 675 → 460 |
| [Brem 0.01%, cap reached](data/standard-production.csv#L33 "prefix_431") | 512 | 512 → 134 + 378 | 512 | 1,065 → 1,018 |

Scientific digests and all non-clock stopping fields matched, including the failure to meet the last target. The last timing ranges overlap substantially. An added launch can lose if the first check rarely stops. Begin with retained CPU runs with enough work per history. Treat the earliest decision as a scheduling hint. Keep the ordinary schedule for pilots with inserted points, cascades, streamed sinks and accelerator occupancy until separately measured. For any later prefix slicing, preserve counts, descendants, segment ordering, energy-range replay and checkpoint boundaries.

#### How the independent monitor changes the workload

The [independent monitor](../../src/pyrite/montecarlo/runner/independent.py#L12) freezes bremsstrahlung first if it passes its own criteria while the CXR population can keep growing. The ordinary CPU chunk floor can overshoot that decision, even when the two populations have the same maximum. The existing experimental cap uses the brem **maximum**, 20,000 here. The first possible stability decision is much earlier.

The [first scheduling test](data/standard-production.csv#L20 "independent_full_transport") used the policy’s actual decision sequence of 200, 220, 242, 267, …, calculated before seeing the outcomes. It ended only the first chunk at 267. If the criterion fails there, continue normally. Stopping at 267 was decided by the existing tests. This avoids hardcoding counts or changing any tolerances.

| [Full quickstart](data/standard-production.csv#L20 "independent_full_transport") | Baseline | First chunk at earliest brem decision |
|---|---:|---:|
| Simulated intervals, half-open | 0–1,024, 0–267, 267–1,291, 1,291–2,315, 1,291–1,821 | 0–267, 267–1,291, 1,291–2,315, 1,291–1,821 |
| Histories including replays | 3,869 | 2,845 |
| Retained CXR / brem | 1,821 / 267 | 1,821 / 267 |
| Transport, monitoring and grid preparation, median | 5.45 s | 2.11 s |

The 2.58× improvement in this stage comes from avoiding a large block while the expensive continuum monitor is still active. The digest included every retained segment column, the two axes, observation direction, both population sizes and the complete non-clock stopping record. It matched in every pair. In a [320-history control](data/standard-production.csv#L19 "independent_cap_transport"), work fell from 587 simulated histories to 320, with a smaller timing change of 1.78 → 1.58 s. The final CXR overshoot on the full case still occurs. The later scheduling tests above measured that tradeoff.

Prioritize this change for CPU quickstarts. Give the chunk planner a first-decision hint derived from live monitor settings and respect tighter existing limits. Validate unsuccessful early freezes, different line and brem cutoffs, requests that hit their maximum and restoration after a checkpoint. A fixed cut at 267 for every run would be incorrect.

### Skip zero-weight energy intervals in the CPU continuum monitor

[CPU band scoring](../../src/pyrite/montecarlo/spectrum/_brem_cpu_fused.py#L169) visits kinematically allowed energies and multiplies by the integration weights. [Prototype](standard.py) intersected the ordered energy range with the first and last **nonzero weight**, including any interpolating nodes outside the band. It retained the original summation order, row cutoff, attenuation and dielectric suppression. Some [GPU paths](../../src/pyrite/montecarlo/spectrum/_brem_primary_bands.py#L57) already restrict the work.

- [Si, 1–20 keV](data/standard-production.csv#L7 "band_s_1000_20000") needed 20 of 299 energies, taking 1,181,591 potential cell evaluations down to 79,060. The brem-only measurement went from 111 to 39.4 ms. Every history matched.
- [Si, 6,000.25–6,900.5 eV](data/standard-production.csv#L10 "band_s_6000.25_6900.5") needed two interpolation nodes with **no interior node**. Time fell from 105 to 30.2 ms. [Full-band control](data/standard-production.csv#L8 "band_s_1000_299000") showed no gain. Skip the trimming branch for dense weights.
- [MoS₂](data/standard-production.csv#L6 "band_m_1000_20000") fell from 386 to 162 ms. [HOPG](data/standard-production.csv#L5 "band_h_1000_20000") fell from 111 to 98.6 ms, consistent with a larger active fraction.
- In **whole adaptive cases**, the corresponding gains were much smaller. [1–20 keV](data/standard-production.csv#L2 "adaptive_274") went from 492 to 476 ms with overlapping samples. [The between-node case](data/standard-production.csv#L4 "adaptive_885") went from 445 to 345 ms. [Joint CXR and brem](data/standard-production.csv#L3 "adaptive_666") went from 905 to 845 ms. All non-clock stopping records and scientific outputs matched.

This change has a small surface area. Test zero weights, disjoint support, cutoffs, finite inputs, multiple layers, short final blocks and untrimmed fallback. Keep full-spectrum scoring and any validation that depends on the original axis. The gains overlap with scheduling fewer histories.

## Skip unused work in reflection selection

A [selection pilot](../../src/pyrite/montecarlo/runner/lattice_share.py#L539) evaluates the uncorrected background, then asks how much continuum each shell removes. The exact options below keep production’s forward, row-ordered sum. They do not move weights across that sum. Both experiments compared **the full scientific digest including all shell metrics**.

### Build only the table entries the pilot can read

The cold-cache prototype recorded both adjacent incident energies and angles reached by every covered segment during the background pass. It corrected only those pairs, retaining all reduced-energy knots, the same profile, clamp, storage cast and subtraction. It left integration and final corrected tables intact. The temporary angular table is zero-filled outside the used entries and valid only for this replay. It never enters the shared cache. An untimed comparison also checked each gathered value against the full table.

| Complete CPU case | Current → trial, ms | Pilot entries needed per element per shell |
|---|---:|---:|
| [HOPG, four shells, cold](data/standard-production.csv#L64 "standard_shares_ha_cold") | 516 → 353 | 33,786 of 4,193,226 (0.81%) |
| [HOPG, warm](data/standard-production.csv#L65 "standard_shares_ha_warm") | 213 → 217 | Reused the original cached tables |
| [MoS₂, three shells, cold](data/standard-production.csv#L66 "standard_shares_ma_cold") | 1,416 → 1,053 | 8,496 of 4,193,226 (0.20%) |

Cold means only the correction and profile caches were reset before every call. The MoS₂ diagnostic used 32 histories, seed 513, capped at 6 Å⁻¹. It remained nonconverged in both arms. For HOPG the test used 256 histories, seed 282, 5,594 rows and 126 energies. The extra address calculation lost all five warm pairs by a small margin. In production check for a cache hit **before** building an index. For repeated similar scenes, measure the cost of missing a future warm hit. Avoid storing a partial table under an ordinary table key.

### Reuse expensive values without regrouping shell sums

The second experiment used warm correction caches and unmodified tables. It saved transmission and dielectric suppression as two separate doubles per active row and photon energy during background scoring. Each later shell used those factors in the original multiplication order. The bound was 32 MiB including the copied inputs used to check equality. The lifetime was one selection.

| Complete CPU case | Current → trial, ms | Extra buffer | Faster pairs |
|---|---:|---:|---:|
| [HOPG, 256, 30°](data/standard-production.csv#L61 "standard_reuse_ha_256") | 214 → 194 | 10.93 MiB | 5/5 |
| [HOPG, 512, 20°](data/standard-production.csv#L62 "standard_reuse_ha_512") | 329 → 266 | 19.63 MiB | 4/5 |
| [MoS₂, 32, limited](data/standard-production.csv#L63 "standard_reuse_ma_32") | 726 → 809 | 3.39 MiB | 2/5 |

Restrict initial use to substantial repeated shell work on the short-grid CPU kernel. Keep ordinary scoring for small or changing scenes. Both experiments assume one covered, retained radiator block with unchanged row order, angle and grid. Validate table coverage, material composition, layer geometry, plasma scale, zero-share shortcuts and fallback records. Keep original paths for angular integration, multiple parts, split copies and unsupported tables. The fixture scripts assert their assumptions and are unsuitable as general dispatch code.

### A different bottleneck for automatic MoS₂

In the 128-history fixed-grid MoS₂ run, transport was cheap. A separate profile attributed 122.33 of 123.64 seconds to 12 line-shell evaluations. Of that work, the window reducer took 53.87 s, coupling-table construction 15.35 s, and gathering couplings and attenuation 13.19 s. All 12 continuum-share evaluations together took 0.60 s. **The sparse continuum idea above addresses a different workload.** The five uninstrumented warm calls ranged from 114 to 481 s under varying host load. There is no precise full-case speed estimate for this workload.

The [coupling construction](../../src/pyrite/materials/crystal.py#L647) already separates the energy-independent structure and potential from the element-dependent dispersive curves. [Batching](../../src/pyrite/montecarlo/spectrum/cxr/_line_tables.py#L22) still expands those factors into four full reflection × energy matrices. Two matrices, the real and imaginary static potential, repeat one value across every energy in a row. The two susceptibility matrices need a small number of separable factors.

The prototype retained the original reflection constants, energy-dependent scale, and real and imaginary dispersion vectors per element. At an accepted pair it evaluated susceptibility at the two **original interpolation endpoints**, then used the original blend. It retained element order, the emission convention `conj(χ(−hkl))`, clipping, U and the original attenuation calculation. This is a storage-for-arithmetic trade. Do not factor by `|g|` alone or merge opposite reflections. Phases, bonding corrections and anomalous dispersion can differ.

| Evidence | Result |
|---|---|
| [One 718-reflection shell, same 7,729 segments](data/standard-production.csv#L15 "factors_ma_10.0") | 185,875,840 → 375,296 bytes of stored factors. 2,682,375 queried pairs. Every gathered value checked. Shell scoring median 3,586 → 3,219 ms, 1.11×. |
| Complete selector, single replay | 20,698 reflections, 8,090 tabulation energies, 74,947,820 gathered pairs. Largest call 1,234,339,840 → 666,896 bytes. Same complete scientific digest, cutoff 24 Å⁻¹ and convergence decision. |
| [Si control](data/standard-production.csv#L16 "factors_s_case") and [MoS₂ control](data/standard-production.csv#L14 "factors_m_case") | Only small timing changes for 50 and 22 reflections. |

These byte counts are array payloads for the four tables or their replacement. They exclude temporaries, unrelated live rows and allocator overhead. In particular, the 5.36 GB of dense tables built across 12 calls is cumulative. Peak process RSS cannot be compared fairly across the long baseline process and the isolated replay. The full replay verifies outputs only.

Start with the static potential vectors on memory-constrained paths. Then dispatch on the estimated dense bytes and number of gathers per reflection before replacing χ. Retain the dense public functions and current summation batches. Audit every consumer, especially native kernels, GPU recovery, mosaic row maps, NaN endpoints, signed zeros, orientation-dependent Debye–Waller factors and coherent tables. Update memory admission independently of scientific chunk order.

## Reuse in other workloads

### Photon navigation

[CPU interval navigation](../../src/pyrite/montecarlo/transport/photon_navigation.py#L661) builds a coefficient array per material region before testing flights. For repeated compositions, compute it once per **ordered composition and density tuple** in a single call. For a line-dominated photon population, evaluate the tables at unique **exact** energies, then gather. Reuse ends with that flight call.

The prototype used 8,192 synthetic photons, alternating Si/C layers and fixed random draws. Distances, escape flags as represented by the layer result, selected regions, channels and other returned values had identical digests. The [12-region continuum](data/standard-production.csv#L26 "photons_12_continuous") fell from 87.3 to 36.6 ms. With [four distinct line energies](data/standard-production.csv#L27 "photons_12_lines"), it fell from 83.1 to 31.5 ms. The [single-region continuum](data/standard-production.csv#L28 "photons_1_continuous") had no clear gain. Gate the unique-energy pass on known line sources or measured repetition. Do not merge nearly equal energies across absorption edges. These are first-interaction timings. Charged-particle feedback and the rest of a cascade can dominate whole-run cost.

### Quantum channeling

[Planar MCWF propagation](../../src/pyrite/montecarlo/channeling/mcwf.py#L343) gathers one full square matrix per live trajectory twice per step. The [parent solver](../../src/pyrite/montecarlo/channeling/density.py#L350) explicitly zeros all entries outside the active subspace. Prototype gathered the largest active prefix once, reused it for both half-steps and kept the original midpoint states for jump decisions. It recomputed the prefix when the basis changed. Full output shape, state history, thresholds and RNG ordering stayed intact.

On Si(110) at 17 MeV with four blocks and 256 electrons, the initial basis needed at most 7 of 33 coordinates per block. A gather thus used 49 entries per live trajectory instead of two gathers of 1,089. The [33-state run](data/standard-production.csv#L36 "quantum_16_256_7") fell from 416 to 197 ms. [With stopping and basis updates](data/standard-production.csv#L37 "quantum_16_256_913") it fell from 461 to 270 ms. [17 states](data/standard-production.csv#L39 "quantum_8_256_7") gave 184 → 129 ms and [16 trajectories](data/standard-production.csv#L38 "quantum_8_16_9") gave 22.4 → 20.3 ms. Prepared-solver runs include entry sampling and final densities. All returned fields were bitwise equal, including jump counts, loss depths and owners. Check arbitrary entry states, empty active blocks, multiple reprojections and high occupancy. This result applies to the planar solver.

### Reuse diffraction solutions across independent seeds

The [DBR](../../src/pyrite/montecarlo/spectrum/diffracted_brem.py#L552) and [Kossel](../../src/pyrite/montecarlo/spectrum/diffracted_characteristic.py#L150) fields depend on the slab, direction, couplings and fine grid. Independent histories change the source depth histograms that multiply those fields. Prototype retained only those deterministic arrays within a batch of three 64-history MoS₂ cases, with exact keys and a 64 MiB array-and-key budget. It kept all fresh transports, source histograms, final dot products and deposition.

At [fixed geometry](data/standard-production.csv#L17 "fields_same"), 26 of 39 calls were reused and batch time fell from 1,467 to 916 ms, including cache construction. Arrays occupied 43.56 MB. At [three different tilts](data/standard-production.csv#L18 "fields_vary"), no calls were reused and time was essentially unchanged, 1,533 → 1,526 ms. All scientific digests matched. Prefer this for repeated seeds or identical optical configurations. Include response model, backend, precision and support flags in any longer-lived key. Do not pay the memory cost across a changing-geometry sweep.

### Coherent formation factors

In the [eager CPU path](../../src/pyrite/montecarlo/spectrum/cxr/_batched_finalize.py#L257), a reflection can need both all-electron and electron-grouped powers. Their [formation profiles](../../src/pyrite/montecarlo/spectrum/cxr/_formation.py#L322) can be identical even when phase arithmetic, electron order and group chunk sizes differ. Preserve the two phase calculations, both field reductions and the physical-population blend.

A one-entry cache missed every request at 128 and 512 histories. A bounded cache for one reflection at a time matched the stable electron permutation and energy slices. It compared the actual grid, dispersion and all formation inputs before reuse. [128 histories](data/standard-production.csv#L67 "tiles_coherent_128") took 131 → 108 ms. [512 histories](data/standard-production.csv#L68 "tiles_coherent_512") took 430 → 340 ms and reused 3,249,600 complex formation values across 32 group requests with a 13.0 MB buffer. Both cases used a 64-electron physical bunch and produced identical scientific digests. Larger products fall back beyond the 16 MiB buffer cap. Check sliced energy omission, cutoffs, stacks, state ordering and dtype. GPU streaming already has different code.

The underlying coherent fixtures issued a divide warning in both routes. The 16-history default-charge control also reported unresolved coherent power with 240 negative estimates among 400 bins. The audit retained those values and warnings. No accuracy claim relies on that small control.

### Where the gain was small or already available

**Do not prioritize the root shortcut yet.** Early numerator rejection and bracket reuse skipped about half the [HOPG pairs](data/standard-production.csv#L40 "roots_h") before the [in-medium iteration](../../src/pyrite/montecarlo/spectrum/cxr/_kernels.py#L713) and preserved digests. Whole-case median ratios ranged from 0.86× to 1.10× across four noisy comparisons. Changing packing and loop structure costs time. Reconsider only if rejection can happen before materializing the segment–reflection arrays and can be shown to help a representative full run.

**Use existing orchestration first.** [simulate_trajectories](../../src/pyrite/campaign/trajectories.py#L30) and [score_spectra](../../src/pyrite/scoring.py#L93) already support compatible transport reuse. [Directional scoring](../../src/pyrite/montecarlo/runner/directions.py#L27) already shares one transport and resolves a joint observation grid. A direction-only consumer can avoid the extra scalar evaluation through [run_case_directions](../../src/pyrite/montecarlo/runner/case_driver.py#L209) where eligible. A remaining candidate is reusing [unattenuated characteristic depth yields](../../src/pyrite/montecarlo/spectrum/diffracted_characteristic.py#L71) across directions on the same rows, composition and cutoffs. Measure that before adding a cache. Detector response and directional escape still vary.

## Before adoption

For a production port, test restart after an unsuccessful first decision, mixed coverage, warnings, streaming, memory limits and backend fallback. A guard must be based on eligible inputs. The full-case matches here apply to these fixtures and the stated execution modes.
